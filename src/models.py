"""Prithvi-EO-2.0 albedo regressor (frozen probe or LoRA fine-tuning) and the random forest baseline."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

# config name -> TerraTorch registry key
BACKBONES = {"Prithvi-EO-2.0-300M-TL": "prithvi_eo_v2_300_tl"}

# HLS bands in Prithvi pretraining order; the input tensor must use this channel order.
HLS_BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]

FINE_TUNE_MODES = ("frozen", "lora")


class SpatialAggregationDecoder(nn.Module):
    """(B, T*E [+ extra], 14, 14) token map -> (B, 14, 14) albedo in [0, 1].

    padding_mode: padding of the 3x3 conv ("zeros" = original; "replicate" avoids zeros at the chip edge).
    extra_channels: channels appended to the token map (e.g. block-averaged input reflectances).
    depth: number of 3x3 conv layers (1 = original; each extra layer widens the view by one cell per side).
    """

    def __init__(self, embed_dim: int, num_frames: int, hidden_dim: int = 256, out_grid: int = 14,
                 padding_mode: str = "zeros", extra_channels: int = 0, depth: int = 1):
        super().__init__()
        layers = [nn.Conv2d(embed_dim * num_frames + extra_channels, hidden_dim, kernel_size=1),  # mixes the T timestamps
                  nn.GELU()]
        for _ in range(depth):
            layers += [nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode=padding_mode), nn.GELU()]
        layers += [
            nn.Dropout2d(0.1),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
            nn.AdaptiveAvgPool2d(out_grid),  # identity at 14x14; only matters if the token grid changes
        ]
        # with depth=1 this is the original layer list, so older checkpoints keep their parameter names
        self.net = nn.Sequential(*layers)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Regress albedo per cell; the sigmoid keeps it in [0, 1]."""
        return torch.sigmoid(self.net(feats).squeeze(1))


class PrithviAlbedoRegressor(nn.Module):
    """Prithvi encoder + spatial aggregation decoder.

    x: (B, 6, T, 224, 224) normalized HLS; temporal_coords: (B, T, 2) [year, doy]; location_coords: (B, 2) [lat, lon].
    """

    def __init__(
        self,
        backbone_name: str = "Prithvi-EO-2.0-300M-TL",
        num_frames: int = 4,
        fine_tune_mode: str = "lora",
        lora_rank: int = 16,
        lora_blocks: int = 4,
        decoder_hidden_dim: int = 256,
        out_grid: int = 14,
        pretrained: bool = True,
        decoder_padding_mode: str = "zeros",
        reflectance_skip: bool = False,
        decoder_depth: int = 1,
    ):
        super().__init__()
        if fine_tune_mode not in FINE_TUNE_MODES:
            raise ValueError(f"fine_tune_mode must be one of {FINE_TUNE_MODES}, got {fine_tune_mode!r}")
        self.fine_tune_mode = fine_tune_mode
        self.reflectance_skip = reflectance_skip
        self.out_grid = out_grid

        from terratorch import BACKBONE_REGISTRY

        self.backbone = BACKBONE_REGISTRY.build(
            BACKBONES.get(backbone_name, backbone_name), pretrained=pretrained, num_frames=num_frames, bands=HLS_BANDS
        )
        # reflectance skip: 6 bands x T seasons, averaged over each 16x16 block -> one value per target cell
        extra = len(HLS_BANDS) * num_frames if reflectance_skip else 0
        self.decoder = SpatialAggregationDecoder(self.backbone.embed_dim, num_frames, decoder_hidden_dim, out_grid,
                                                 padding_mode=decoder_padding_mode, extra_channels=extra,
                                                 depth=decoder_depth)
        self._set_trainable(lora_rank, lora_blocks)

    def _set_trainable(self, lora_rank: int, lora_blocks: int) -> None:
        """Freeze the backbone; in LoRA mode, add adapters to the top blocks and train only those."""
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if self.fine_tune_mode == "frozen":
            return

        n_blocks = len(self.backbone.blocks)
        top = range(n_blocks - lora_blocks, n_blocks)

        from peft import LoraConfig
        from peft.mapping import inject_adapter_in_model

        # attention and MLP linear layers of the last `lora_blocks` blocks
        pattern = rf"blocks\.({'|'.join(map(str, top))})\.(attn\.qkv|attn\.proj|mlp\.fc1|mlp\.fc2)"
        cfg = LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.05, target_modules=pattern, bias="none")
        self.backbone = inject_adapter_in_model(cfg, self.backbone)
        for n, p in self.backbone.named_parameters():
            p.requires_grad_("lora_" in n)

    @property
    def backbone_trainable(self) -> bool:
        """True when the backbone has LoRA weights to train."""
        return any(p.requires_grad for p in self.backbone.parameters())

    def train(self, mode: bool = True):
        """Standard train(), except a frozen backbone stays in eval mode."""
        super().train(mode)
        if mode and not self.backbone_trainable:
            self.backbone.eval()
        return self

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Backbone and decoder parameters separately, so each can have its own learning rate."""
        return {
            "backbone": [p for p in self.backbone.parameters() if p.requires_grad],
            "decoder": [p for p in self.decoder.parameters() if p.requires_grad],
        }

    def count_parameters(self) -> dict[str, int]:
        """Total and trainable parameter counts, for logging."""
        g = self.trainable_parameter_groups()
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable_backbone": sum(p.numel() for p in g["backbone"]),
            "trainable_decoder": sum(p.numel() for p in g["decoder"]),
        }

    def forward(self, x, temporal_coords=None, location_coords=None) -> torch.Tensor:
        """HLS stack -> (B, 14, 14) albedo."""
        # no autograd graph through the backbone when nothing in it trains
        with torch.set_grad_enabled(self.backbone_trainable and torch.is_grad_enabled()):
            feats = self.backbone.forward_features(x, temporal_coords, location_coords)
            # last layer only: drop the cls token and fold time into channels -> (B, T*E, 14, 14)
            feats = self.backbone.prepare_features_for_image_model([feats[-1]])[0]
        if self.reflectance_skip:
            # normalized reflectance averaged per target cell: (B, 6, T, H, W) -> (B, 6*T, 14, 14)
            b, c, t, h, w = x.shape
            refl = nn.functional.adaptive_avg_pool2d(x.reshape(b, c * t, h, w), self.out_grid)
            feats = torch.cat([feats, refl.to(feats.dtype)], dim=1)
        return self.decoder(feats)


class TabularMLBaseline:
    """Baseline B1: random forest on per-cell summary features from dataset.TabularFeatureExtractor."""

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int | None = None,
        random_state: int = 42,
        min_samples_leaf: int = 5,
        max_features: float | str = 1.0,
        n_jobs: int = -1,
    ):
        from sklearn.ensemble import RandomForestRegressor

        # min_samples_leaf > 1 keeps the forest small enough to hold in laptop memory (~190k train cells)
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            max_features=max_features, random_state=random_state, n_jobs=n_jobs,
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit on (n_cells, n_features) features and (n_cells,) albedo."""
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Albedo per cell."""
        return self.model.predict(X)


def build_model(config: dict):
    """Build the Prithvi regressor or the random forest from the config."""
    m = config["model"]
    name = m.get("name", "prithvi")
    if name == "prithvi":
        return PrithviAlbedoRegressor(
            backbone_name=m["backbone_name"],
            num_frames=m["num_timestamps"],
            fine_tune_mode=m["fine_tune_mode"],
            lora_rank=m["lora_rank"],
            lora_blocks=m["lora_blocks"],
            decoder_hidden_dim=m["decoder_hidden_dim"],
            out_grid=config["data"]["target_grid_px"],
            pretrained=m.get("pretrained", True),
            # defaults reproduce the original head, so older checkpoints rebuild unchanged
            decoder_padding_mode=m.get("decoder_padding_mode", "zeros"),
            reflectance_skip=bool(m.get("reflectance_skip", False)),
            decoder_depth=int(m.get("decoder_depth", 1)),
        )
    if name == "tabular_rf":
        rf = m["random_forest"]
        return TabularMLBaseline(
            rf["n_estimators"], rf["max_depth"], config["project"]["random_seed"],
            rf.get("min_samples_leaf", 5), rf.get("max_features", 1.0),
        )
    raise ValueError(f"unknown model name {name!r}")
