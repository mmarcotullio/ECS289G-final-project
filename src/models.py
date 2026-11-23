"""Prithvi-EO-2.0 albedo regressor (frozen / LoRA / full fine-tuning) and the random forest baseline."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

BACKBONES = {"Prithvi-EO-2.0-300M-TL": "prithvi_eo_v2_300_tl"}

# HLS bands in Prithvi pretraining order; the input tensor must use this channel order.
HLS_BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]

FINE_TUNE_MODES = ("frozen", "lora", "full")


class SpatialAggregationDecoder(nn.Module):
    """(B, T*E, 14, 14) token map -> (B, 14, 14) albedo in [0, 1]."""

    def __init__(self, embed_dim: int, num_frames: int, hidden_dim: int = 256, out_grid: int = 14):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(embed_dim * num_frames, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
            nn.AdaptiveAvgPool2d(out_grid),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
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
        unfreeze_blocks: int = 4,
        decoder_hidden_dim: int = 256,
        out_grid: int = 14,
        pretrained: bool = True,
    ):
        super().__init__()
        if fine_tune_mode not in FINE_TUNE_MODES:
            raise ValueError(f"fine_tune_mode must be one of {FINE_TUNE_MODES}, got {fine_tune_mode!r}")
        self.fine_tune_mode = fine_tune_mode

        from terratorch import BACKBONE_REGISTRY

        self.backbone = BACKBONE_REGISTRY.build(
            BACKBONES.get(backbone_name, backbone_name), pretrained=pretrained, num_frames=num_frames, bands=HLS_BANDS
        )
        self.decoder = SpatialAggregationDecoder(self.backbone.embed_dim, num_frames, decoder_hidden_dim, out_grid)
        self._set_trainable(lora_rank, unfreeze_blocks)

    def _set_trainable(self, lora_rank: int, unfreeze_blocks: int) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if self.fine_tune_mode == "frozen":
            return

        n_blocks = len(self.backbone.blocks)
        top = range(n_blocks - unfreeze_blocks, n_blocks)

        if self.fine_tune_mode == "full":
            for i in top:
                for p in self.backbone.blocks[i].parameters():
                    p.requires_grad_(True)
            for p in self.backbone.norm.parameters():
                p.requires_grad_(True)
            return

        from peft import LoraConfig
        from peft.mapping import inject_adapter_in_model

        pattern = rf"blocks\.({'|'.join(map(str, top))})\.(attn\.qkv|attn\.proj|mlp\.fc1|mlp\.fc2)"
        cfg = LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.05, target_modules=pattern, bias="none")
        self.backbone = inject_adapter_in_model(cfg, self.backbone)
        for n, p in self.backbone.named_parameters():
            p.requires_grad_("lora_" in n)

    @property
    def backbone_trainable(self) -> bool:
        return any(p.requires_grad for p in self.backbone.parameters())

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and not self.backbone_trainable:
            self.backbone.eval()
        return self

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "backbone": [p for p in self.backbone.parameters() if p.requires_grad],
            "decoder": [p for p in self.decoder.parameters() if p.requires_grad],
        }

    def count_parameters(self) -> dict[str, int]:
        g = self.trainable_parameter_groups()
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable_backbone": sum(p.numel() for p in g["backbone"]),
            "trainable_decoder": sum(p.numel() for p in g["decoder"]),
        }

    def forward(self, x, temporal_coords=None, location_coords=None) -> torch.Tensor:
        with torch.set_grad_enabled(self.backbone_trainable and torch.is_grad_enabled()):
            feats = self.backbone.forward_features(x, temporal_coords, location_coords)
            feats = self.backbone.prepare_features_for_image_model([feats[-1]])[0]
        return self.decoder(feats)


class TabularMLBaseline:
    """Baseline B1: random forest on per-cell summary features from dataset.TabularFeatureExtractor."""

    def __init__(self, n_estimators: int = 500, max_depth: int | None = None, random_state: int = 42):
        from sklearn.ensemble import RandomForestRegressor

        self.model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=-1)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def build_model(config: dict):
    m = config["model"]
    name = m.get("name", "prithvi")
    if name == "prithvi":
        return PrithviAlbedoRegressor(
            backbone_name=m["backbone_name"],
            num_frames=m["num_timestamps"],
            fine_tune_mode=m["fine_tune_mode"],
            lora_rank=m["lora_rank"],
            unfreeze_blocks=m["unfreeze_blocks"],
            decoder_hidden_dim=m["decoder_hidden_dim"],
            out_grid=config["data"]["target_grid_px"],
            pretrained=m.get("pretrained", True),
        )
    if name == "tabular_rf":
        rf = m["random_forest"]
        return TabularMLBaseline(rf["n_estimators"], rf["max_depth"], config["project"]["random_seed"])
    raise ValueError(f"unknown model name {name!r}")
