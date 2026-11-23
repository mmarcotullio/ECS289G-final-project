"""Spatial block splitting and PyTorch spatiotemporal dataset.

1. Spatial splitting (create_splits): assign chips to 50 km blocks and partition blocks into
   train/val/test with a 5 km buffer. Implemented alongside data_pipeline.py; until then the
   manifest's `split` column is taken as given.

2. AlbedoChipDataset(torch.utils.data.Dataset)
   - Loads multi-temporal HLS inputs (6, T, 224, 224), normalized with Prithvi-EO-2.0 statistics.
   - Loads the 14x14 Black-Sky albedo target, quality mask, SW_down, K_alpha and land-cover.
   - Applies synchronized flips/rotations to inputs and targets during training.

3. TabularFeatureExtractor (Baseline B1): per-cell band means/stds, NDVI, SAVI, EVI, lat/lon.

Chip file format (one .npz per chip, written by data_pipeline.py):
    hls             float32 (6, T, 224, 224)  HLS surface reflectance scaled by 10000 (raw HLS ints)
    albedo          float32 (14, 14)          MCD43A3 Albedo_BSA_shortwave, 0..1
    qa_mask         uint8   (14, 14)          1 = good BRDF inversion, 0 = poor/missing
    temporal_coords float32 (T, 2)            [year, day_of_year] per composite
    location_coords float32 (2,)              [lat, lon] of chip centre
    sw_down         float32 (14, 14)          ERA5 downward shortwave, W/m^2
    k_alpha         float32 (14, 14)          radiative kernel
    landcover       uint8   (224, 224)        bare-soil / shrubland class map
Manifest (parquet): columns chip_id, path, split, lat, lon, veg_fraction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

# Prithvi-EO-2.0 pretraining statistics, in HLS band order [Blue, Green, Red, NIR_Narrow, SWIR1, SWIR2].
# Reflectance values are the raw HLS integers (reflectance * 10000).
PRITHVI_V2_MEAN = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
PRITHVI_V2_STD = [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]


def normalize_hls(hls: np.ndarray) -> np.ndarray:
    """(6, T, H, W) raw HLS ints -> z-scored float32 using Prithvi-EO-2.0 statistics."""
    mean = np.asarray(PRITHVI_V2_MEAN, dtype=np.float32)[:, None, None, None]
    std = np.asarray(PRITHVI_V2_STD, dtype=np.float32)[:, None, None, None]
    return ((hls.astype(np.float32) - mean) / std).astype(np.float32)


def _random_dihedral(x_list: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Apply the same random flip/rotation to every array over its last two axes."""
    k = int(rng.integers(0, 4))
    flip = bool(rng.integers(0, 2))
    out = []
    for a in x_list:
        a = np.rot90(a, k, axes=(-2, -1))
        if flip:
            a = np.flip(a, axis=-1)
        out.append(np.ascontiguousarray(a))
    return out


class AlbedoChipDataset(Dataset):
    """Reads chips listed in a manifest parquet for one split."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        chips_root: str | Path | None = None,
        augment: bool = False,
        seed: int = 0,
    ):
        import pandas as pd

        self.manifest = pd.read_parquet(manifest_path)
        if "split" in self.manifest.columns:
            self.manifest = self.manifest[self.manifest["split"] == split].reset_index(drop=True)
        self.chips_root = Path(chips_root) if chips_root is not None else Path(manifest_path).parent
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.manifest.iloc[idx]
        path = Path(row["path"])
        if not path.is_absolute():
            path = self.chips_root / path
        with np.load(path) as z:
            hls = z["hls"]
            albedo = z["albedo"].astype(np.float32)
            mask = z["qa_mask"].astype(np.float32)
            temporal = z["temporal_coords"].astype(np.float32)
            location = z["location_coords"].astype(np.float32)
            sw_down = z["sw_down"].astype(np.float32) if "sw_down" in z else np.zeros_like(albedo)
            k_alpha = z["k_alpha"].astype(np.float32) if "k_alpha" in z else np.ones_like(albedo)

        x = normalize_hls(hls)
        if self.augment:
            x, albedo, mask, sw_down, k_alpha = _random_dihedral([x, albedo, mask, sw_down, k_alpha], self.rng)

        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(albedo),
            "mask": torch.from_numpy(mask),
            "temporal_coords": torch.from_numpy(temporal),
            "location_coords": torch.from_numpy(location),
            "sw_down": torch.from_numpy(sw_down),
            "k_alpha": torch.from_numpy(k_alpha),
            "chip_id": str(row["chip_id"]),
        }


class TabularFeatureExtractor:
    """Baseline B1 features: per 16x16 block band means/stds, NDVI, SAVI, EVI, lat/lon."""

    def __init__(self, grid_px: int = 14, savi_l: float = 0.5):
        self.grid_px = grid_px
        self.savi_l = savi_l

    @staticmethod
    def feature_names() -> list[str]:
        bands = ["blue", "green", "red", "nir", "swir1", "swir2"]
        return [f"{b}_mean" for b in bands] + [f"{b}_std" for b in bands] + ["ndvi", "savi", "evi", "lat", "lon"]

    def __call__(self, hls: np.ndarray, location: np.ndarray) -> np.ndarray:
        """hls (6, T, H, W) raw ints; returns (grid_px*grid_px, n_features)."""
        hls = hls.astype(np.float32) / 10000.0
        tmean = hls.mean(1)  # (6, H, W) temporal mean
        H = tmean.shape[-1]
        blk = H // self.grid_px
        blocks = tmean.reshape(6, self.grid_px, blk, self.grid_px, blk)
        means = blocks.mean((2, 4))  # (6, G, G)
        stds = blocks.std((2, 4))
        blue, red, nir = means[0], means[2], means[3]
        ndvi = (nir - red) / (nir + red + 1e-6)
        savi = (1 + self.savi_l) * (nir - red) / (nir + red + self.savi_l + 1e-6)
        evi = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + 1e-6)
        lat = np.full_like(ndvi, location[0])
        lon = np.full_like(ndvi, location[1])
        feats = np.concatenate([means, stds, ndvi[None], savi[None], evi[None], lat[None], lon[None]], axis=0)
        return feats.reshape(feats.shape[0], -1).T
