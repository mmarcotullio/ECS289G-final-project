"""Spatial splitting and PyTorch spatiotemporal dataset.

1. create_splits: group chips into cell_size_deg lat/lon cells and assign whole cells to
   train/val/test, so no test chip shares a cell with a training chip.

2. AlbedoChipDataset(torch.utils.data.Dataset)
   - Loads multi-temporal HLS inputs (6, T, 224, 224), normalized with Prithvi-EO-2.0 statistics.
   - Loads the 14x14 Black-Sky albedo target, quality mask, and time/location coordinates.
   - Applies synchronized flips/rotations to inputs and targets during training.

3. TabularFeatureExtractor (random forest baselines): per-cell band means/stds, NDVI, SAVI, EVI, lat/lon,
   from the four-season mean or from each season separately.

Chip file format (one .npz per chip, written by data_pipeline.py):
    hls             float32 (6, T, 224, 224)  HLS surface reflectance scaled by 10000 (raw HLS ints)
    albedo          float32 (14, 14)          MCD43A3 Albedo_BSA_shortwave, 0..1, mean of the good seasonal retrievals
    qa_mask         uint8   (14, 14)          1 = enough full BRDF inversions to trust the cell, 0 = ignore
    temporal_coords float32 (T, 2)            [year, day_of_year] per composite
    location_coords float32 (2,)              [lat, lon] of chip centre
    ndvi_mean, clear_fraction, wc_fractions   chip NDVI, worst seasonal clear-pixel share, WorldCover class shares
Manifest (parquet): columns chip_id, path, lat, lon, year, ndvi_mean, qa_fraction, clear_fraction, split.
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


def create_splits(manifest, cell_size_deg: float = 0.25, ratios=(0.70, 0.15, 0.15), seed: int = 42):
    """Add a `split` column by assigning whole lat/lon cells to train/val/test."""
    cells = (np.floor(manifest["lat"] / cell_size_deg).astype(int).astype(str) + "_"
             + np.floor(manifest["lon"] / cell_size_deg).astype(int).astype(str))
    # shuffle cells rather than chips, so neighbouring chips land in the same split
    unique = np.array(sorted(cells.unique()))
    np.random.default_rng(seed).shuffle(unique)
    n = len(unique)
    n_train, n_val = int(round(ratios[0] * n)), int(round(ratios[1] * n))
    label = {c: "train" for c in unique[:n_train]}
    label.update({c: "val" for c in unique[n_train:n_train + n_val]})
    label.update({c: "test" for c in unique[n_train + n_val:]})
    out = manifest.copy()
    out["split"] = cells.map(label)
    return out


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
        # chip paths in the manifest are relative to its own folder unless chips_root says otherwise
        if "split" in self.manifest.columns:
            self.manifest = self.manifest[self.manifest["split"] == split].reset_index(drop=True)
        self.chips_root = Path(chips_root) if chips_root is not None else Path(manifest_path).parent
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        """Number of chips in this split."""
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Load one chip: normalized input, target, mask, and coordinates."""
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

        x = normalize_hls(hls)
        if self.augment:
            x, albedo, mask = _random_dihedral([x, albedo, mask], self.rng)

        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(albedo),
            "mask": torch.from_numpy(mask),
            "temporal_coords": torch.from_numpy(temporal),
            "location_coords": torch.from_numpy(location),
            "chip_id": str(row["chip_id"]),
        }


class TabularFeatureExtractor:
    """Per-cell band means/stds and vegetation indices, plus chip coordinates."""

    SEASONS = ("winter", "spring", "summer", "autumn")

    def __init__(self, grid_px: int = 14, savi_l: float = 0.5):
        self.grid_px = grid_px
        self.savi_l = savi_l

    @staticmethod
    def feature_names(seasonal: bool = False) -> list[str]:
        """Column names, in the order __call__ returns them."""
        bands = ["blue", "green", "red", "nir", "swir1", "swir2"]
        spectral = [f"{b}_mean" for b in bands] + [f"{b}_std" for b in bands] + ["ndvi", "savi", "evi"]
        if seasonal:
            spectral = [f"{season}_{name}" for season in TabularFeatureExtractor.SEASONS for name in spectral]
        return spectral + ["lat", "lon"]

    def __call__(self, hls: np.ndarray, location: np.ndarray, seasonal: bool = False) -> np.ndarray:
        """hls (6, T, H, W) raw ints; returns (grid_px*grid_px, n_features)."""
        hls = hls.astype(np.float32) / 10000.0
        if seasonal:
            if hls.shape[1] != len(self.SEASONS):
                raise ValueError("seasonal features require four HLS frames ordered winter through autumn")
            spectral = np.concatenate([self._spectral_features(frame) for frame in hls.transpose(1, 0, 2, 3)])
        else:
            spectral = self._spectral_features(hls.mean(1))
        coords = np.broadcast_to(np.asarray(location, dtype=spectral.dtype)[:, None], (2, self.grid_px**2))
        return np.concatenate([spectral, coords]).T

    def _spectral_features(self, hls: np.ndarray) -> np.ndarray:
        """(6, H, W) reflectance -> (15, n_cells): band means, band stds, NDVI, SAVI, EVI."""
        blk = hls.shape[-1] // self.grid_px
        blocks = hls.reshape(6, self.grid_px, blk, self.grid_px, blk)  # one 16x16 block per target cell
        means = blocks.mean((2, 4))  # (6, G, G)
        stds = blocks.std((2, 4))  # within-cell spread, a rough texture measure
        blue, red, nir = means[0], means[2], means[3]
        ndvi = (nir - red) / (nir + red + 1e-6)
        savi = (1 + self.savi_l) * (nir - red) / (nir + red + self.savi_l + 1e-6)
        evi = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + 1e-6)
        feats = np.concatenate([means, stds, ndvi[None], savi[None], evi[None]], axis=0)
        return feats.reshape(feats.shape[0], -1)
