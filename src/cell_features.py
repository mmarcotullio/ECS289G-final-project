"""Per-cell test table for the vegetation-structure analysis (shared by the scripts/fig_*.py figures).

One row per good-quality 500 m test cell with:
  * errors: squared error of B1 (random forest), B2 (frozen Prithvi) and the fine-tuned model
    (B2 and fine-tuned: squared error averaged over their seed runs, no test-time augmentation);
  * 30 m structure from the HLS chip: mean NDVI, NDVI standard deviation ("patchiness"), and brightness
    (mean reflectance over bands and seasons); plus the MODIS albedo target;
  * the 0.25 deg spatial cell, the unit the bootstrap resamples (as in src.evaluate).

NDVI uses the four-season mean red/NIR (same formula as data_pipeline.py). Pixels with NIR + red < 0.01
are skipped and NDVI is clipped to [-1, 1]; without this, near-black pixels give impossible values.

Needs outputs/ensemble/<run>.npz (python -m src.ensemble predict) and outputs/b1_rf/predictions.parquet.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import spatial_cell

logger = logging.getLogger("cell_features")

GRID = 14
BLOCK = 16  # 30 m pixels per target cell side


def _block(a: np.ndarray) -> np.ndarray:
    """(224, 224) -> (14, 14, 256): the 30 m pixels of each target cell."""
    return a.reshape(GRID, BLOCK, GRID, BLOCK).transpose(0, 2, 1, 3).reshape(GRID, GRID, BLOCK * BLOCK)


def chip_structure(hls: np.ndarray) -> dict[str, np.ndarray]:
    """(6, T, 224, 224) raw HLS -> per-cell (14, 14) mean NDVI, NDVI std and brightness."""
    refl = hls.astype(np.float32) / 10000.0
    red, nir = refl[2].mean(0), refl[3].mean(0)
    den = nir + red
    ndvi = np.where(den > 0.01, (nir - red) / np.maximum(den, 1e-6), np.nan).clip(-1, 1)
    with np.errstate(all="ignore"):
        return {
            "ndvi_mean": np.nanmean(_block(ndvi), -1),
            "ndvi_std": np.nanstd(_block(ndvi), -1),
            "bright": _block(refl.mean((0, 1))).mean(-1),
        }


def load_test_cells(cfg: dict, cache: Path | None = None, rebuild: bool = False) -> pd.DataFrame:
    """The per-cell table described in the module docstring (cached as parquet)."""
    out_root = Path(cfg["project"]["output_dir"])
    cache = cache or out_root / "evaluation" / "cell_features.parquet"
    if cache.exists() and not rebuild:
        return pd.read_parquet(cache)

    ens_dir = Path(cfg["ensemble"].get("output_dir", "outputs/ensemble"))
    seeds = list(cfg["ensemble"]["seed_group"])
    frozen = list(cfg["ensemble"].get("frozen_group") or [cfg["ensemble"].get("frozen_run", "b2_frozen")])   # B2 seed runs
    runs = {r: np.load(ens_dir / f"{r}.npz") for r in frozen + seeds}
    ids = runs[frozen[0]]["test_chip_id"]
    y = runs[frozen[0]]["test_y"]
    good = runs[frozen[0]]["test_mask"] == 1
    for r in frozen[1:] + seeds:
        if not (runs[r]["test_chip_id"] == ids).all():
            raise RuntimeError(f"{r}: chip order differs from {frozen[0]}")
    se_b2 = np.mean([(runs[r]["test_plain"] - y) ** 2 for r in frozen], axis=0)
    se_tuned = np.mean([(runs[r]["test_plain"] - y) ** 2 for r in seeds], axis=0)

    rf = pd.read_parquet(out_root / cfg["evaluation"].get("rf_experiment", "b1_rf") / "predictions.parquet")
    rf = rf[rf["split"] == "test"].assign(chip_id=lambda d: d["chip_id"].astype(str))
    rf = rf.set_index(["chip_id", "row", "col"])["pred"]
    se_rf = np.stack([(rf.loc[c].sort_index().values.reshape(GRID, GRID) - y[i]) ** 2 for i, c in enumerate(ids)])

    d = cfg["data"]
    man = pd.read_parquet(d["manifest_path"]).set_index("chip_id")
    chips_root = Path(d.get("chips_dir") or Path(d["manifest_path"]).parent)
    feats = {k: np.zeros((len(ids), GRID, GRID)) for k in ("ndvi_mean", "ndvi_std", "bright")}
    for i, c in enumerate(ids):
        with np.load(chips_root / man.loc[c, "path"]) as z:
            for k, v in chip_structure(z["hls"]).items():
                feats[k][i] = v

    rr, cc = np.meshgrid(np.arange(GRID), np.arange(GRID), indexing="ij")
    chip_idx = np.repeat(np.arange(len(ids)), GRID * GRID).reshape(len(ids), GRID, GRID)
    scell = spatial_cell(man.loc[ids, "lat"].values, man.loc[ids, "lon"].values, float(cfg["splitting"]["cell_size_deg"]))
    table = pd.DataFrame({
        "chip_id": ids[chip_idx[good]], "row": np.broadcast_to(rr, y.shape)[good], "col": np.broadcast_to(cc, y.shape)[good],
        "scell": scell[chip_idx[good]], "albedo": y[good],
        "se_b1": se_rf[good], "se_b2": se_b2[good], "se_tuned": se_tuned[good],
        **{k: v[good] for k, v in feats.items()},
    })
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache, index=False)
    logger.info("cell table: %d cells, %d chips, %d spatial cells -> %s", len(table), len(ids), table.scell.nunique(), cache)
    return table


def binned_gain(df: pd.DataFrame, var: str, ref: str, model: str, n_bins: int = 8, n_boot: int = 1000,
                level: float = 0.95, seed: int = 42) -> pd.DataFrame:
    """% RMSE reduction of `model` over `ref` (columns se_<name>) in equal-count bins of `var`.

    Intervals come from a cluster bootstrap over spatial cells: each draw resamples the spatial cells with
    replacement, and every bin is recomputed from the same draw.
    """
    bins = pd.qcut(df[var], n_bins, labels=False, duplicates="drop")
    k = int(bins.max()) + 1
    cells, cell_idx = np.unique(df["scell"].values, return_inverse=True)
    sums = {}
    for name in (ref, model):  # per spatial cell x bin sums of squared error
        s = np.zeros((len(cells), k))
        np.add.at(s, (cell_idx, bins.values), df[f"se_{name}"].values)
        sums[name] = s
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(cells), len(cells)), minlength=len(cells)) for _ in range(n_boot)])
    with np.errstate(all="ignore"):
        boot = 100 * (1 - np.sqrt((w @ sums[model]) / (w @ sums[ref])))   # counts cancel in the ratio
        point = 100 * (1 - np.sqrt(sums[model].sum(0) / sums[ref].sum(0)))
    lo, hi = np.nanpercentile(boot, [100 * (1 - level) / 2, 100 * (1 + level) / 2], axis=0)
    g = df.groupby(bins)[var]
    return pd.DataFrame({"bin": range(k), "x_median": g.median().values, "x_low": g.min().values,
                         "x_high": g.max().values, "n_cells": g.size().values, "gain": point, "ci_low": lo, "ci_high": hi})
