"""Baseline B1: random forest on per-cell summary spectral features, plus simple reference baselines.

Steps
1. Build the tabular feature table once (one row per 14x14 target cell of every chip) with
   dataset.TabularFeatureExtractor and cache it to outputs/<experiment>/features.parquet.
2. Fit the random forest on the good-quality train cells (optionally pick min_samples_leaf /
   max_features on the validation split with --tune).
3. For B1, fit three cheap reference predictors on the same train cells, for context in the report:
     ref_mean   - the train-set mean albedo everywhere (any useful model must beat this)
     ref_linear - ordinary least squares on the six temporal-mean band reflectances
     ref_liang  - the fixed Liang (2001) Landsat narrow-to-broadband shortwave albedo formula
                  (no training; the physics-based "albedo is a weighted sum of reflectances" view)
4. Write per-cell predictions for every split to outputs/<name>/predictions.parquet in the same
   format src/evaluate.py writes for the Prithvi models (chip_id, split, row, col, y, mask, pred).

Usage:
    python -m src.train_rf                      # fit B1 with config.model.random_forest settings
    python -m src.train_rf --seasonal           # fit a forest with separate features for each season
    python -m src.train_rf --tune               # small validation grid search first
    python -m src.train_rf --n-estimators 200   # faster
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.dataset import TabularFeatureExtractor

logger = logging.getLogger("train_rf")

BAND_MEANS = ["blue_mean", "green_mean", "red_mean", "nir_mean", "swir1_mean", "swir2_mean"]

# Liang (2001) shortwave broadband albedo from Landsat TM/ETM+ surface reflectance:
#   a = 0.356*blue + 0.130*red + 0.373*nir + 0.085*swir1 + 0.072*swir2 - 0.0018
LIANG_COEFS = {"blue_mean": 0.356, "red_mean": 0.130, "nir_mean": 0.373, "swir1_mean": 0.085, "swir2_mean": 0.072}
LIANG_INTERCEPT = -0.0018


# ----------------------------------------------------------------------------- features
def _chip_rows(row: dict, chips_root: Path, grid_px: int, seasonal: bool = False) -> pd.DataFrame:
    """Feature rows (one per target cell) for one chip."""
    path = Path(row["path"])
    if not path.is_absolute():
        path = chips_root / path
    with np.load(path) as z:
        hls, albedo, mask, loc = z["hls"], z["albedo"], z["qa_mask"], z["location_coords"]
    ext = TabularFeatureExtractor(grid_px=grid_px)
    df = pd.DataFrame(ext(hls, loc, seasonal=seasonal), columns=ext.feature_names(seasonal=seasonal))
    rr, cc = np.meshgrid(np.arange(grid_px), np.arange(grid_px), indexing="ij")
    df.insert(0, "chip_id", str(row["chip_id"]))
    df.insert(1, "split", row["split"])
    df.insert(2, "row", rr.ravel().astype(np.int16))
    df.insert(3, "col", cc.ravel().astype(np.int16))
    df["y"] = albedo.ravel().astype(np.float32)
    df["mask"] = mask.ravel().astype(np.uint8)
    return df


def build_feature_table(cfg: dict[str, Any], cache: Path, n_jobs: int = -1, rebuild: bool = False,
                        seasonal: bool = False) -> pd.DataFrame:
    """Feature table for every chip in the manifest; cached because reading all chips takes a while."""
    if cache.exists() and not rebuild:
        logger.info("loading cached features from %s", cache)
        return pd.read_parquet(cache)
    from joblib import Parallel, delayed

    d = cfg["data"]
    manifest = pd.read_parquet(d["manifest_path"])
    chips_root = Path(d.get("chips_dir") or Path(d["manifest_path"]).parent)
    t0 = time.time()
    parts = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_chip_rows)(r, chips_root, int(d["target_grid_px"]), seasonal=seasonal)
        for r in manifest.to_dict("records")
    )
    table = pd.concat(parts, ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache, index=False)
    logger.info("built features for %d chips (%d cells) in %.0fs -> %s", len(manifest), len(table), time.time() - t0, cache)
    return table


# ----------------------------------------------------------------------------- metrics
def masked_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """RMSE / MAE / bias / R^2 over the given (already quality-filtered) cells."""
    err = pred - y
    ss_res = float((err**2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "rmse": math.sqrt(ss_res / len(y)),
        "mae": float(np.abs(err).mean()),
        "mbe": float(err.mean()),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "n_cells": int(len(y)),
    }


# ----------------------------------------------------------------------------- models
def make_rf(n_estimators: int, max_depth, min_samples_leaf: int, max_features, seed: int, n_jobs: int):
    """Random forest regressor (same estimator as models.TabularMLBaseline)."""
    from src.models import TabularMLBaseline

    return TabularMLBaseline(
        n_estimators=n_estimators, max_depth=max_depth, random_state=seed,
        min_samples_leaf=min_samples_leaf, max_features=max_features, n_jobs=n_jobs,
    )


def tune_rf(Xtr, ytr, Xva, yva, seed: int, n_jobs: int, n_trees: int = 100, max_train: int = 100_000) -> dict:
    """Small grid on the validation split. Uses fewer trees and a train subsample to stay fast."""
    rng = np.random.default_rng(seed)
    if len(ytr) > max_train:
        idx = rng.choice(len(ytr), max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    results = []
    for leaf in (1, 5, 20):
        for mf in (1.0, 0.33):
            rf = make_rf(n_trees, None, leaf, mf, seed, n_jobs).fit(Xtr, ytr)
            rmse = masked_metrics(yva, rf.predict(Xva))["rmse"]
            results.append({"min_samples_leaf": leaf, "max_features": mf, "val_rmse": rmse})
            logger.info("tune: min_samples_leaf=%d max_features=%s -> val RMSE %.5f", leaf, mf, rmse)
    best = min(results, key=lambda r: r["val_rmse"])
    return {"grid": results, "best": best}


def fit_linear(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS coefficients [intercept, *slopes]."""
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def predict_linear(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Apply OLS coefficients."""
    return coef[0] + X @ coef[1:]


def predict_liang(df: pd.DataFrame) -> np.ndarray:
    """Liang (2001) narrow-to-broadband formula on the temporal-mean band reflectances."""
    out = np.full(len(df), LIANG_INTERCEPT, dtype=np.float64)
    for c, w in LIANG_COEFS.items():
        out += w * df[c].to_numpy(np.float64)
    return out


def write_predictions(df: pd.DataFrame, pred: np.ndarray, out_path: Path) -> None:
    """Per-cell predictions in the format shared with src/evaluate.py."""
    out = df[["chip_id", "split", "row", "col", "y", "mask"]].copy()
    out["pred"] = pred.astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)


# ----------------------------------------------------------------------------- main
def run(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Fit a random forest and write predictions and a summary."""
    out_root = Path(cfg["project"]["output_dir"])
    seasonal = args.seasonal
    ecfg = cfg.get("evaluation", {})
    baseline_exp = ecfg.get("rf_experiment", "b1_rf")
    seasonal_exp = ecfg.get("seasonal_rf_experiment", "b1_rf_seasonal")
    exp = args.experiment_name or (seasonal_exp if seasonal else baseline_exp)
    if seasonal and exp in {baseline_exp, "ref_mean", "ref_liang", "ref_linear"}:
        raise SystemExit("choose a separate experiment name for the seasonal forest")
    seed = int(cfg["project"]["random_seed"])
    rf_cfg = cfg["model"].get("random_forest", {})

    cache_name = "seasonal_features.parquet" if seasonal else "features.parquet"
    table = build_feature_table(cfg, out_root / exp / cache_name, args.n_jobs, args.rebuild_features,
                                seasonal=seasonal)
    feats = TabularFeatureExtractor.feature_names(seasonal=seasonal)
    good = table["mask"] == 1
    tr = table[good & (table["split"] == "train")]
    va = table[good & (table["split"] == "val")]
    logger.info("train cells %d, val cells %d (good quality only)", len(tr), len(va))
    Xtr, ytr = tr[feats].to_numpy(np.float32), tr["y"].to_numpy(np.float32)
    Xva, yva = va[feats].to_numpy(np.float32), va["y"].to_numpy(np.float32)

    leaf = int(args.min_samples_leaf if args.min_samples_leaf is not None else rf_cfg.get("min_samples_leaf", 5))
    mf = args.max_features if args.max_features is not None else rf_cfg.get("max_features", 1.0)
    tuning = None
    if args.tune:
        tuning = tune_rf(Xtr, ytr, Xva, yva, seed, args.n_jobs)
        leaf, mf = tuning["best"]["min_samples_leaf"], tuning["best"]["max_features"]

    n_trees = int(args.n_estimators or rf_cfg.get("n_estimators", 500))
    t0 = time.time()
    rf = make_rf(n_trees, rf_cfg.get("max_depth"), leaf, mf, seed, args.n_jobs).fit(Xtr, ytr)
    fit_s = time.time() - t0
    logger.info("fitted RF (%d trees, min_samples_leaf=%d, max_features=%s) in %.0fs", n_trees, leaf, mf, fit_s)

    # predictions for every cell (masked cells included; evaluation filters on mask)
    X_all = table[feats].to_numpy(np.float32)
    preds = {exp: rf.predict(X_all)}
    reference_summary = {}
    if not seasonal:
        preds["ref_mean"] = np.full(len(table), float(ytr.mean()))
        preds["ref_liang"] = predict_liang(table)
        lin_coef = fit_linear(tr[BAND_MEANS].to_numpy(np.float64), ytr.astype(np.float64))
        preds["ref_linear"] = predict_linear(lin_coef, table[BAND_MEANS].to_numpy(np.float64))
        reference_summary["linear_coefficients"] = dict(zip(["intercept"] + BAND_MEANS, map(float, lin_coef)))

    val_metrics = {}
    for name, p in preds.items():
        write_predictions(table, p, out_root / name / "predictions.parquet")
        val_metrics[name] = masked_metrics(yva, p[(good & (table["split"] == "val")).to_numpy()])
        logger.info("%-12s val RMSE %.5f  MAE %.5f  bias %+.5f  R2 %.3f", name, val_metrics[name]["rmse"],
                    val_metrics[name]["mae"], val_metrics[name]["mbe"], val_metrics[name]["r2"])

    importances = dict(zip(feats, map(float, rf.model.feature_importances_)))
    summary = {
        "experiment": exp,
        "feature_mode": "seasonal" if seasonal else "temporal_mean",
        "rf_params": {"n_estimators": n_trees, "max_depth": rf_cfg.get("max_depth"), "min_samples_leaf": leaf, "max_features": mf},
        "fit_seconds": fit_s,
        "n_train_cells": int(len(ytr)),
        "val_metrics": val_metrics,
        "feature_importances": dict(sorted(importances.items(), key=lambda kv: -kv[1])),
        **reference_summary,
        "tuning": tuning,
    }
    with open(out_root / exp / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if args.save_model:
        import joblib

        joblib.dump(rf.model, out_root / exp / "rf.joblib", compress=3)
    logger.info("done -> %s", out_root / exp)
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    """Command-line flags."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--experiment-name", help="override the configured experiment name for this feature mode")
    p.add_argument("--seasonal", action="store_true", help="compute separate features for each of the four seasons")
    p.add_argument("--n-estimators", type=int, help="override model.random_forest.n_estimators")
    p.add_argument("--min-samples-leaf", type=int, help="override model.random_forest.min_samples_leaf")
    p.add_argument("--max-features", type=float, help="override model.random_forest.max_features")
    p.add_argument("--tune", action="store_true", help="pick min_samples_leaf/max_features on the val split")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--rebuild-features", action="store_true", help="ignore the cached feature table")
    p.add_argument("--save-model", action="store_true", help="also save the fitted forest (can be >1 GB)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    args = parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run(cfg, args)


if __name__ == "__main__":
    main()
