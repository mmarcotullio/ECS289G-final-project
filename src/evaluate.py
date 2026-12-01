"""Evaluation & hypothesis testing on the spatially held-out test split.

Two stages (run both with `all`):

  predict  Run the trained Prithvi checkpoints (B2 frozen probe, LoRA fine-tuned) over the test
           (and val) chips and write per-cell predictions to outputs/<experiment>/predictions.parquet.
           B1 and the reference predictors already write theirs in src/train_rf.py.

  report   Compare every model that has a predictions file, on the good-quality test cells:
           1. Black-sky albedo metrics: RMSE, MAE, MBE, R^2 (pooled over 500m cells).
           2. Vegetation stratification: the same metrics per quartile of chip mean NDVI.
           3. Significance: 95% CIs from a cluster bootstrap over the 0.25 deg spatial cells, and
              paired Wilcoxon signed-rank tests on per-chip MSE (LoRA vs B1, LoRA vs B2, B2 vs B1).
           4. The hypothesis check: does the fine-tuned model cut RMSE by >= 10% vs B1?
           Writes CSV/JSON tables, PNG figures and a paste-ready summary.md to outputs/evaluation/.

Usage:
    python -m src.evaluate all                       # predict (if needed) + report
    python -m src.evaluate predict --device mps      # Apple-silicon GPU; cuda / cpu also work
    python -m src.evaluate report                    # tables + figures from existing predictions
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

logger = logging.getLogger("evaluate")

# display name and colour per experiment (colour follows the model in every figure)
MODEL_STYLE = {
    "b1_rf": ("B1 Random forest", "#257de0"),
    "b1_rf_seasonal": ("Seasonal random forest", "#7b58a8"),
    "final_baseline/b2_frozen_deep3_e50": ("B2 Frozen Prithvi", "#f47230"),
    "final_baseline/b2_frozen_deep3_e50_s1": ("B2 Frozen Prithvi, seed 1", "#f47230"),
    "final_baseline/b2_frozen_deep3_e50_s2": ("B2 Frozen Prithvi, seed 2", "#f47230"),
    "final_LoRA_method/lora_lr5e-4_rep_deep3_e50": ("Fine-tuned Prithvi", "#6c5ce7"),
    "final_LoRA_method/lora_lr5e-4_rep_deep3_e50_s1": ("Fine-tuned Prithvi, seed 1", "#6c5ce7"),
    "final_LoRA_method/lora_lr5e-4_rep_deep3_e50_s2": ("Fine-tuned Prithvi, seed 2", "#6c5ce7"),
    "b2_frozen": ("Original frozen (1-layer, 30 ep)", "#f9a97f"),
    "prithvi_lora": ("Original LoRA (1-layer, 30 ep)", "#00b894"),
    "ref_linear": ("Linear on 6 bands", "#5b5b5b"),
    "ref_liang": ("Liang (2001) formula", "#8f8f8f"),
    "ref_mean": ("Train-set mean", "#bdbdbd"),
}
PRIMARY = ["b1_rf", "final_baseline/b2_frozen_deep3_e50", "final_LoRA_method/lora_lr5e-4_rep_deep3_e50"]   # fallback when a config has no evaluation section


def primary_models(cfg: dict) -> list[str]:
    """B1, B2 and the fine-tuned run named in the config (first and last of prithvi_experiments)."""
    e = cfg.get("evaluation", {})
    prithvi = list(e.get("prithvi_experiments", PRIMARY[1:]))
    return [e.get("rf_experiment", "b1_rf"), prithvi[0], prithvi[-1]]


def label(name: str) -> str:
    """Readable model name."""
    return MODEL_STYLE.get(name, (name, None))[0]


def color(name: str) -> str:
    """Fixed model colour."""
    return MODEL_STYLE.get(name, (None, "#444444"))[1]


def load_config(path: str | Path) -> dict[str, Any]:
    """Read the YAML config."""
    with open(path) as f:
        return yaml.safe_load(f)


def spatial_cell(lat, lon, cell_size_deg: float) -> pd.Series:
    """Same 0.25 deg cell id used by dataset.create_splits; the bootstrap resamples these."""
    return (np.floor(np.asarray(lat) / cell_size_deg).astype(int).astype(str) + "_"
            + np.floor(np.asarray(lon) / cell_size_deg).astype(int).astype(str))


# ============================================================================= stage 1: predict
def pick_device(name: str | None):
    """cuda > mps > cpu unless one is given."""
    import torch

    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_prithvi(ckpt_path: Path, device):
    """Rebuild the model from the config stored in the checkpoint and load the trained weights."""
    import torch

    from src.models import build_model

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = build_model(cfg)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    trained = set(state["model"])
    not_loaded = [k for k in trained if k in unexpected]
    if not_loaded:
        raise RuntimeError(f"{ckpt_path}: {len(not_loaded)} trained tensors did not match the model, e.g. {not_loaded[:3]}")
    model.to(device).eval()
    return model, cfg, state


def predict_prithvi(cfg: dict, exp: str, splits: list[str], device, batch_size: int, num_workers: int,
                    overwrite: bool = False) -> Path | None:
    """Per-cell predictions of one Prithvi checkpoint for the given splits."""
    import torch
    from torch.utils.data import DataLoader

    from src.dataset import AlbedoChipDataset

    out_path = Path(cfg["project"]["output_dir"]) / exp / "predictions.parquet"
    ckpt = Path(cfg["project"].get("checkpoint_dir", "checkpoints")) / exp / "best.pt"
    if out_path.exists() and not overwrite:
        logger.info("%s: predictions exist (%s), skipping; use --overwrite to redo", exp, out_path)
        return out_path
    if not ckpt.exists():
        logger.warning("%s: no checkpoint at %s, skipping", exp, ckpt)
        return None

    model, ckpt_cfg, state = load_prithvi(ckpt, device)
    use_coords = bool(ckpt_cfg["model"].get("use_temporal_location_metadata", True))
    logger.info("%s: loaded epoch %d checkpoint (val RMSE %.5f) on %s", exp, state["epoch"], state["metrics"]["val_rmse"], device)
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    d = cfg["data"]
    g = int(d["target_grid_px"])
    rr, cc = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    frames = []
    for split in splits:
        ds = AlbedoChipDataset(d["manifest_path"], split, d.get("chips_dir"), augment=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        t0 = time.time()
        with torch.no_grad():
            for i, b in enumerate(dl):
                x = b["x"].to(device)
                tc = b["temporal_coords"].to(device) if use_coords else None
                lc = b["location_coords"].to(device) if use_coords else None
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    pred = model(x, tc, lc)
                pred = pred.float().cpu().numpy()
                for j, cid in enumerate(b["chip_id"]):
                    frames.append(pd.DataFrame({
                        "chip_id": cid, "split": split, "row": rr.ravel().astype(np.int16), "col": cc.ravel().astype(np.int16),
                        "y": b["y"][j].numpy().ravel(), "mask": b["mask"][j].numpy().ravel().astype(np.uint8),
                        "pred": pred[j].ravel(),
                    }))
                if (i + 1) % 10 == 0:
                    logger.info("%s %s: %d/%d batches (%.0fs)", exp, split, i + 1, len(dl), time.time() - t0)
        logger.info("%s %s: %d chips in %.0fs", exp, split, len(ds), time.time() - t0)
    out = pd.concat(frames, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    logger.info("%s -> %s", exp, out_path)
    del model
    return out_path


# ============================================================================= stage 2: metrics
def pooled_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, MBE (pred - obs), R^2 pooled over cells."""
    e = p - y
    sse = float((e**2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    return {"rmse": math.sqrt(sse / len(y)), "mae": float(np.abs(e).mean()), "mbe": float(e.mean()),
            "r2": 1 - sse / sst if sst > 0 else float("nan"), "n_cells": int(len(y))}


def group_sums(df: pd.DataFrame, models: list[str], group: str) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Per-group sufficient statistics, so bootstrap replicates are a matrix product."""
    gcodes, gnames = pd.factorize(df[group], sort=True)
    G = len(gnames)
    y = df["y"].to_numpy(np.float64)
    base = np.zeros((G, 3))
    np.add.at(base, gcodes, np.column_stack([np.ones_like(y), y, y**2]))
    per_model = {}
    for m in models:
        e = df[m].to_numpy(np.float64) - y
        s = np.zeros((G, 3))
        np.add.at(s, gcodes, np.column_stack([e**2, np.abs(e), e]))
        per_model[m] = s
    return base, per_model, np.asarray(gnames)


def bootstrap(df: pd.DataFrame, models: list[str], group: str, n_boot: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Cluster bootstrap: resample spatial cells with replacement; returns replicate arrays per metric."""
    base, per_model, _ = group_sums(df, models, group)
    G = base.shape[0]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(np.float64)  # (B, G) resample counts
    n, sy, syy = (W @ base).T
    sst = syy - sy**2 / n
    out = {}
    for m, s in per_model.items():
        sse, sae, se = (W @ s).T
        out[m] = {"rmse": np.sqrt(sse / n), "mae": sae / n, "mbe": se / n, "r2": 1 - sse / sst}
    return out


def ci(a: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval."""
    lo = (1 - level) / 2
    return float(np.nanquantile(a, lo)), float(np.nanquantile(a, 1 - lo))


def chip_mse(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Per-chip MSE for each model (the unit for the paired Wilcoxon tests)."""
    sq = pd.DataFrame({m: (df[m] - df["y"]) ** 2 for m in models})
    sq["chip_id"] = df["chip_id"].values
    out = sq.groupby("chip_id", sort=True)[models].mean()
    out["n"] = sq.groupby("chip_id", sort=True).size()
    out["ndvi_mean"] = df.groupby("chip_id", sort=True)["ndvi_mean"].first()
    return out.reset_index()


def compare(df: pd.DataFrame, boot: dict, a: str, b: str, level: float, chip: pd.DataFrame) -> dict[str, Any]:
    """Model a vs reference b: RMSE reduction (%) with bootstrap CI, and a paired Wilcoxon test."""
    from scipy.stats import wilcoxon

    ra, rb = pooled_metrics(df["y"].values, df[a].values)["rmse"], pooled_metrics(df["y"].values, df[b].values)["rmse"]
    red = 100 * (rb - ra) / rb
    red_boot = 100 * (boot[b]["rmse"] - boot[a]["rmse"]) / boot[b]["rmse"]
    d = chip[a] - chip[b]
    if np.allclose(d, 0):
        stat, pval = float("nan"), 1.0
    else:
        res = wilcoxon(chip[a], chip[b], alternative="two-sided", zero_method="wilcox")
        stat, pval = float(res.statistic), float(res.pvalue)
    return {
        "model": a, "reference": b, "rmse_model": ra, "rmse_reference": rb,
        "rmse_reduction_pct": red, "ci_low": ci(red_boot, level)[0], "ci_high": ci(red_boot, level)[1],
        "p_boot_not_better": float((red_boot <= 0).mean()),
        "chips_model_better": int((d < 0).sum()), "n_chips": int(len(d)),
        "wilcoxon_stat": stat, "wilcoxon_p": pval,
    }


# ============================================================================= assembling predictions
def load_predictions(cfg: dict, models: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Wide table of test predictions (one column per model) for cells every model covers."""
    out_root = Path(cfg["project"]["output_dir"])
    wide, found = None, []
    for m in models:
        p = out_root / m / "predictions.parquet"
        if not p.exists():
            logger.warning("no predictions for %s (%s); it is left out", m, p)
            continue
        df = pd.read_parquet(p)
        df = df[df["split"] == "test"][["chip_id", "row", "col", "y", "mask", "pred"]].rename(columns={"pred": m})
        if wide is None:
            wide = df
        else:
            wide = wide.merge(df[["chip_id", "row", "col", m]], on=["chip_id", "row", "col"], how="inner")
        found.append(m)
    if wide is None:
        raise SystemExit("no predictions found; run `python -m src.train_rf` and `python -m src.evaluate predict` first")
    manifest = pd.read_parquet(cfg["data"]["manifest_path"])[["chip_id", "lat", "lon", "year", "ndvi_mean"]]
    manifest["chip_id"] = manifest["chip_id"].astype(str)
    wide["chip_id"] = wide["chip_id"].astype(str)
    wide = wide.merge(manifest, on="chip_id", how="left")
    wide["cell"] = spatial_cell(wide["lat"], wide["lon"], float(cfg["splitting"]["cell_size_deg"]))
    wide = wide[wide["mask"] == 1].reset_index(drop=True)
    return wide, found


# ============================================================================= figures
def _plt():
    """Matplotlib with the shared figure style (headless backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.bbox": "tight",
    })
    return plt


def fig_rmse_bars(overall: pd.DataFrame, target: float | None, path: Path) -> None:
    """Test RMSE per model with bootstrap CIs; dashed line = RMSE the LoRA model needed to hit."""
    plt = _plt()
    d = overall.sort_values("rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(d) + 0.9))
    y = np.arange(len(d))
    ax.barh(y, d["rmse"], color=[color(m) for m in d["model"]], height=0.6, edgecolor="white", linewidth=1)
    ax.errorbar(d["rmse"], y, xerr=[d["rmse"] - d["rmse_ci_low"], d["rmse_ci_high"] - d["rmse"]],
                fmt="none", ecolor="#333333", elinewidth=1, capsize=3)
    for yi, v in zip(y, d["rmse"]):
        ax.text(v, yi + 0.33, f" {v:.4f}", va="center", fontsize=8, color="#333333")
    ax.set_yticks(y, [label(m) for m in d["model"]])
    if target is not None:
        ax.axvline(target, ls="--", lw=1, color="#333333")
        ax.text(target, len(d) - 0.4, " 10% below B1", fontsize=8, va="bottom", color="#333333")
    ax.set_xlabel("Test RMSE, black-sky shortwave albedo (95% cluster-bootstrap CI)")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_ndvi_quartiles(strat: pd.DataFrame, models: list[str], path: Path) -> None:
    """RMSE per NDVI quartile, one line per model."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    qs = sorted(strat["quartile"].unique())
    x = np.arange(len(qs))
    offs = np.linspace(-0.12, 0.12, len(models)) if len(models) > 1 else [0]
    for o, m in zip(offs, models):
        d = strat[strat["model"] == m].set_index("quartile").loc[qs]
        dashed = m.startswith("ref_")
        ax.errorbar(x + o, d["rmse"], yerr=[d["rmse"] - d["rmse_ci_low"], d["rmse_ci_high"] - d["rmse"]],
                    color=color(m), marker="o", ms=5, lw=1.6, ls="--" if dashed else "-", capsize=2, label=label(m))
    ticks = [f"{q}\n{r}" for q, r in zip(qs, strat.drop_duplicates("quartile").set_index("quartile").loc[qs, "ndvi_range"])]
    ax.set_xticks(x, ticks)
    ax.set_xlabel("Chip mean NDVI quartile (Q1 sparsest)")
    ax.set_ylabel("Test RMSE")
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_scatter(df: pd.DataFrame, models: list[str], path: Path) -> None:
    """Predicted vs observed albedo, one hexbin panel per model."""
    plt = _plt()
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.2), sharex=True, sharey=True, squeeze=False)
    lo, hi = np.nanquantile(np.concatenate([df["y"].values] + [df[m].values for m in models]), [0.001, 0.999])
    for ax, m in zip(axes[0], models):
        ax.hexbin(df["y"], df[m], gridsize=60, extent=(lo, hi, lo, hi), mincnt=1, bins="log", cmap="Blues")
        ax.plot([lo, hi], [lo, hi], color="#333333", lw=0.8, ls="--")
        mt = pooled_metrics(df["y"].values, df[m].values)
        ax.set_title(label(m))
        ax.text(0.03, 0.97, f"RMSE {mt['rmse']:.4f}\nR² {mt['r2']:.3f}\nbias {mt['mbe']:+.4f}",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlabel("MODIS black-sky albedo")
        ax.grid(False)
    axes[0][0].set_ylabel("Predicted")
    fig.savefig(path)
    plt.close(fig)


def fig_bias_by_albedo(df: pd.DataFrame, models: list[str], path: Path, n_bins: int = 10) -> None:
    """Mean error per decile of observed albedo (shows regression toward the mean)."""
    plt = _plt()
    bins = pd.qcut(df["y"], n_bins, duplicates="drop")
    centers = df.groupby(bins, observed=True)["y"].mean()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for m in models:
        mbe = (df[m] - df["y"]).groupby(bins, observed=True).mean()
        ax.plot(centers.values, mbe.values, marker="o", ms=4, lw=1.6, color=color(m), label=label(m),
                ls="--" if m.startswith("ref_") else "-")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xlabel("Observed albedo (decile means)")
    ax.set_ylabel("Mean error (pred − obs)")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_training_curves(cfg: dict, exps: list[str], path: Path) -> bool:
    """Validation RMSE per epoch from outputs/<exp>/metrics.jsonl, if those logs are present."""
    out_root = Path(cfg["project"]["output_dir"])
    logs = {e: out_root / e / "metrics.jsonl" for e in exps if (out_root / e / "metrics.jsonl").exists()}
    if not logs:
        return False
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), sharex=True)
    for e, p in logs.items():
        h = pd.read_json(p, lines=True).drop_duplicates("epoch", keep="last")
        axes[0].plot(h["epoch"], h["train_loss"], color=color(e), lw=1.6, label=label(e))
        axes[1].plot(h["epoch"], h["val_rmse"], color=color(e), lw=1.6, label=label(e))
    axes[0].set_ylabel("Train Huber loss")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("Validation RMSE")
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[1].legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_rf_importance(cfg: dict, rf_exp: str, path: Path) -> bool:
    """Random-forest impurity importances from train_rf's summary.json."""
    p = Path(cfg["project"]["output_dir"]) / rf_exp / "summary.json"
    if not p.exists():
        return False
    imp = pd.Series(json.load(open(p))["feature_importances"]).sort_values()
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 0.22 * len(imp) + 0.8))
    ax.barh(np.arange(len(imp)), imp.values, color=color(rf_exp), height=0.65)
    ax.set_yticks(np.arange(len(imp)), imp.index)
    ax.set_xlabel("Impurity importance")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_example_maps(cfg: dict, df: pd.DataFrame, models: list[str], path: Path, n: int = 3) -> bool:
    """RGB, observed albedo, best model prediction and per-model errors for test chips across NDVI."""
    d = cfg["data"]
    manifest = pd.read_parquet(d["manifest_path"])
    chips_root = Path(d.get("chips_dir") or Path(d["manifest_path"]).parent)
    chips = df.drop_duplicates("chip_id").sort_values("ndvi_mean")
    if chips.empty:
        return False
    picks = chips.iloc[np.linspace(0, len(chips) - 1, n).round().astype(int)]["chip_id"].tolist()
    g = int(d["target_grid_px"])
    plt = _plt()
    show = [m for m in models if not m.startswith("ref_")]
    ncol = 3 + len(show)
    seq = plt.get_cmap("Blues_r").copy()
    seq.set_bad("#d9d9d9")  # cells without a good MODIS retrieval
    div = plt.get_cmap("RdBu_r").copy()
    div.set_bad("#d9d9d9")
    sub = df[df["chip_id"].isin(picks)]
    lim = max(0.005, float(np.nanquantile(np.abs(sub[show].to_numpy() - sub[["y"]].to_numpy()), 0.98)))
    fig, axes = plt.subplots(len(picks), ncol, figsize=(2.0 * ncol, 2.2 * len(picks)), squeeze=False, layout="constrained")
    full = {}
    out_root = Path(cfg["project"]["output_dir"])
    for m in show:
        p = pd.read_parquet(out_root / m / "predictions.parquet")
        full[m] = p[p["chip_id"].astype(str).isin(picks)]
    for r, cid in enumerate(picks):
        row = manifest[manifest["chip_id"].astype(str) == cid].iloc[0]
        cpath = Path(row["path"]) if Path(row["path"]).is_absolute() else chips_root / row["path"]
        if not cpath.exists():
            plt.close(fig)
            return False
        with np.load(cpath) as z:
            hls, alb, qa = z["hls"], z["albedo"], z["qa_mask"]
        rgb = np.clip(hls[[2, 1, 0]].mean(1).transpose(1, 2, 0) / 10000 / 0.35, 0, 1)
        obs = np.where(qa == 1, alb, np.nan)
        vmin, vmax = np.nanmin(obs), np.nanmax(obs)
        ax = axes[r]
        ax[0].imshow(rgb)
        ax[0].set_title(f"RGB, NDVI {row['ndvi_mean']:.2f}" if r == 0 else f"NDVI {row['ndvi_mean']:.2f}")
        im = ax[1].imshow(obs, cmap=seq, vmin=vmin, vmax=vmax)
        best = show[-1]
        pm = np.full((g, g), np.nan)
        sel = full[best][full[best]["chip_id"].astype(str) == cid]
        pm[sel["row"], sel["col"]] = sel["pred"]
        ax[2].imshow(np.where(qa == 1, pm, np.nan), cmap=seq, vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=list(ax[1:3]), shrink=0.85, label="albedo")
        for k, m in enumerate(show):
            em = np.full((g, g), np.nan)
            sel = full[m][full[m]["chip_id"].astype(str) == cid]
            em[sel["row"], sel["col"]] = sel["pred"] - sel["y"]
            imx = ax[3 + k].imshow(np.where(qa == 1, em, np.nan), cmap=div, vmin=-lim, vmax=lim)
            if r == 0:
                ax[3 + k].set_title(f"Error: {label(m)}", fontsize=8)
        if r == 0:
            ax[1].set_title("MODIS BSA (obs)")
            ax[2].set_title(f"Pred: {label(best)}", fontsize=8)
        fig.colorbar(imx, ax=list(ax[3:]), shrink=0.85, label="pred − obs")
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    fig.savefig(path)
    plt.close(fig)
    return True


# ============================================================================= report
def report(cfg: dict, args: argparse.Namespace) -> dict[str, Any]:
    """All tables, tests and figures."""
    ecfg = cfg.get("evaluation", {})
    level = float(ecfg.get("confidence_level", 0.95))
    n_boot = int(ecfg.get("bootstrap_iterations", 1000))
    target_pct = float(ecfg.get("target_rmse_improvement_pct", 10.0))
    seed = int(cfg["project"]["random_seed"])
    rf_exp = ecfg.get("rf_experiment", "b1_rf")
    seasonal_rf = ecfg.get("seasonal_rf_experiment", "b1_rf_seasonal")
    prithvi = list(ecfg.get("prithvi_experiments", PRIMARY[1:]))
    refs = list(ecfg.get("reference_experiments", ["ref_mean", "ref_linear", "ref_liang"]))
    out_dir = Path(cfg["project"]["output_dir"]) / ecfg.get("output_subdir", "evaluation")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    forests = [rf_exp]
    if seasonal_rf and seasonal_rf != rf_exp:
        path = Path(cfg["project"]["output_dir"]) / seasonal_rf / "predictions.parquet"
        if path.exists():
            forests.append(seasonal_rf)
    df, models = load_predictions(cfg, forests + prithvi + refs)
    main_models = [m for m in forests + prithvi if m in models]
    logger.info("test set: %d good cells, %d chips, %d spatial cells; models: %s",
                len(df), df["chip_id"].nunique(), df["cell"].nunique(), models)

    # 1. overall metrics + cluster bootstrap CIs
    boot = bootstrap(df, models, "cell", n_boot, seed)
    rows = []
    for m in models:
        r = {"model": m, "name": label(m), **pooled_metrics(df["y"].values, df[m].values)}
        for k in ("rmse", "mae", "mbe", "r2"):
            r[f"{k}_ci_low"], r[f"{k}_ci_high"] = ci(boot[m][k], level)
        rows.append(r)
    overall = pd.DataFrame(rows)
    overall.to_csv(out_dir / "metrics_overall.csv", index=False)

    # 2. NDVI quartiles (chip mean NDVI, quartile edges from the test chips)
    chip_ndvi = df.drop_duplicates("chip_id")[["chip_id", "ndvi_mean"]]
    qlab = [f"Q{i}" for i in range(1, 5)]
    chip_ndvi["quartile"], edges = pd.qcut(chip_ndvi["ndvi_mean"], 4, labels=qlab, retbins=True)
    df = df.merge(chip_ndvi[["chip_id", "quartile"]], on="chip_id", how="left")
    strat_rows = []
    for qi, q in enumerate(qlab):
        dq = df[df["quartile"] == q]
        bq = bootstrap(dq, models, "cell", n_boot, seed + qi + 1) if dq["cell"].nunique() > 1 else None
        for m in models:
            r = {"quartile": q, "ndvi_range": f"{edges[qi]:.3f}–{edges[qi + 1]:.3f}", "model": m, "name": label(m),
                 "n_chips": int(dq["chip_id"].nunique()), **pooled_metrics(dq["y"].values, dq[m].values)}
            r["rmse_ci_low"], r["rmse_ci_high"] = ci(bq[m]["rmse"], level) if bq else (np.nan, np.nan)
            strat_rows.append(r)
    strat = pd.DataFrame(strat_rows)
    strat.to_csv(out_dir / "metrics_by_ndvi_quartile.csv", index=False)

    # 3. pairwise tests
    chip = chip_mse(df, models)
    pairs = []
    lora = prithvi[-1] if prithvi else None
    frozen = prithvi[0] if len(prithvi) > 1 else None
    comparisons = [(lora, rf_exp), (lora, frozen), (frozen, rf_exp), (rf_exp, "ref_linear"), (lora, "ref_linear")]
    if seasonal_rf in forests[1:]:
        comparisons.extend([(seasonal_rf, rf_exp), (lora, seasonal_rf)])
    for a, b in comparisons:
        if a in models and b in models and a != b:
            pairs.append(compare(df, boot, a, b, level, chip))
    # per-quartile LoRA vs B1 (is any gain concentrated in greener chips?)
    quart_pairs = []
    if lora in models and rf_exp in models:
        for qi, q in enumerate(qlab):
            dq = df[df["quartile"] == q]
            bq = bootstrap(dq, [lora, rf_exp], "cell", n_boot, seed + 100 + qi)
            cq = chip[chip["chip_id"].isin(dq["chip_id"].unique())]
            quart_pairs.append({"quartile": q, **compare(dq, bq, lora, rf_exp, level, cq)})
    tests = pd.DataFrame(pairs)
    tests.to_csv(out_dir / "significance_tests.csv", index=False)
    pd.DataFrame(quart_pairs).to_csv(out_dir / "lora_vs_b1_by_ndvi_quartile.csv", index=False)
    chip.to_csv(out_dir / "per_chip_mse.csv", index=False)

    # 4. hypothesis
    verdict = None
    hp = next((p for p in pairs if p["model"] == lora and p["reference"] == rf_exp), None)
    if hp:
        verdict = {
            "criterion": f">= {target_pct:.0f}% RMSE reduction of {lora} over {rf_exp}",
            "rmse_reduction_pct": hp["rmse_reduction_pct"], "ci": [hp["ci_low"], hp["ci_high"]],
            "met_point_estimate": hp["rmse_reduction_pct"] >= target_pct,
            "met_ci_lower_bound": hp["ci_low"] >= target_pct,
        }

    # figures
    order = [m for m in forests + prithvi + refs if m in models]
    b1_rmse = overall.set_index("model")["rmse"].get(rf_exp)
    fig_rmse_bars(overall, b1_rmse * (1 - target_pct / 100) if b1_rmse else None, fig_dir / "rmse_by_model.png")
    fig_ndvi_quartiles(strat, [m for m in order if m in main_models + ["ref_linear"]], fig_dir / "rmse_by_ndvi_quartile.png")
    fig_scatter(df, main_models, fig_dir / "pred_vs_obs.png")
    fig_bias_by_albedo(df, [m for m in order if m in main_models + ["ref_linear"]], fig_dir / "bias_by_albedo.png")
    made = {"training_curves": fig_training_curves(cfg, prithvi, fig_dir / "training_curves.png"),
            "rf_importance": fig_rf_importance(cfg, rf_exp, fig_dir / "rf_feature_importance.png")}
    if not args.no_maps:
        try:
            made["example_maps"] = fig_example_maps(cfg, df, main_models, fig_dir / "example_maps.png")
        except Exception as e:  # the maps are optional; do not fail the report over them
            logger.warning("example maps skipped: %s", e)

    summary = {
        "test_cells": int(len(df)), "test_chips": int(df["chip_id"].nunique()), "spatial_cells": int(df["cell"].nunique()),
        "bootstrap_iterations": n_boot, "confidence_level": level, "models": models,
        "overall": overall.to_dict("records"), "comparisons": pairs, "lora_vs_b1_by_quartile": quart_pairs,
        "ndvi_quartile_edges": list(map(float, edges)), "hypothesis": verdict,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    write_markdown(summary, strat, out_dir / "summary.md", target_pct)
    logger.info("report -> %s", out_dir)
    return summary


def write_markdown(s: dict, strat: pd.DataFrame, path: Path, target_pct: float) -> None:
    """Paste-ready tables and the hypothesis verdict."""
    pct = int(round(100 * s["confidence_level"]))
    L = ["# Test-set results\n",
         f"{s['test_cells']:,} good-quality 500 m cells in {s['test_chips']} test chips across {s['spatial_cells']} "
         f"held-out 0.25° cells. Intervals are {pct}% cluster-bootstrap CIs ({s['bootstrap_iterations']} resamples of spatial cells).\n",
         "## Overall accuracy\n",
         "| Model | RMSE | MAE | Bias (pred−obs) | R² |", "|---|---|---|---|---|"]
    for r in s["overall"]:
        L.append(f"| {r['name']} | {r['rmse']:.4f} [{r['rmse_ci_low']:.4f}, {r['rmse_ci_high']:.4f}] | {r['mae']:.4f} | "
                 f"{r['mbe']:+.4f} | {r['r2']:.3f} [{r['r2_ci_low']:.3f}, {r['r2_ci_high']:.3f}] |")
    L += ["\n## Pairwise comparisons\n",
          "| Model vs reference | RMSE reduction | CI | Chips better | Wilcoxon p (per-chip MSE) |", "|---|---|---|---|---|"]
    for c in s["comparisons"]:
        L.append(f"| {label(c['model'])} vs {label(c['reference'])} | {c['rmse_reduction_pct']:+.1f}% | "
                 f"[{c['ci_low']:+.1f}%, {c['ci_high']:+.1f}%] | {c['chips_model_better']}/{c['n_chips']} | {c['wilcoxon_p']:.3g} |")
    L += ["\n## RMSE by NDVI quartile\n"]
    piv = strat.pivot_table(index=["quartile", "ndvi_range", "n_chips"], columns="name", values="rmse", sort=False)
    cols = list(piv.columns)
    L += ["| Quartile | NDVI | Chips | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for (q, rng, nc), r in piv.iterrows():
        L.append(f"| {q} | {rng} | {nc} | " + " | ".join(f"{r[c]:.4f}" for c in cols) + " |")
    if s["lora_vs_b1_by_quartile"]:
        L += ["\nLoRA vs B1 per quartile: " + "; ".join(
            f"{q['quartile']} {q['rmse_reduction_pct']:+.1f}% [{q['ci_low']:+.1f}, {q['ci_high']:+.1f}]" for q in s["lora_vs_b1_by_quartile"])]
    h = s.get("hypothesis")
    if h:
        met = "MET" if h["met_ci_lower_bound"] else ("met on the point estimate only" if h["met_point_estimate"] else "NOT met")
        L += ["\n## Hypothesis check\n",
              f"Criterion: {h['criterion']}. Observed reduction {h['rmse_reduction_pct']:+.1f}% "
              f"(CI {h['ci'][0]:+.1f}% to {h['ci'][1]:+.1f}%) → **{met}**."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ============================================================================= CLI
def parse_args(argv=None) -> argparse.Namespace:
    """Command-line flags."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["predict", "report", "all"])
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--splits", nargs="+", default=["test"], help="splits to predict (add val if wanted)")
    p.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--overwrite", action="store_true", help="redo predictions that already exist")
    p.add_argument("--no-maps", action="store_true", help="skip the example-map figure (needs the chip files)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.stage in ("predict", "all"):
        device = pick_device(args.device)
        for exp in cfg.get("evaluation", {}).get("prithvi_experiments", PRIMARY[1:]):
            predict_prithvi(cfg, exp, args.splits, device, args.batch_size, args.num_workers, args.overwrite)
    if args.stage in ("report", "all"):
        report(cfg, args)


if __name__ == "__main__":
    main()
