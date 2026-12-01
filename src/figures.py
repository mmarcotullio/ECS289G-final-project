"""Extra report figures from existing predictions (no model runs).

src/evaluate.py already makes the headline figures (RMSE bars, NDVI quartiles, predicted vs observed,
example maps). This adds the ones it doesn't:

1. study_area.png         chip locations by split, and test chips coloured by the fine-tuned per-chip RMSE
2. chip_rmse_pairs.png    per-chip RMSE, fine-tuned vs B2 and B1 (points below the line = fine-tuned better)
3. error_vs_ndvi.png      per-chip RMSE against chip mean NDVI, with binned medians
4. error_breakdown.png    how much of each model's MSE is a single offset per chip, and edge vs interior RMSE

Needs outputs/<model>/predictions.parquet for B1, B2 and the fine-tuned run named in the config (src.train_rf and
src.evaluate predict) and the chip manifest.

Usage:
    python -m src.figures                       # -> outputs/evaluation/figures_extra/
    python -m src.figures --out some/other/dir
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import _plt, color, label, load_config, load_predictions, primary_models

logger = logging.getLogger("figures")

EDGE_ROWS = (0, 13)  # outermost ring of the 14x14 target grid


# ----------------------------------------------------------------------------- per-chip tables
def chip_table(wide: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """One row per test chip: lat, lon, ndvi_mean, cell, and RMSE per model over its good cells."""
    g = wide.groupby("chip_id")
    out = g[["lat", "lon", "ndvi_mean", "cell", "year"]].first()
    for m in models:
        out[m] = g.apply(lambda d, m=m: float(np.sqrt(((d[m] - d["y"]) ** 2).mean())), include_groups=False)
    return out.reset_index()


def error_breakdown(wide: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Per model: MSE split into a per-chip offset part and a within-chip part; edge vs interior RMSE."""
    edge = wide["row"].isin(EDGE_ROWS) | wide["col"].isin(EDGE_ROWS)
    rows = []
    for m in models:
        e = wide[m] - wide["y"]
        offset = e.groupby(wide["chip_id"]).transform("mean")
        rows.append({
            "model": m,
            "mse": float((e**2).mean()),
            "mse_chip_offset": float((offset**2).mean()),
            "mse_within_chip": float(((e - offset) ** 2).mean()),
            "rmse_edge": float(np.sqrt((e[edge] ** 2).mean())),
            "rmse_interior": float(np.sqrt((e[~edge] ** 2).mean())),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def fig_study_area(manifest: pd.DataFrame, chips: pd.DataFrame, bbox: list[float], tuned: str, path: Path) -> None:
    """Left: every chip by split. Right: test chips coloured by the fine-tuned model's per-chip RMSE."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    split_style = {"train": ("#c7c7c7", 8), "val": ("#f4a261", 10), "test": ("#264653", 12)}
    for split, (c, s) in split_style.items():
        d = manifest[manifest["split"] == split].drop_duplicates(["lat", "lon"])
        ax[0].scatter(d["lon"], d["lat"], s=s, c=c, label=f"{split} ({(manifest['split'] == split).sum()} chips)", lw=0)
    ax[0].legend(loc="lower left", fontsize=8, markerscale=1.5)
    ax[0].set_title("Chips by split (whole 0.25° cells held out)")

    ax[1].scatter(manifest["lon"], manifest["lat"], s=6, c="#ececec", lw=0)
    pts = chips.groupby(["lat", "lon"])[tuned].mean().reset_index()  # 2022 and 2023 share a location
    sc = ax[1].scatter(pts["lon"], pts["lat"], c=pts[tuned], s=22, cmap="magma_r", lw=0.3, edgecolor="#444444")
    fig.colorbar(sc, ax=ax[1], shrink=0.85, label="Fine-tuned per-chip RMSE")
    ax[1].set_title("Test chips: fine-tuned error")

    lon0, lat0, lon1, lat1 = bbox
    for a in ax:
        a.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], color="#888888", lw=0.8, ls="--")
        a.set_xlabel("Longitude")
        a.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)))
    ax[0].set_ylabel("Latitude")
    ax[1].tick_params(labelleft=True)
    fig.savefig(path)
    plt.close(fig)


def fig_chip_rmse_pairs(chips: pd.DataFrame, models: list[str], path: Path) -> None:
    """Per-chip RMSE of the fine-tuned model against B2 and B1; the 1:1 line splits wins from losses."""
    rf, frozen, tuned = models
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 4.2))
    for a, ref in zip(ax, (frozen, rf)):
        x, y = chips[ref], chips[tuned]
        hi = float(max(x.max(), y.max())) * 1.05
        a.plot([0, hi], [0, hi], ls="--", c="#444444", lw=0.8)
        a.scatter(x, y, s=12, c=color(ref), alpha=0.7, lw=0)
        wins = int((y < x).sum())
        a.text(0.04, 0.96, f"Fine-tuned better on {wins}/{len(chips)} chips", transform=a.transAxes, va="top", fontsize=8)
        a.set_xlim(0, hi)
        a.set_ylim(0, hi)
        a.set_aspect("equal")
        a.set_xlabel(f"{label(ref)}: per-chip RMSE")
        a.set_ylabel(f"{label(tuned)}: per-chip RMSE")
        a.set_title(f"Fine-tuned vs {label(ref)}")
    fig.savefig(path)
    plt.close(fig)


def fig_error_vs_ndvi(chips: pd.DataFrame, models: list[str], path: Path, n_bins: int = 8) -> None:
    """Per-chip RMSE against chip mean NDVI, with the median per equal-count NDVI bin."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.2, 4))
    bins = pd.qcut(chips["ndvi_mean"], n_bins, duplicates="drop")
    centers = chips.groupby(bins, observed=True)["ndvi_mean"].median()
    for m in models:
        ax.scatter(chips["ndvi_mean"], chips[m], s=8, c=color(m), alpha=0.35, lw=0)
        med = chips.groupby(bins, observed=True)[m].median()
        ax.plot(centers.values, med.values, c=color(m), lw=2, marker="o", ms=3, label=label(m))
    ax.set_xlabel("Chip mean NDVI")
    ax.set_ylabel("Per-chip RMSE")
    ax.set_title("Error against vegetation (lines = median per NDVI bin)")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_error_breakdown(br: pd.DataFrame, path: Path) -> None:
    """Left: MSE as chip-offset + within-chip parts. Right: RMSE on edge vs interior cells."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    x = np.arange(len(br))
    names = [label(m) for m in br["model"]]
    cols = [color(m) for m in br["model"]]
    ax[0].bar(x, br["mse_within_chip"] * 1e5, color=cols, alpha=0.45, label="within-chip")
    ax[0].bar(x, br["mse_chip_offset"] * 1e5, bottom=br["mse_within_chip"] * 1e5, color=cols, label="per-chip offset")
    for i, r in br.iterrows():
        ax[0].text(i, r["mse"] * 1e5, f"{r['mse_chip_offset'] / r['mse']:.0%}\noffset", ha="center", va="bottom", fontsize=7)
    ax[0].set_ylim(0, br["mse"].max() * 1e5 * 1.18)  # room for the % labels
    ax[0].set_xticks(x, names, rotation=15)
    ax[0].set_ylabel("MSE (×1e-5)")
    ax[0].set_title("Error shared by a whole chip (dark) vs cell-to-cell (light)")

    w = 0.38
    ax[1].bar(x - w / 2, br["rmse_interior"], w, color=cols, alpha=0.45, label="interior cells")
    ax[1].bar(x + w / 2, br["rmse_edge"], w, color=cols, label="edge cells (outer ring)")
    ax[1].set_xticks(x, names, rotation=15)
    ax[1].set_ylabel("RMSE")
    ax[1].set_title("Edge vs interior cells")
    ax[1].legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    """Build the extra figures and a CSV of the error breakdown."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--out", default=None, help="default: outputs/<evaluation.output_subdir>/figures_extra")
    args = p.parse_args(argv)
    cfg = load_config(args.config)

    out = Path(args.out) if args.out else (
        Path(cfg["project"]["output_dir"]) / cfg["evaluation"].get("output_subdir", "evaluation") / "figures_extra")
    out.mkdir(parents=True, exist_ok=True)

    models = primary_models(cfg)
    wide, found = load_predictions(cfg, models)
    missing = [m for m in models if m not in found]
    if missing:
        raise SystemExit(f"missing predictions for {missing}; run src.train_rf and src.evaluate predict first")
    manifest = pd.read_parquet(cfg["data"]["manifest_path"])
    chips = chip_table(wide, models)
    br = error_breakdown(wide, models)
    br.to_csv(out / "error_breakdown.csv", index=False)

    fig_study_area(manifest, chips, cfg["region_and_time"]["study_area_bbox"], models[2], out / "study_area.png")
    fig_chip_rmse_pairs(chips, models, out / "chip_rmse_pairs.png")
    fig_error_vs_ndvi(chips, models, out / "error_vs_ndvi.png")
    fig_error_breakdown(br, out / "error_breakdown.png")
    logger.info("wrote 4 figures and error_breakdown.csv -> %s", out)


if __name__ == "__main__":
    main()
