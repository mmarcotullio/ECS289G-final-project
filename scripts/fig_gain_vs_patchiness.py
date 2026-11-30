"""Figure: accuracy gain against sub-cell NDVI patchiness (within-cell standard deviation of 30 m NDVI).

Left:  frozen Prithvi (B2) vs the random forest (B1): the gain grows with patchiness.
Right: tuned 3-layer head vs B2: no trend with patchiness.
Each panel shows all cells (black, with 95% cluster-bootstrap band) and the same curve within albedo thirds,
since NDVI patchiness is correlated with albedo (darker cells are patchier).

Usage (repo root, after `python -m src.ensemble predict --config configs/experiments.yaml`):
    python scripts/fig_gain_vs_patchiness.py   # -> outputs/evaluation/figures_extra/gain_vs_patchiness.png
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from src.cell_features import binned_gain, load_test_cells  # noqa: E402
from src.evaluate import _plt, load_config  # noqa: E402

ALBEDO_COLORS = {"dark": "#2d3436", "mid": "#e17055", "bright": "#fdcb6e"}


def panel(ax, cells, ref, model, title, n_bins, n_boot):
    """Overall curve with CI band, plus one curve per albedo third."""
    g = binned_gain(cells, "ndvi_std", ref, model, n_bins, n_boot)
    ax.fill_between(g.x_median, g.ci_low, g.ci_high, color="#000000", alpha=0.12, lw=0)
    ax.plot(g.x_median, g.gain, color="#000000", marker="o", ms=3, lw=2, label="all cells (95% CI)")
    thirds = pd.qcut(cells["albedo"], 3, labels=list(ALBEDO_COLORS))
    for name, col in ALBEDO_COLORS.items():
        sub = cells[thirds == name]
        gs = binned_gain(sub, "ndvi_std", ref, model, max(3, n_bins // 2), n_boot=200)
        ax.plot(gs.x_median, gs.gain, color=col, marker="o", ms=3, lw=1.3, label=f"{name} albedo third")
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_xscale("log")
    ticks = [0.003, 0.005, 0.01, 0.02, 0.04]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())  # no overlapping minor labels on the log axis
    ax.set_xlabel("NDVI patchiness: std of 30 m NDVI within the 500 m cell")
    ax.set_title(title)


def main(argv=None):
    """Build the cell table and draw both panels."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs/experiments.yaml"))
    p.add_argument("--bins", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--rebuild", action="store_true", help="recompute the cached per-cell table")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    import os
    os.chdir(ROOT)
    cfg = load_config(a.config)
    cells = load_test_cells(cfg, rebuild=a.rebuild)
    out = Path(a.out) if a.out else ROOT / "outputs/evaluation/figures_extra/gain_vs_patchiness.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    panel(ax[0], cells, "b1", "b2", "Frozen Prithvi (B2) vs random forest (B1)", a.bins, a.n_boot)
    panel(ax[1], cells, "b2", "tuned", "Tuned 3-layer head vs frozen Prithvi (B2)", a.bins, a.n_boot)
    ax[0].set_ylabel("Test RMSE reduction (%)")
    ax[1].legend(fontsize=7.5, loc="upper left")
    ax[1].text(0.98, 0.03, "rise in the black curve = albedo confound\n(patchy cells are darker); within each\n"
               "albedo third the gain is roughly flat", transform=ax[1].transAxes, ha="right", va="bottom",
               fontsize=7, color="#555555")
    fig.text(0.5, -0.02, f"{len(cells):,} good test cells in {cells.scell.nunique()} spatial cells; "
             "tuned head = mean squared error over 3 seeds, no TTA; equal-count bins", ha="center", fontsize=7.5)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
