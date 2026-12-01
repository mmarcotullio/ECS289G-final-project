"""Figure: where the tuned 3-layer head improves on frozen Prithvi (B2), by surface brightness.

Left:  % RMSE reduction of the tuned head over B2 in equal-count bins of brightness (mean 30 m HLS reflectance
       over bands and seasons), with a 95% cluster-bootstrap band. The gain is concentrated on dark surfaces.
Right: what changes: the error spread (standard deviation) drops on dark surfaces. Both models' biases stay
       small (|bias| < 0.0015 vs an error SD of ~0.006) and differ a little between bins, so the gain is not a
       bias correction.

Usage (repo root, after `python -m src.ensemble predict --config configs/experiments.yaml`):
    python scripts/fig_tuned_gain_vs_brightness.py   # -> outputs/evaluation/figures_extra/tuned_gain_vs_brightness.png
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.cell_features import binned_gain, load_test_cells  # noqa: E402
from src.evaluate import _plt, color, load_config  # noqa: E402

TUNED_COLOR = "#6c5ce7"


def error_stats(cells: pd.DataFrame, cfg: dict, var: str, n_bins: int) -> pd.DataFrame:
    """Per bin: bias and error SD of B2 and the tuned head (signed errors rebuilt from the saved predictions)."""
    ens_dir = Path(cfg["ensemble"].get("output_dir", "outputs/ensemble"))
    seeds = list(cfg["ensemble"]["seed_group"])
    frozen = list(cfg["ensemble"].get("frozen_group") or [cfg["ensemble"].get("frozen_run", "b2_frozen")])
    runs = {r: np.load(ens_dir / f"{r}.npz") for r in frozen + seeds}
    ids = runs[frozen[0]]["test_chip_id"]
    y = runs[frozen[0]]["test_y"]
    pos = {c: i for i, c in enumerate(ids)}
    i = cells["chip_id"].map(pos).values
    r, c = cells["row"].values, cells["col"].values
    err_b2 = np.mean([runs[s]["test_plain"][i, r, c] for s in frozen], axis=0) - y[i, r, c]
    err_tuned = np.mean([runs[s]["test_plain"][i, r, c] for s in seeds], axis=0) - y[i, r, c]
    bins = pd.qcut(cells[var], n_bins, labels=False, duplicates="drop")
    df = pd.DataFrame({"bin": bins, "x": cells[var], "e_b2": err_b2, "e_tuned": err_tuned})
    return df.groupby("bin").agg(x_median=("x", "median"), bias_b2=("e_b2", "mean"), bias_tuned=("e_tuned", "mean"),
                                 sd_b2=("e_b2", "std"), sd_tuned=("e_tuned", "std")).reset_index()


def main(argv=None):
    """Build the cell table and draw both panels."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs/experiments.yaml"))
    p.add_argument("--bins", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--rebuild", action="store_true", help="recompute the cached per-cell table")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    os.chdir(ROOT)
    cfg = load_config(a.config)
    cells = load_test_cells(cfg, rebuild=a.rebuild)
    out = Path(a.out) if a.out else ROOT / "outputs/evaluation/figures_extra/tuned_gain_vs_brightness.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    g = binned_gain(cells, "bright", "b2", "tuned", a.bins, a.n_boot)
    s = error_stats(cells, cfg, "bright", a.bins)

    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax[0].fill_between(g.x_median, g.ci_low, g.ci_high, color=TUNED_COLOR, alpha=0.18, lw=0)
    ax[0].plot(g.x_median, g.gain, color=TUNED_COLOR, marker="o", ms=3, lw=2)
    ax[0].axhline(0, color="#888888", lw=0.8)
    ax[0].set_xlabel("Brightness: mean 30 m reflectance (bands, seasons)")
    ax[0].set_ylabel("Test RMSE reduction vs B2 (%)")
    ax[0].set_title("Tuned 3-layer head vs frozen Prithvi (B2)")

    for key, col, name in (("b2", color("b2_frozen"), "B2 frozen"), ("tuned", TUNED_COLOR, "tuned head")):
        ax[1].plot(s.x_median, s[f"sd_{key}"], color=col, marker="o", ms=3, lw=2, label=f"{name}: error SD")
        ax[1].plot(s.x_median, s[f"bias_{key}"], color=col, marker="s", ms=3, lw=1.2, ls="--", label=f"{name}: bias")
    ax[1].axhline(0, color="#888888", lw=0.8)
    ax[1].set_xlabel("Brightness: mean 30 m reflectance (bands, seasons)")
    ax[1].set_ylabel("Albedo error (pred − obs)")
    ax[1].set_title("Gain comes from a smaller error spread; biases stay small")
    ax[1].legend(fontsize=7.5)
    fig.text(0.5, -0.02, f"{len(cells):,} good test cells in {cells.scell.nunique()} spatial cells; "
             "tuned head = 3 seeds, no TTA; equal-count bins; band = 95% cluster bootstrap", ha="center", fontsize=7.5)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
