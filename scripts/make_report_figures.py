"""The report's three figures and two tables, written to figures/final/.

  fig1_method.png                    fine-tuning setup: frozen backbone, LoRA adapters, conv head
  table1_test_accuracy.{md,tex}      test RMSE, R2, bias and RMSE reduction vs B1 and B2 for every model
  table2_ndvi_quartiles.{md,tex}     test RMSE per chip-NDVI quartile for B1, B2 and the fine-tuned model
  fig2_gain_vs_patchiness.png        B2 vs B1: RMSE reduction against within-cell NDVI patchiness
  fig3_finetuned_vs_brightness.png   fine-tuned vs B2 by brightness, and RMSE by brightness per model

The fine-tuned model is the three-seed group in configs/experiments.yaml (ensemble.seed_group). Its squared
error is averaged over the seeds, so every number is for a typical single run, not for an ensemble.
Intervals are 95% cluster bootstraps over the 0.25 deg spatial cells.

Needs outputs/ensemble/<run>.npz for b2_frozen, prithvi_lora and the seed group (python -m src.ensemble
predict) and the random forest predictions (python -m src.train_rf, and --seasonal).

Usage (repo root):
    python scripts/make_report_figures.py
"""
import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from src.cell_features import GRID, binned_gain, chip_structure  # noqa: E402
from src.evaluate import _plt, color, load_config, spatial_cell  # noqa: E402

# model key -> (table name, colour); colours match src.evaluate where the model exists there
B1, B1S, B2, LORA, TUNED = "b1", "b1s", "b2", "lora", "tuned"
NAMES = {
    "mean": "Train-set mean", "linear": "Linear on 6 bands", B1: "B1 random forest",
    B1S: "Seasonal random forest", B2: "B2 frozen Prithvi", LORA: "Original LoRA", TUNED: "Fine-tuned (final)",
}
COLORS = {B1: color("b1_rf"), B2: color("b2_frozen"), TUNED: "#6c5ce7"}
# albedo thirds are ordered, so one hue from dark to light
THIRD_COLORS = {"dark": "#5c3a12", "mid": "#b9772c", "bright": "#e8c27a"}
INK, MUTED = "#222222", "#666666"


# ----------------------------------------------------------------------------- data
def load_cells(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """One row per good test cell: signed error of every model, 30 m structure, and the spatial cell."""
    out_root = Path(cfg["project"]["output_dir"])
    ens_dir = Path(cfg["ensemble"].get("output_dir", "outputs/ensemble"))
    seeds = list(cfg["ensemble"]["seed_group"])
    runs = {r: np.load(ens_dir / f"{r}.npz") for r in ["b2_frozen", "prithvi_lora"] + seeds}
    ref = runs["b2_frozen"]
    ids, y, good = ref["test_chip_id"], ref["test_y"], ref["test_mask"] == 1
    for name, r in runs.items():
        if not (r["test_chip_id"] == ids).all():
            raise RuntimeError(f"{name}: chip order differs from b2_frozen")

    err = {B2: ref["test_plain"] - y, LORA: runs["prithvi_lora"]["test_plain"] - y}
    seed_keys = [f"seed{i}" for i in range(len(seeds))]
    for k, s in zip(seed_keys, seeds):
        err[k] = runs[s]["test_plain"] - y

    def tabular(exp: str) -> np.ndarray:
        """Predictions saved by src.train_rf as (chips, 14, 14) grids in the same chip order."""
        p = pd.read_parquet(out_root / exp / "predictions.parquet")
        p = p[p["split"] == "test"].assign(chip_id=lambda d: d["chip_id"].astype(str))
        p = p.set_index(["chip_id", "row", "col"])["pred"]
        return np.stack([p.loc[c].sort_index().values.reshape(GRID, GRID) for c in ids])

    ecfg = cfg.get("evaluation", {})
    for key, exp in ((B1, ecfg.get("rf_experiment", "b1_rf")), (B1S, ecfg.get("seasonal_rf_experiment", "b1_rf_seasonal")),
                     ("mean", "ref_mean"), ("linear", "ref_linear")):
        err[key] = tabular(exp) - y

    d = cfg["data"]
    man = pd.read_parquet(d["manifest_path"]).set_index("chip_id")
    chips_root = Path(d.get("chips_dir") or Path(d["manifest_path"]).parent)
    feats = {k: np.zeros(y.shape) for k in ("ndvi_std", "bright")}
    for i, c in enumerate(ids):
        with np.load(chips_root / man.loc[c, "path"]) as z:
            st = chip_structure(z["hls"])
        for k in feats:
            feats[k][i] = st[k]

    chip_idx = np.broadcast_to(np.arange(len(ids))[:, None, None], y.shape)[good]
    scell = np.asarray(spatial_cell(man.loc[ids, "lat"].values, man.loc[ids, "lon"].values,
                                    float(cfg["splitting"]["cell_size_deg"])))
    df = pd.DataFrame({
        "chip_id": ids[chip_idx], "scell": scell[chip_idx], "albedo": y[good],
        "chip_ndvi": man.loc[ids, "ndvi_mean"].values[chip_idx],
        **{k: v[good] for k, v in feats.items()},
        **{f"e_{k}": v[good] for k, v in err.items()},
    })
    for k in err:
        df[f"se_{k}"] = df[f"e_{k}"] ** 2
    df[f"se_{TUNED}"] = df[[f"se_{k}" for k in seed_keys]].mean(axis=1)   # typical single run
    df[f"e_{TUNED}"] = df[[f"e_{k}" for k in seed_keys]].mean(axis=1)     # used for bias only
    return df, seed_keys


def boot_sums(df: pd.DataFrame, cols: list[str], n_boot: int, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Bootstrap draws of the column sums and of the cell count, resampling spatial cells."""
    codes, _ = pd.factorize(df["scell"])
    k = codes.max() + 1
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_boot)]).astype(float)
    sums = {c: w @ np.bincount(codes, weights=df[c].values, minlength=k) for c in cols}
    return sums, w @ np.bincount(codes, minlength=k)


def pct(a, b):
    """% reduction of a relative to b."""
    return 100 * (1 - a / b)


def interval(x: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval."""
    return tuple(np.nanpercentile(x, [100 * (1 - level) / 2, 100 * (1 + level) / 2]))


# ----------------------------------------------------------------------------- tables
def table_accuracy(df: pd.DataFrame, seed_keys: list[str], n_boot: int, level: float, seed: int) -> pd.DataFrame:
    """Test metrics per model, with RMSE reduction against B1 and B2."""
    models = ["mean", "linear", B1, B1S, B2, LORA, TUNED]
    sums, n = boot_sums(df, [f"se_{m}" for m in models], n_boot, seed)
    rmse_boot = {m: np.sqrt(sums[f"se_{m}"] / n) for m in models}
    rmse = {m: float(np.sqrt(df[f"se_{m}"].mean())) for m in models}
    sst = float(((df["albedo"] - df["albedo"].mean()) ** 2).sum())
    rows = []
    for m in models:
        lo, hi = interval(rmse_boot[m], level)
        r = {"model": NAMES[m], "rmse": rmse[m], "rmse_lo": lo, "rmse_hi": hi,
             "r2": 1 - df[f"se_{m}"].sum() / sst, "bias": float(df[f"e_{m}"].mean())}
        for ref in (B1, B2):
            if m in ("mean", "linear", ref) or (ref == B2 and m in (B1, B1S)):
                continue
            r[f"vs_{ref}"] = pct(rmse[m], rmse[ref])
            r[f"vs_{ref}_lo"], r[f"vs_{ref}_hi"] = interval(pct(rmse_boot[m], rmse_boot[ref]), level)
        if m == TUNED:
            per_seed = [float(np.sqrt(df[f"se_{k}"].mean())) for k in seed_keys]
            r["seed_sd"], r["seed_rmse"] = float(np.std(per_seed, ddof=1)), per_seed
        rows.append(r)
    return pd.DataFrame(rows)


def table_quartiles(df: pd.DataFrame) -> pd.DataFrame:
    """Test RMSE per quartile of chip mean NDVI (quartile edges from the test chips)."""
    chips = df.drop_duplicates("chip_id")[["chip_id", "chip_ndvi"]]
    labels = ["Q1", "Q2", "Q3", "Q4"]
    q, edges = pd.qcut(chips["chip_ndvi"], 4, labels=labels, retbins=True)
    quart = df["chip_id"].map(dict(zip(chips["chip_id"], q)))
    rows = []
    for i, lab in enumerate(labels):
        d = df[quart == lab]
        rows.append({"quartile": lab, "ndvi": f"{edges[i]:.3f}-{edges[i + 1]:.3f}", "chips": d["chip_id"].nunique(),
                     **{m: float(np.sqrt(d[f"se_{m}"].mean())) for m in (B1, B2, TUNED)}})
    return pd.DataFrame(rows)


def _ci(v, lo, hi, fmt):
    """'value [lo, hi]' or a dash when the comparison does not apply."""
    return "–" if pd.isna(v) else f"{v:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def write_tables(acc: pd.DataFrame, quart: pd.DataFrame, out: Path, level: float, n_cells: int, target: float) -> None:
    """Markdown and LaTeX versions of both tables."""
    pc = int(round(100 * level))
    head = ["Model", f"RMSE [{pc}% CI]", "R²", "Bias", "RMSE reduction vs B1 (%)", "RMSE reduction vs B2 (%)"]
    body = []
    for _, r in acc.iterrows():
        body.append([r["model"], _ci(r["rmse"], r["rmse_lo"], r["rmse_hi"], ".4f"), f"{r['r2']:.3f}", f"{r['bias']:+.4f}",
                     _ci(r.get("vs_b1"), r.get("vs_b1_lo"), r.get("vs_b1_hi"), "+.1f"),
                     _ci(r.get("vs_b2"), r.get("vs_b2_lo"), r.get("vs_b2_hi"), "+.1f")])
    t = acc.set_index("model").loc[NAMES[TUNED]]
    verdict = "met" if t["vs_b1_lo"] >= target else ("met on the point estimate only" if t["vs_b1"] >= target else "not met")
    cap1 = (f"Test accuracy on {n_cells:,} good-quality 500 m cells. Intervals are {pc}% cluster bootstraps over spatial "
            f"cells. The fine-tuned model is the mean over {len(t['seed_rmse'])} seeds (per-seed RMSE "
            f"{', '.join(f'{v:.5f}' for v in t['seed_rmse'])}; SD {t['seed_sd']:.5f}). "
            f"The {target:.0f}% RMSE reduction over B1 is {verdict}.")
    qhead = ["Quartile", "Chip NDVI", "Chips", NAMES[B1], NAMES[B2], NAMES[TUNED]]
    qbody = [[r["quartile"], r["ndvi"], str(r["chips"])] + [f"{r[m]:.4f}" for m in (B1, B2, TUNED)] for _, r in quart.iterrows()]
    cap2 = "Test RMSE by quartile of chip mean NDVI (Q1 is the sparsest vegetation)."

    def md(h, b, cap):
        return "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(r) + " |" for r in b] + ["", cap, ""])

    def tex(h, b, cap, label):
        def esc(s: str) -> str:
            """Escape for LaTeX and typeset signs and ranges."""
            s = s.replace("%", r"\%").replace("²", "$^2$").replace("–", "--").replace("+", "$+$")
            s = re.sub(r"(?<=\d)-(?=\d)", "--", s)          # ranges such as 0.040-0.094
            return re.sub(r"(?<![\w$-])-(?=\d)", "$-$", s)  # minus signs
        lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l" + "c" * (len(h) - 1) + "}", r"\hline",
                 " & ".join(esc(x) for x in h) + r" \\", r"\hline"]
        lines += [" & ".join(esc(x) for x in r) + r" \\" for r in b]
        lines += [r"\hline", r"\end{tabular}", rf"\caption{{{esc(cap)}}}", rf"\label{{{label}}}", r"\end{table}", ""]
        return "\n".join(lines)

    (out / "table1_test_accuracy.md").write_text(md(head, body, cap1), encoding="utf-8")
    (out / "table1_test_accuracy.tex").write_text(tex(head, body, cap1, "tab:accuracy"), encoding="utf-8")
    (out / "table2_ndvi_quartiles.md").write_text(md(qhead, qbody, cap2), encoding="utf-8")
    (out / "table2_ndvi_quartiles.tex").write_text(tex(qhead, qbody, cap2, "tab:ndvi"), encoding="utf-8")


# ----------------------------------------------------------------------------- figures
def fig_method(path: Path) -> None:
    """Box diagram of the Prithvi regressor: what is frozen, what LoRA adds, what the head does."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")
    frozen, trained, lora = "#e9e9e9", "#d7d2fa", COLORS[TUNED]

    def box(x, y, w, h, text, fc, fs=8, ink=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec="#555555", lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=ink)

    def arrow(x0, x1, y):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=11, lw=1, color="#555555"))

    y0, h = 21, 12
    mid = y0 + h / 2
    box(1, y0, 15, h, "HLS input\n6 bands × 4 seasons\n224 × 224 pixels", "#ffffff")
    arrow(17, 20, mid)
    box(20.5, y0, 17, h, "Prithvi blocks 1–20", frozen)
    box(39, y0, 22, h, "\nPrithvi blocks 21–24", frozen)
    box(41, y0 + h - 2.6, 18, 3.6, "+ LoRA adapters, rank 16", lora, fs=7.5, ink="#ffffff")
    arrow(62, 65.5, mid)
    box(66, y0, 19, h, "Conv head\n1×1 → 3×3 → 1×1\nsigmoid", trained)
    arrow(86, 88.5, mid)
    box(89, y0, 10, h, "Albedo\n14 × 14\ncells", "#ffffff")
    ax.plot([20.5, 61], [y0 + h + 3.2, y0 + h + 3.2], color="#999999", lw=0.8)
    ax.text(40.75, y0 + h + 4.6, "Prithvi-EO-2.0-300M-TL backbone (24 transformer blocks)", ha="center", fontsize=8.5, color=MUTED)
    ax.text(75.5, y0 - 2.4, "one 3×3 layer in B2,\nthree in the fine-tuned model", ha="center", va="top", fontsize=7.5, color=MUTED)

    # key: what trains in each model
    for i, (fc, text) in enumerate(((frozen, "pretrained weights, frozen in both models"),
                                    (lora, "trained in the fine-tuned model only; absent in B2 (frozen Prithvi)"),
                                    (trained, "trained from scratch in both models"))):
        y = 13.5 - 3.6 * i
        ax.add_patch(FancyBboxPatch((1.3, y - 1), 2.2, 2, boxstyle="round,pad=0.1", fc=fc, ec="#555555", lw=0.7))
        ax.text(5, y, text, va="center", fontsize=8, color=INK)
    ax.text(1, 1.2, "B1 baseline: a random forest on per-cell band means and standard deviations, NDVI, SAVI, EVI and "
            "chip coordinates.", fontsize=8, color=MUTED, va="center")
    fig.savefig(path)
    plt.close(fig)


def fig_patchiness(df: pd.DataFrame, path: Path, n_bins: int, n_boot: int) -> None:
    """B2 vs B1: RMSE reduction against NDVI patchiness, overall and within albedo thirds."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    g = binned_gain(df, "ndvi_std", B1, B2, n_bins, n_boot)
    ax.fill_between(g.x_median, g.ci_low, g.ci_high, color="#000000", alpha=0.10, lw=0)
    ax.plot(g.x_median, g.gain, color="#000000", marker="o", ms=4, lw=2, label="all cells (95% CI)")
    thirds = pd.qcut(df["albedo"], 3, labels=list(THIRD_COLORS))
    for name, col in THIRD_COLORS.items():
        gs = binned_gain(df[thirds == name], "ndvi_std", B1, B2, max(3, n_bins // 2), n_boot=200)
        ax.plot(gs.x_median, gs.gain, color=col, marker="o", ms=4, lw=1.6, label=f"{name} third of cells by albedo")
    ax.set_xscale("log")
    ticks = [0.003, 0.005, 0.01, 0.02, 0.04]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, None)
    ax.set_xlabel("NDVI patchiness (SD of 30 m NDVI within the 500 m cell)")
    ax.set_ylabel("RMSE reduction of B2 over B1 (%)")
    ax.set_title("Frozen Prithvi (B2) vs random forest (B1)")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_brightness(df: pd.DataFrame, path: Path, n_bins: int, n_boot: int) -> None:
    """(a) fine-tuned vs B2 gain by brightness; (b) RMSE by brightness for B1, B2 and the fine-tuned model."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    g = binned_gain(df, "bright", B2, TUNED, n_bins, n_boot)
    ax[0].fill_between(g.x_median, g.ci_low, g.ci_high, color=COLORS[TUNED], alpha=0.18, lw=0)
    ax[0].plot(g.x_median, g.gain, color=COLORS[TUNED], marker="o", ms=4, lw=2)
    ax[0].axhline(0, color="#888888", lw=0.8)
    ax[0].set_ylabel("RMSE reduction of fine-tuned over B2 (%)")
    ax[0].set_title("(a) Fine-tuned vs frozen Prithvi (95% CI)")

    bins = pd.qcut(df["bright"], n_bins, labels=False, duplicates="drop")
    x = df.groupby(bins)["bright"].median()
    for m in (B1, B2, TUNED):
        rmse = np.sqrt(df.groupby(bins)[f"se_{m}"].mean())
        ax[1].plot(x.values, rmse.values, color=COLORS[m], marker="o", ms=4, lw=2, label=NAMES[m])
    ax[1].set_ylim(0, None)
    ax[1].set_ylabel("Test RMSE")
    ax[1].set_title("(b) Error by brightness")
    ax[1].legend(fontsize=8, loc="lower right")
    for a in ax:
        a.set_xticks([0.15, 0.20, 0.25, 0.30, 0.35])
        a.set_xlabel("Brightness (mean 30 m reflectance over bands and seasons)")
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    """Build the cell table, then write the figures and tables."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs/experiments.yaml"))
    p.add_argument("--out", default=str(ROOT / "figures/final"))
    p.add_argument("--bins", type=int, default=8)
    a = p.parse_args(argv)

    os.chdir(ROOT)
    cfg = load_config(a.config)
    ecfg = cfg.get("evaluation", {})
    n_boot, level = int(ecfg.get("bootstrap_iterations", 1000)), float(ecfg.get("confidence_level", 0.95))
    target, seed = float(ecfg.get("target_rmse_improvement_pct", 10.0)), int(cfg["project"]["random_seed"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df, seed_keys = load_cells(cfg)
    acc = table_accuracy(df, seed_keys, n_boot, level, seed)
    quart = table_quartiles(df)
    write_tables(acc, quart, out, level, len(df), target)
    fig_method(out / "fig1_method.png")
    fig_patchiness(df, out / "fig2_gain_vs_patchiness.png", a.bins, n_boot)
    fig_brightness(df, out / "fig3_finetuned_vs_brightness.png", a.bins, n_boot)
    print(f"{len(df):,} test cells, {df['chip_id'].nunique()} chips, {df['scell'].nunique()} spatial cells -> {out}")


if __name__ == "__main__":
    main()
