"""The report's figures and tables, written to figures/final/.

  table1_test_accuracy.{md,tex}      test RMSE, R2, bias and RMSE reduction vs B1 and B2 for every model
  table2_ndvi_quartiles.{md,tex}     test RMSE per chip-NDVI quartile for B1, B2 and the fine-tuned model
  fig2_gain_vs_patchiness.png        B2 vs B1: RMSE reduction against within-cell NDVI patchiness
  fig3_finetuned_vs_brightness.png   fine-tuned vs B2 by brightness, and RMSE by brightness per model
  fig4_example_chips.png             two typical test chips: imagery, patchiness, albedo and each model's error
  fig5_study_area.png                the study bounding box on a satellite image of the southwestern United States
  fig6_modis_grid_example.png        one chip: the 30 m HLS image with the 14 x 14 target grid, and its MODIS albedo

B2 and the fine-tuned model are seed groups in configs/experiments.yaml (ensemble.frozen_group and
ensemble.seed_group). Their squared error is averaged over the seeds, so every number is for a typical single run, not for an ensemble.
Intervals are 95% cluster bootstraps over the 0.25 deg spatial cells.

Needs outputs/ensemble/<run>.npz for the B2 runs (ensemble.frozen_group), prithvi_lora and the seed group (python -m src.ensemble
predict) and the random forest predictions (python -m src.train_rf, and --seasonal).

Usage (repo root):
    python scripts/make_report_figures.py
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from src.cell_features import GRID, binned_gain, chip_structure  # noqa: E402
from src.data_pipeline import WC_CLASSES  # noqa: E402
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


# ----------------------------------------------------------------------------- data
def frozen_runs(cfg: dict) -> list[str]:
    """The B2 seed runs (ensemble.frozen_group, or the single ensemble.frozen_run)."""
    return list(cfg["ensemble"].get("frozen_group") or [cfg["ensemble"].get("frozen_run", "b2_frozen")])


def load_cells(cfg: dict) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """One row per good test cell: signed error of every model, 30 m structure, and the spatial cell."""
    out_root = Path(cfg["project"]["output_dir"])
    ens_dir = Path(cfg["ensemble"].get("output_dir", "outputs/ensemble"))
    seeds = list(cfg["ensemble"]["seed_group"])
    frozen = frozen_runs(cfg)
    runs = {r: np.load(ens_dir / f"{r}.npz") for r in frozen + ["prithvi_lora"] + seeds}
    ref = runs[frozen[0]]
    ids, y, good = ref["test_chip_id"], ref["test_y"], ref["test_mask"] == 1
    for name, r in runs.items():
        if not (r["test_chip_id"] == ids).all():
            raise RuntimeError(f"{name}: chip order differs from {frozen[0]}")

    err = {LORA: runs["prithvi_lora"]["test_plain"] - y}
    groups = {B2: [f"{B2}_seed{i}" for i in range(len(frozen))], TUNED: [f"{TUNED}_seed{i}" for i in range(len(seeds))]}
    for keys, names in ((groups[B2], frozen), (groups[TUNED], seeds)):
        for k, name in zip(keys, names):
            err[k] = runs[name]["test_plain"] - y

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
    for m, keys in groups.items():
        df[f"se_{m}"] = df[[f"se_{k}" for k in keys]].mean(axis=1)   # typical single run
        df[f"e_{m}"] = df[[f"e_{k}" for k in keys]].mean(axis=1)     # used for bias only
    return df, groups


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
def table_accuracy(df: pd.DataFrame, groups: dict[str, list[str]], n_boot: int, level: float, seed: int) -> pd.DataFrame:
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
        if len(groups.get(m, [])) > 1:
            per_seed = [float(np.sqrt(df[f"se_{k}"].mean())) for k in groups[m]]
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
            f"cells. " + "".join(
                f"{r['model']} is the mean over {len(r['seed_rmse'])} seeds (per-seed RMSE "
                f"{', '.join(f'{v:.5f}' for v in r['seed_rmse'])}; SD {r['seed_sd']:.5f}). "
                for _, r in acc.iterrows() if isinstance(r.get("seed_rmse"), list)) +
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


def pick_example_chips(cfg: dict, df: pd.DataFrame) -> list[tuple[str, str]]:
    """One typical chip per group: uniform and bright, patchy and dark.

    Groups are the bottom/top thirds of chip mean patchiness and albedo. Within a group the chip whose B2-over-B1
    RMSE reduction is closest to the group median is taken, so neither example is a best case. Chips with mapped
    water or with more than 5% masked cells are left out.
    """
    d = cfg["data"]
    man = pd.read_parquet(d["manifest_path"]).set_index("chip_id")
    chips_root = Path(d.get("chips_dir") or Path(d["manifest_path"]).parent)
    g = df.groupby("chip_id")
    chips = pd.DataFrame({"patch": g["ndvi_std"].mean(), "albedo": g["albedo"].mean(), "n": g.size(),
                          "gain": pct(np.sqrt(g[f"se_{B2}"].mean()), np.sqrt(g[f"se_{B1}"].mean()))})
    water = WC_CLASSES.index(80)
    keep = [c for c in chips.index if chips.loc[c, "n"] >= 0.95 * GRID * GRID
            and float(np.load(chips_root / man.loc[c, "path"])["wc_fractions"][water]) == 0]
    pt = pd.qcut(chips["patch"], 3, labels=["low", "mid", "high"])
    at = pd.qcut(chips["albedo"], 3, labels=["low", "mid", "high"])
    picks = []
    for label, sel in (("Uniform, bright", (pt == "low") & (at == "high")), ("Patchy, dark", (pt == "high") & (at == "low"))):
        grp = chips[sel]
        ok = grp.loc[grp.index.intersection(keep)]
        picks.append((label, (ok["gain"] - grp["gain"].median()).abs().idxmin()))
    return picks


def fig_examples(cfg: dict, df: pd.DataFrame, path: Path) -> None:
    """Two test chips: true colour, per-cell patchiness, observed albedo, and |error| of B1, B2 and the fine-tuned model."""
    d = cfg["data"]
    out_root = Path(cfg["project"]["output_dir"])
    ens_dir = Path(cfg["ensemble"].get("output_dir", "outputs/ensemble"))
    man = pd.read_parquet(d["manifest_path"]).set_index("chip_id")
    chips_root = Path(d.get("chips_dir") or Path(d["manifest_path"]).parent)

    def best_on_val(names: list[str]):
        """A map needs one real run, so take the seed with the lowest validation RMSE (not the seed mean)."""
        runs = {s: np.load(ens_dir / f"{s}.npz") for s in names}
        val = {s: float(np.sqrt(((r["val_plain"] - r["val_y"]) ** 2)[r["val_mask"] == 1].mean())) for s, r in runs.items()}
        return runs[min(val, key=val.get)]

    b2, tuned = best_on_val(frozen_runs(cfg)), best_on_val(list(cfg["ensemble"]["seed_group"]))
    rf = pd.read_parquet(out_root / cfg.get("evaluation", {}).get("rf_experiment", "b1_rf") / "predictions.parquet")
    rf = rf[rf["split"] == "test"].assign(chip_id=lambda t: t["chip_id"].astype(str)).set_index(["chip_id", "row", "col"])["pred"]
    pos = {c: i for i, c in enumerate(b2["test_chip_id"])}

    rows = []
    for label, cid in pick_example_chips(cfg, df):
        with np.load(chips_root / man.loc[cid, "path"]) as z:
            hls, alb, good = z["hls"], z["albedo"], z["qa_mask"] == 1
        i = pos[cid]
        refl = hls.astype(np.float32).mean(1) / 10000.0
        preds = {B1: rf.loc[cid].sort_index().values.reshape(GRID, GRID), B2: b2["test_plain"][i], TUNED: tuned["test_plain"][i]}
        rows.append({
            "label": label, "good": good,
            "rgb": np.clip(refl[[2, 1, 0]].transpose(1, 2, 0) / 0.45, 0, 1) ** 0.8,   # same stretch for every chip
            "patch": chip_structure(hls)["ndvi_std"], "albedo": np.where(good, alb, np.nan),
            "err": {m: np.where(good, np.abs(v - alb), np.nan) for m, v in preds.items()},
        })

    plt = _plt()
    # image rows plus one thin row of colour bars, so every column lines up
    fig = plt.figure(figsize=(12.5, 2.2 * len(rows) + 0.9), layout="constrained")
    gs = fig.add_gridspec(len(rows) + 1, 6, height_ratios=[1] * len(rows) + [0.05])
    axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(6)] for i in range(len(rows))])
    alb_lim = (min(np.nanmin(r["albedo"]) for r in rows), max(np.nanmax(r["albedo"]) for r in rows))
    patch_max = float(np.quantile(np.concatenate([r["patch"].ravel() for r in rows]), 0.98))
    err_max = float(np.nanquantile(np.concatenate([e.ravel() for r in rows for e in r["err"].values()]), 0.98))
    titles = ["HLS true colour", "Patchiness (SD of 30 m NDVI)", "MODIS albedo (observed)",
              f"|error|, {NAMES[B1]}", f"|error|, {NAMES[B2]}", "|error|, fine-tuned"]
    for r, ax in zip(rows, axes):
        ax[0].imshow(r["rgb"])
        ax[0].set_ylabel(f"{r['label']}\nalbedo {np.nanmean(r['albedo']):.2f}", fontsize=9)
        im_p = ax[1].imshow(r["patch"], cmap="Greens", vmin=0, vmax=patch_max, interpolation="nearest")
        im_a = ax[2].imshow(r["albedo"], cmap="gray", vmin=alb_lim[0], vmax=alb_lim[1], interpolation="nearest")
        for a, m in zip(ax[3:], (B1, B2, TUNED)):
            im_e = a.imshow(r["err"][m], cmap="Reds", vmin=0, vmax=err_max, interpolation="nearest")
            a.set_xlabel(f"RMSE {np.sqrt(np.nanmean(r['err'][m] ** 2)):.4f}", fontsize=8.5)
        for a in ax[2:]:   # cells without a good MODIS retrieval
            for rr, cc in zip(*np.nonzero(~r["good"])):
                a.add_patch(Rectangle((cc - 0.5, rr - 0.5), 1, 1, fc="#e3e3e3", ec="#8a8a8a", hatch="////", lw=0))
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    for a, t in zip(axes[0], titles):
        a.set_title(t, fontsize=9)
    km2 = 2000 / 30   # 2 km in 30 m pixels
    axes[-1, 0].plot([12, 12 + km2], [212, 212], color="white", lw=2.5, solid_capstyle="butt")
    axes[-1, 0].text(12 + km2 / 2, 205, "2 km", color="white", ha="center", va="bottom", fontsize=8)
    masked = any((~r["good"]).any() for r in rows)
    bars = ((im_p, gs[-1, 1], "max", "SD of NDVI within the cell"), (im_a, gs[-1, 2], "neither", "black-sky albedo"),
            (im_e, gs[-1, 3:], "max", "absolute albedo error" + (" (hatched = no good MODIS retrieval)" if masked else "")))
    for im, spec, extend, text in bars:
        cb = fig.colorbar(im, cax=fig.add_subplot(spec), orientation="horizontal", extend=extend)
        cb.set_label(text, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_grid_example(cfg: dict, df: pd.DataFrame, path: Path) -> None:
    """One test chip: HLS true colour with the 14 x 14 target grid drawn on it, and the MODIS albedo for each cell."""
    d = cfg["data"]
    man = pd.read_parquet(d["manifest_path"]).set_index("chip_id")
    chips_root = Path(d.get("chips_dir") or Path(d["manifest_path"]).parent)
    cid = pick_example_chips(cfg, df)[-1][1]   # the patchy chip also used in fig4
    with np.load(chips_root / man.loc[cid, "path"]) as z:
        hls, alb, good = z["hls"], z["albedo"], z["qa_mask"] == 1
    refl = hls.astype(np.float32).mean(1) / 10000.0
    rgb = np.clip(refl[[2, 1, 0]].transpose(1, 2, 0) / 0.45, 0, 1) ** 0.8
    px = hls.shape[-1]
    cell = px // GRID

    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.6), layout="constrained")
    ax[0].imshow(rgb, extent=(0, px, px, 0))
    for k in range(GRID + 1):
        ax[0].axhline(k * cell, color="#ffffff", lw=0.6, alpha=0.75)
        ax[0].axvline(k * cell, color="#ffffff", lw=0.6, alpha=0.75)
    ax[0].set_title(f"HLS input: {px} × {px} pixels at 30 m (four-season mean)")
    im = ax[1].imshow(np.where(good, alb, np.nan), cmap="gray", extent=(0, px, px, 0), interpolation="nearest")
    for rr, cc in zip(*np.nonzero(~good)):   # cells without a good MODIS retrieval
        ax[1].add_patch(Rectangle((cc * cell, rr * cell), cell, cell, fc="#e3e3e3", ec="#8a8a8a", hatch="////", lw=0))
    ax[1].set_title(f"MODIS target: {GRID} × {GRID} cells at ~500 m")
    fig.colorbar(im, ax=ax[1], shrink=0.85, label="black-sky albedo")
    for a in ax:   # mark one cell in both panels: 16 x 16 input pixels -> one target value
        a.add_patch(Rectangle((3 * cell, 9 * cell), cell, cell, fc="none", ec="#ffd21f", lw=2))
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    ax[0].set_xlabel(f"each grid cell = {cell} × {cell} pixels = one albedo value (yellow: the same cell in both panels)", fontsize=8.5, loc="left")
    fig.savefig(path)
    plt.close(fig)


MAP_EXTENT = (-124.8, -111.2, 32.0, 39.6)   # lon/lat window of scripts/data/southwest_bluemarble.jpg


def fig_study_area(cfg: dict, path: Path) -> None:
    """The study bounding box on a satellite image of the southwestern United States.

    Background: NASA Blue Marble (shaded relief and bathymetry) from NASA GIBS, saved for MAP_EXTENT in plain
    lon/lat. State and country outlines: Natural Earth (scripts/data/southwest_states.json).
    """
    from matplotlib import patheffects

    lon0, lat0, lon1, lat1 = cfg["region_and_time"]["study_area_bbox"]
    outlines = json.loads((ROOT / "scripts/data/southwest_states.json").read_text())
    plt = _plt()
    halo = [patheffects.withStroke(linewidth=2.2, foreground="#000000", alpha=0.75)]   # keeps labels readable on imagery
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.imshow(plt.imread(ROOT / "scripts/data/southwest_bluemarble.jpg"), extent=MAP_EXTENT, origin="upper", interpolation="bilinear")
    for rings in {**outlines["neighbours"], **outlines["states"]}.values():
        for ring in rings:
            xs, ys = zip(*ring)
            ax.plot(xs, ys, color="#ffffff", lw=0.7, alpha=0.8)
    ax.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, fc="none", ec="#ffd21f", lw=2.2))
    ax.text((lon0 + lon1) / 2, lat1 + 0.12, "Study area", ha="center", va="bottom", fontsize=9.5, color="#ffd21f",
            weight="bold", path_effects=halo)
    for name, lon, lat in (("California", -120.3, 36.6), ("Nevada", -116.9, 38.9), ("Arizona", -112.7, 34.3),
                           ("Utah", -112.6, 38.6), ("Mexico", -115.6, 32.25)):
        ax.text(lon, lat, name, ha="center", fontsize=9, color="#ffffff", style="italic", path_effects=halo)
    for name, lon, lat, dx in (("Los Angeles", -118.24, 34.05, -0.15), ("Las Vegas", -115.14, 36.17, 0.15), ("Barstow", -117.02, 34.90, 0.15)):
        ax.plot(lon, lat, "o", ms=4, color="#ffffff", mec="#000000", mew=0.6)
        ax.text(lon + dx, lat + (0.22 if dx < 0 else 0), name, ha="right" if dx < 0 else "left", va="center", fontsize=8,
                color="#ffffff", path_effects=halo)
    ax.set_xlim(*MAP_EXTENT[:2])
    ax.set_ylim(*MAP_EXTENT[2:])
    ax.set_aspect(1 / np.cos(np.radians(35.5)))   # equal distances at the map's mid-latitude
    km100 = 100 / (111.32 * np.cos(np.radians(32.6)))   # 100 km in degrees of longitude at the bar's latitude
    ax.plot([-124.3, -124.3 + km100], [32.45, 32.45], color="#ffffff", lw=2.5, solid_capstyle="butt")
    ax.text(-124.3 + km100 / 2, 32.57, "100 km", ha="center", va="bottom", fontsize=8, color="#ffffff", path_effects=halo)
    ax.set_xticks(range(-124, -111, 2), [f"{-v}°W" for v in range(-124, -111, 2)])
    ax.set_yticks(range(33, 40, 2), [f"{v}°N" for v in range(33, 40, 2)])
    ax.grid(False)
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

    df, groups = load_cells(cfg)
    acc = table_accuracy(df, groups, n_boot, level, seed)
    quart = table_quartiles(df)
    write_tables(acc, quart, out, level, len(df), target)
    fig_patchiness(df, out / "fig2_gain_vs_patchiness.png", a.bins, n_boot)
    fig_brightness(df, out / "fig3_finetuned_vs_brightness.png", a.bins, n_boot)
    fig_examples(cfg, df, out / "fig4_example_chips.png")
    fig_study_area(cfg, out / "fig5_study_area.png")
    fig_grid_example(cfg, df, out / "fig6_modis_grid_example.png")
    print(f"{len(df):,} test cells, {df['chip_id'].nunique()} chips, {df['scell'].nunique()} spatial cells -> {out}")


if __name__ == "__main__":
    main()
