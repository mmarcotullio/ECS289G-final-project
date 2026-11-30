"""Exploratory spatial attribution: patch occlusion for the frozen (B2) and LoRA Prithvi models.

For a few test chips spread across the NDVI range, each square patch of the 224x224 input is
replaced (all bands, all four seasons) by the chip's own band/season mean, and we record how much
the predicted 14x14 albedo grid changes:

  local sensitivity   mean |change| of the target cells under the occluded patch
  global sensitivity  mean |change| over the whole 14x14 grid
  locality            local share of the total change (high = the model reads albedo from the
                      pixels directly underneath, as a weighted-sum-of-reflectances model would)

The sensitivity maps are compared (Spearman rho, per chip) with the 30m NDVI and with the mean
visible/NIR/SWIR brightness of the same patches. Supporting figures only; the hypothesis test is
in src/evaluate.py.

Outputs (outputs/interpret/): occlusion_maps.png, sensitivity_vs_ndvi.png, occlusion_stats.csv,
occlusion_maps.npz, summary.md.

Usage:
    python -m src.interpret                         # 1 chip per NDVI quartile, 32 px patches
    python -m src.interpret --per-quartile 2 --patch-px 16 --device mps
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.dataset import normalize_hls

logger = logging.getLogger("interpret")


def select_chips(manifest: pd.DataFrame, split: str, per_quartile: int) -> pd.DataFrame:
    """Chips nearest the NDVI quartile midpoints of the chosen split."""
    m = manifest[manifest["split"] == split].copy()
    m["quartile"] = pd.qcut(m["ndvi_mean"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    picks = []
    for q, g in m.groupby("quartile", observed=True):
        target = g["ndvi_mean"].median()
        picks.append(g.iloc[(g["ndvi_mean"] - target).abs().argsort()[:per_quartile]])
    return pd.concat(picks).reset_index(drop=True)


def occlusion_batch(x: np.ndarray, patch: int, fill: str) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """All single-patch occlusions of one normalized chip x (6, T, H, W)."""
    _, _, H, W = x.shape
    if fill == "mean":
        val = x.mean(axis=(2, 3), keepdims=True)  # per band and season: keeps the chip's overall brightness
    else:
        val = np.zeros((x.shape[0], x.shape[1], 1, 1), np.float32)  # Prithvi pretraining mean
    coords, outs = [], []
    for i in range(0, H, patch):
        for j in range(0, W, patch):
            xo = x.copy()
            xo[:, :, i:i + patch, j:j + patch] = val
            outs.append(xo)
            coords.append((i, j))
    return np.stack(outs), coords


def run_model_on_chip(model, x: np.ndarray, tc: np.ndarray, lc: np.ndarray, patch: int, fill: str,
                      device, batch_size: int, use_coords: bool) -> dict[str, np.ndarray]:
    """Baseline prediction and per-patch sensitivity maps for one chip."""
    import torch

    def fwd(arr: np.ndarray) -> np.ndarray:
        """Model predictions for a stack of chips, in batches."""
        preds = []
        for k in range(0, len(arr), batch_size):
            xb = torch.from_numpy(arr[k:k + batch_size]).to(device)
            n = xb.shape[0]
            t = torch.from_numpy(np.repeat(tc[None], n, 0)).to(device) if use_coords else None
            loc = torch.from_numpy(np.repeat(lc[None], n, 0)).to(device) if use_coords else None
            with torch.no_grad():
                preds.append(model(xb, t, loc).float().cpu().numpy())
        return np.concatenate(preds)

    base = fwd(x[None])[0]  # (14, 14)
    occ, coords = occlusion_batch(x, patch, fill)
    pred = fwd(occ)  # (P, 14, 14)
    H = x.shape[-1]
    g = base.shape[0]
    cell = H // g
    npatch = H // patch
    local = np.zeros((npatch, npatch))
    glob = np.zeros((npatch, npatch))
    signed = np.zeros((npatch, npatch))
    for p, (i, j) in enumerate(coords):
        d = pred[p] - base
        r0, c0 = i // cell, j // cell
        r1, c1 = max(r0 + 1, (i + patch) // cell), max(c0 + 1, (j + patch) // cell)
        local[i // patch, j // patch] = np.abs(d[r0:r1, c0:c1]).mean()
        glob[i // patch, j // patch] = np.abs(d).mean()
        signed[i // patch, j // patch] = d.mean()
    n_local = ((patch / cell) ** 2) / (g * g)  # share of the grid a patch covers
    locality = (local * n_local) / np.maximum(glob, 1e-12)
    return {"base": base, "local": local, "global": glob, "signed": signed, "locality": locality}


def patch_stats(hls: np.ndarray, patch: int) -> dict[str, np.ndarray]:
    """30m NDVI and mean reflectance aggregated to the occlusion patch grid."""
    r = hls.astype(np.float32).mean(1) / 10000.0  # (6, H, W) four-season mean
    ndvi = (r[3] - r[2]) / (r[3] + r[2] + 1e-6)
    H = ndvi.shape[0]
    n = H // patch

    def agg(a, f=np.mean):
        """Reduce a 30 m map to the patch grid."""
        return f(a[: n * patch, : n * patch].reshape(n, patch, n, patch), axis=(1, 3))

    return {"ndvi": agg(ndvi), "ndvi_std": agg(ndvi, np.std), "brightness": agg(r.mean(0)), "ndvi_30m": ndvi,
            "rgb": np.clip(r[[2, 1, 0]].transpose(1, 2, 0) / 0.35, 0, 1)}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho of two maps."""
    from scipy.stats import spearmanr

    a, b = np.ravel(a), np.ravel(b)
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def _plt():
    """Matplotlib with the figure style used here (headless backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 8, "axes.titlesize": 9,
                         "savefig.bbox": "tight", "legend.frameon": False})
    return plt


def fig_maps(records: list[dict], models: list[str], names: dict, path: Path) -> None:
    """Per chip: RGB, 30m NDVI, local sensitivity per model, and the LoRA minus frozen difference."""
    plt = _plt()
    ncol = 2 + len(models) + (1 if len(models) == 2 else 0)
    fig, axes = plt.subplots(len(records), ncol, figsize=(2.0 * ncol, 2.0 * len(records) + 0.8), squeeze=False, layout="constrained")
    short = {m: names[m].replace("Frozen Prithvi", "frozen").replace("Prithvi + ", "") for m in models}
    vmax = max(np.nanmax(r["maps"][m]["local"]) for r in records for m in models)
    for i, r in enumerate(records):
        ax = axes[i]
        ax[0].imshow(r["stats"]["rgb"])
        ax[0].set_ylabel(f"{r['quartile']} · NDVI {r['ndvi_mean']:.2f}")
        ax[1].imshow(r["stats"]["ndvi_30m"], cmap="Greens", vmin=0, vmax=max(0.3, float(np.nanquantile(r["stats"]["ndvi_30m"], 0.99))))
        for k, m in enumerate(models):
            im = ax[2 + k].imshow(r["maps"][m]["local"], cmap="Purples", vmin=0, vmax=vmax, interpolation="nearest")
        if len(models) == 2:
            dif = r["maps"][models[1]]["local"] - r["maps"][models[0]]["local"]
            lim = max(np.abs(dif).max(), 1e-9)
            imd = ax[-1].imshow(dif, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        if i == 0:
            ax[0].set_title("RGB (4-season mean)")
            ax[1].set_title("30 m NDVI")
            for k, m in enumerate(models):
                ax[2 + k].set_title(f"Occlusion: {short[m]}")
            if len(models) == 2:
                ax[-1].set_title(f"{short[models[1]]} − {short[models[0]]}")
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
    fig.colorbar(im, ax=axes[-1, 2:2 + len(models)].tolist(), location="bottom", shrink=0.9, label="mean |Δ albedo| under patch")
    if len(models) == 2:
        fig.colorbar(imd, ax=[axes[-1, -1]], location="bottom", shrink=0.9, label="Δ sensitivity")
    fig.savefig(path)
    plt.close(fig)


def fig_scatter(records: list[dict], models: list[str], names: dict, colors: dict, path: Path) -> None:
    """Patch sensitivity against patch NDVI and brightness, pooled over the chips."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
    for m in models:
        s = np.concatenate([r["maps"][m]["local"].ravel() for r in records])
        nd = np.concatenate([r["stats"]["ndvi"].ravel() for r in records])
        br = np.concatenate([r["stats"]["brightness"].ravel() for r in records])
        axes[0].scatter(nd, s, s=10, alpha=0.6, color=colors[m], label=names[m], edgecolors="none")
        axes[1].scatter(br, s, s=10, alpha=0.6, color=colors[m], label=names[m], edgecolors="none")
    axes[0].set_xlabel("Patch mean NDVI")
    axes[1].set_xlabel("Patch mean reflectance (6 bands)")
    axes[0].set_ylabel("Occlusion sensitivity")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color="#e6e6e6", lw=0.6)
    axes[0].legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--split", default="test")
    p.add_argument("--per-quartile", type=int, default=1, help="chips per NDVI quartile")
    p.add_argument("--patch-px", type=int, default=32, help="occlusion patch size in 30m pixels (16 = one 480m cell)")
    p.add_argument("--fill", choices=["mean", "zero"], default="mean", help="chip band/season mean, or the Prithvi mean")
    p.add_argument("--device")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)

    from src.evaluate import MODEL_STYLE, load_prithvi, pick_device

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    if 224 % args.patch_px:
        raise SystemExit("--patch-px must divide 224")
    out_dir = Path(args.out_dir or Path(cfg["project"]["output_dir"]) / "interpret")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    exps = list(cfg.get("evaluation", {}).get("prithvi_experiments", ["b2_frozen", "prithvi_lora"]))
    ckdir = Path(cfg["project"].get("checkpoint_dir", "checkpoints"))
    exps = [e for e in exps if (ckdir / e / "best.pt").exists()]
    if not exps:
        raise SystemExit("no checkpoints found")
    names = {e: MODEL_STYLE.get(e, (e, None))[0] for e in exps}
    colors = {e: MODEL_STYLE.get(e, (None, "#444444"))[1] for e in exps}

    manifest = pd.read_parquet(d["manifest_path"])
    chips_root = Path(d.get("chips_dir") or Path(d["manifest_path"]).parent)
    picks = select_chips(manifest, args.split, args.per_quartile)
    logger.info("chips: %s", picks[["chip_id", "ndvi_mean", "quartile"]].to_dict("records"))

    records = []
    for _, row in picks.iterrows():
        path = Path(row["path"]) if Path(row["path"]).is_absolute() else chips_root / row["path"]
        with np.load(path) as z:
            hls, tc, lc, qa = z["hls"], z["temporal_coords"].astype(np.float32), z["location_coords"].astype(np.float32), z["qa_mask"]
        records.append({"chip_id": str(row["chip_id"]), "ndvi_mean": float(row["ndvi_mean"]), "quartile": str(row["quartile"]),
                        "x": normalize_hls(hls), "tc": tc, "lc": lc, "qa": qa, "stats": patch_stats(hls, args.patch_px), "maps": {}})

    for e in exps:  # one model in memory at a time
        model, mcfg, _ = load_prithvi(ckdir / e / "best.pt", device)
        use_coords = bool(mcfg["model"].get("use_temporal_location_metadata", True))
        for r in records:
            t0 = time.time()
            r["maps"][e] = run_model_on_chip(model, r["x"], r["tc"], r["lc"], args.patch_px, args.fill, device, args.batch_size, use_coords)
            logger.info("%s %s: %d occlusions in %.0fs", e, r["chip_id"], (224 // args.patch_px) ** 2, time.time() - t0)
        del model

    rows = []
    for r in records:
        for e in exps:
            mp = r["maps"][e]
            rows.append({
                "chip_id": r["chip_id"], "quartile": r["quartile"], "ndvi_mean": r["ndvi_mean"], "model": e,
                "mean_local_sensitivity": float(mp["local"].mean()), "mean_global_sensitivity": float(mp["global"].mean()),
                "mean_locality": float(np.nanmean(mp["locality"])),
                "rho_local_vs_ndvi": spearman(mp["local"], r["stats"]["ndvi"]),
                "rho_local_vs_ndvi_std": spearman(mp["local"], r["stats"]["ndvi_std"]),
                "rho_local_vs_brightness": spearman(mp["local"], r["stats"]["brightness"]),
                "rho_signed_vs_ndvi": spearman(mp["signed"], r["stats"]["ndvi"]),
            })
        if len(exps) == 2:
            rows.append({"chip_id": r["chip_id"], "quartile": r["quartile"], "ndvi_mean": r["ndvi_mean"],
                         "model": f"{exps[1]}_vs_{exps[0]}",
                         "rho_local_maps": spearman(r["maps"][exps[0]]["local"], r["maps"][exps[1]]["local"])})
    stats = pd.DataFrame(rows)
    stats.to_csv(out_dir / "occlusion_stats.csv", index=False)
    np.savez_compressed(out_dir / "occlusion_maps.npz", **{
        f"{r['chip_id']}__{e}__{k}": r["maps"][e][k] for r in records for e in exps for k in ("base", "local", "global", "signed")})

    fig_maps(records, exps, names, out_dir / "occlusion_maps.png")
    fig_scatter(records, exps, names, colors, out_dir / "sensitivity_vs_ndvi.png")

    per_model = stats[stats["model"].isin(exps)].groupby("model")[
        ["mean_local_sensitivity", "mean_locality", "rho_local_vs_ndvi", "rho_local_vs_ndvi_std", "rho_local_vs_brightness"]].mean()
    L = ["# Occlusion attribution (exploratory)\n",
         f"{len(records)} {args.split} chips, {args.patch_px}px ({args.patch_px * 30} m) patches filled with the chip {args.fill}. "
         "Spearman rho is computed per chip between the sensitivity map and the patch statistic, then averaged.\n",
         "| Model | Mean local sensitivity | Locality | rho vs NDVI | rho vs NDVI std (texture) | rho vs brightness |",
         "|---|---|---|---|---|---|"]
    for m, r in per_model.iterrows():
        L.append(f"| {names[m]} | {r['mean_local_sensitivity']:.5f} | {r['mean_locality']:.2f} | {r['rho_local_vs_ndvi']:+.2f} | "
                 f"{r['rho_local_vs_ndvi_std']:+.2f} | {r['rho_local_vs_brightness']:+.2f} |")
    if len(exps) == 2:
        sim = stats[stats["model"] == f"{exps[1]}_vs_{exps[0]}"]["rho_local_maps"].mean()
        L.append(f"\nAgreement between the two models' sensitivity maps (mean Spearman rho): {sim:+.2f}")
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    logger.info("done -> %s", out_dir)


if __name__ == "__main__":
    main()
