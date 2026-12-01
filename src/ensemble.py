"""Test-time augmentation (TTA) and ensembles of the trained Prithvi runs.

Two stages (run both with `all`):

  predict  For every run in `ensemble.members`, predict the val and test chips twice: plainly, and averaged
           over the 8 flip/rotation versions of each chip (each output is rotated/flipped back first).
           Writes outputs/ensemble/<run>.npz.

  report   Compares single runs (plain vs TTA) and candidate ensembles on val, picks the best on val,
           and reports it on test once: RMSE with a 95% cluster bootstrap over 0.25 deg cells, and the
           improvement over the frozen probe (B2), the original LoRA run and a single reference run.
           Writes outputs/ensemble/summary.json and summary.md.

Candidate ensembles: the mean of all runs (plain and TTA), the mean of the seed group, the best UNet
(chosen on val), seeds + best UNet, and non-negative least-squares (NNLS) weights fitted on val over all
runs plus the random forest. With this many candidates, compare the winner against the pre-specified
"mean of all runs (TTA)" to see how much choosing on val helps.

Usage:
    python -m src.ensemble all --config configs/experiments.yaml
    python -m src.ensemble report --config configs/experiments.yaml   # reuse saved predictions
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluate import label as base_label
from src.evaluate import load_config, load_prithvi, pick_device, spatial_cell

logger = logging.getLogger("ensemble")

# readable names for the experiment runs (src.evaluate.MODEL_STYLE covers the original models)
RUN_LABELS = {
    "final_baseline/b2_frozen_deep3_e50": "B2 frozen, 3-layer head, seed 42",
    "final_baseline/b2_frozen_deep3_e50_s1": "B2 frozen, 3-layer head, seed 1",
    "final_baseline/b2_frozen_deep3_e50_s2": "B2 frozen, 3-layer head, seed 2",
    "lora_lr5e-4_rep": "LoRA, LR 5e-4, replicate pad",
    "lora_lr5e-4_rep_refl": "LoRA, LR 5e-4, pad + reflectance",
    "lora_lr5e-4_rep_e50": "LoRA, LR 5e-4, pad, 50 ep",
    "final_LoRA_method/lora_lr5e-4_rep_deep3_e50": "LoRA, 3-layer head, seed 42",
    "final_LoRA_method/lora_lr5e-4_rep_deep3_e50_s1": "LoRA, 3-layer head, seed 1",
    "final_LoRA_method/lora_lr5e-4_rep_deep3_e50_s2": "LoRA, 3-layer head, seed 2",
    "lora_lr5e-4_rep_unet_e50": "LoRA, UNet (BatchNorm)",
    "lora_lr5e-4_rep_unetgn_e50": "LoRA, UNet (GroupNorm)",
    "lora_lr5e-4_rep_unetgn_lrd3e-4_e50": "LoRA, UNet (GroupNorm, decoder LR 3e-4)",
}


def label(name: str) -> str:
    """Readable run name."""
    return RUN_LABELS.get(name) or base_label(name)


SPLITS = ("val", "test")


# ----------------------------------------------------------------------------- predict
def dihedral_predict(model, x, tc, lc, k: int, flip: bool, amp_dtype):
    """Predict on x rotated k*90 deg (and mirrored), then undo the transform on the 14x14 output."""
    import torch

    xt = torch.rot90(x, k, dims=(-2, -1))
    if flip:
        xt = torch.flip(xt, dims=(-1,))
    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        y = model(xt, tc, lc).float()
    if flip:
        y = torch.flip(y, dims=(-1,))  # undo in reverse order
    return torch.rot90(y, -k, dims=(-2, -1))


def predict_run(cfg: dict, exp: str, out_dir: Path, device, batch_size: int, num_workers: int) -> None:
    """Plain and 8-way TTA predictions for the val and test chips of one run -> <out_dir>/<exp>.npz."""
    import torch
    from torch.utils.data import DataLoader

    from src.dataset import AlbedoChipDataset

    out_path = out_dir / f"{exp}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)  # names like final_LoRA_method/<run> are subfolders
    ckpt = Path(cfg["project"].get("checkpoint_dir", "checkpoints")) / exp / "best.pt"
    if out_path.exists():
        logger.info("%s: predictions exist, skipping", exp)
        return
    if not ckpt.exists():
        logger.warning("%s: no checkpoint at %s, skipping", exp, ckpt)
        return

    t0 = time.time()
    model, ckpt_cfg, _ = load_prithvi(ckpt, device)
    use_coords = bool(ckpt_cfg["model"].get("use_temporal_location_metadata", True))
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    d = cfg["data"]
    res = {}
    for split in SPLITS:
        ds = AlbedoChipDataset(d["manifest_path"], split, d.get("chips_dir"), augment=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        plain, tta, ys, masks, ids = [], [], [], [], []
        with torch.no_grad():
            for b in dl:
                x = b["x"].to(device)
                tc = b["temporal_coords"].to(device) if use_coords else None
                lc = b["location_coords"].to(device) if use_coords else None
                plain.append(dihedral_predict(model, x, tc, lc, 0, False, amp_dtype).cpu().numpy())
                views = [dihedral_predict(model, x, tc, lc, k, f, amp_dtype) for k in range(4) for f in (False, True)]
                tta.append(torch.stack(views).mean(0).cpu().numpy())
                ys.append(b["y"].numpy())
                masks.append(b["mask"].numpy())
                ids += list(b["chip_id"])
        res.update({f"{split}_plain": np.concatenate(plain), f"{split}_tta": np.concatenate(tta),
                    f"{split}_y": np.concatenate(ys), f"{split}_mask": np.concatenate(masks),
                    f"{split}_chip_id": np.array(ids)})
    np.savez_compressed(out_path, **res)
    logger.info("%s: val+test, plain+TTA in %.0fs -> %s", exp, time.time() - t0, out_path)


# ----------------------------------------------------------------------------- report
class Predictions:
    """Saved predictions of every available run, aligned by chip, plus the random forest on the same grid."""

    def __init__(self, cfg: dict, members: list[str], out_dir: Path, rf_exp: str):
        self.members = [m for m in members if (out_dir / f"{m}.npz").exists()]
        missing = sorted(set(members) - set(self.members))
        if missing:
            logger.warning("no saved predictions for %s; left out (run the predict stage)", missing)
        if not self.members:
            raise SystemExit("no saved predictions; run `python -m src.ensemble predict` first")
        self.d = {m: dict(np.load(out_dir / f"{m}.npz")) for m in self.members}
        ref = self.d[self.members[0]]
        for m in self.members[1:]:
            for s in SPLITS:
                if not (self.d[m][f"{s}_chip_id"] == ref[f"{s}_chip_id"]).all():
                    raise RuntimeError(f"{m}: chip order differs from {self.members[0]} on {s}")
        self.chip_id = {s: ref[f"{s}_chip_id"] for s in SPLITS}
        self.y = {s: ref[f"{s}_y"] for s in SPLITS}
        self.good = {s: ref[f"{s}_mask"] == 1 for s in SPLITS}
        self.rf = self._rf_grids(Path(cfg["project"]["output_dir"]) / rf_exp / "predictions.parquet")

    def _rf_grids(self, path: Path) -> dict[str, np.ndarray] | None:
        """Random forest predictions as (chips, 14, 14) grids, in the same chip order."""
        if not path.exists():
            logger.warning("no random forest predictions at %s; NNLS ensemble uses Prithvi runs only", path)
            return None
        rf = pd.read_parquet(path)
        rf["chip_id"] = rf["chip_id"].astype(str)
        out = {}
        for s in SPLITS:
            g = rf[rf["split"] == s].set_index(["chip_id", "row", "col"])["pred"]
            out[s] = np.stack([g.loc[c].sort_index().values.reshape(14, 14) for c in self.chip_id[s]])
        return out

    def pred(self, member: str, split: str, tta: bool) -> np.ndarray:
        """Predictions of one run (or "rf") for a split."""
        if member == "rf":
            return self.rf[split]
        return self.d[member][f"{split}_{'tta' if tta else 'plain'}"]

    def rmse(self, p: np.ndarray, split: str) -> float:
        """RMSE over the good cells of a split."""
        e = (p - self.y[split])[self.good[split]]
        return float(np.sqrt(np.mean(e**2)))


def nnls_weights(P: Predictions, members: list[str]) -> dict[str, float]:
    """Non-negative weights over the members' val TTA predictions (and the RF), normalized to sum to 1."""
    from scipy.optimize import nnls

    X = np.stack([P.pred(m, "val", True)[P.good["val"]] for m in members], axis=1)
    w, _ = nnls(X, P.y["val"][P.good["val"]])
    return dict(zip(members, w / w.sum()))


def cell_bootstrap(P: Predictions, preds: dict[str, np.ndarray], cells: np.ndarray, n_boot: int, seed: int):
    """Test RMSE per prediction set for n_boot resamples of the spatial cells (same draws for all sets)."""
    good = P.good["test"]
    sq = {k: (((v - P.y["test"]) ** 2) * good).sum((1, 2)) for k, v in preds.items()}
    n = good.sum((1, 2))
    uniq = np.unique(cells)
    rows = {c: np.nonzero(cells == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    boot = {k: np.empty(n_boot) for k in preds}
    for i in range(n_boot):
        sel = np.concatenate([rows[c] for c in rng.choice(uniq, len(uniq))])
        for k in preds:
            boot[k][i] = np.sqrt(sq[k][sel].sum() / n[sel].sum())
    chip_rmse = {k: np.sqrt(sq[k] / np.maximum(n, 1)) for k in preds}
    return boot, chip_rmse


def report(cfg: dict) -> dict[str, Any]:
    """Single-run and ensemble tables, chosen on val, with test bootstrap comparisons."""
    ecfg = cfg["ensemble"]
    out_dir = Path(ecfg.get("output_dir", "outputs/ensemble"))
    level = float(cfg.get("evaluation", {}).get("confidence_level", 0.95))
    n_boot = int(cfg.get("evaluation", {}).get("bootstrap_iterations", 1000))
    seed = int(cfg["project"]["random_seed"])
    rf_exp = cfg.get("evaluation", {}).get("rf_experiment", "b1_rf")

    P = Predictions(cfg, list(ecfg["members"]), out_dir, rf_exp)
    runs = P.members
    seeds = [m for m in ecfg.get("seed_group", []) if m in runs]
    unets = [m for m in ecfg.get("unet_group", []) if m in runs]

    # 1. single runs, plain vs TTA
    single = pd.DataFrame([{
        "run": m, "name": label(m),
        **{f"{s}_{v}": P.rmse(P.pred(m, s, v == "tta"), s) for s in SPLITS for v in ("plain", "tta")},
    } for m in runs])
    if P.rf is not None:
        single = pd.concat([single, pd.DataFrame([{"run": rf_exp, "name": label(rf_exp),
                                                   "val_plain": P.rmse(P.rf["val"], "val"),
                                                   "test_plain": P.rmse(P.rf["test"], "test")}])])
    single.to_csv(out_dir / "single_runs.csv", index=False)

    # 2. how similar are the members' errors? (val, TTA)
    res = np.stack([(P.pred(m, "val", True) - P.y["val"])[P.good["val"]] for m in runs])
    cc = np.corrcoef(res)
    off = cc[~np.eye(len(runs), dtype=bool)]
    corr = {"min": float(off.min()), "median": float(np.median(off))}
    if P.rf is not None:
        rf_res = (P.rf["val"] - P.y["val"])[P.good["val"]]
        corr["rf_median"] = float(np.median([np.corrcoef(r, rf_res)[0, 1] for r in res]))

    # 3. candidate ensembles; pick on val
    def mean_of(members, split, tta):
        """Unweighted mean of the members' predictions."""
        return np.mean([P.pred(m, split, tta) for m in members], axis=0)

    cands = {
        "mean of all runs (plain)": lambda s: mean_of(runs, s, False),
        "mean of all runs (TTA)": lambda s: mean_of(runs, s, True),
    }
    best_unet = None
    if len(seeds) > 1:
        cands[f"mean of {len(seeds)} seeds (TTA)"] = lambda s: mean_of(seeds, s, True)
    if unets:
        best_unet = min(unets, key=lambda m: P.rmse(P.pred(m, "val", True), "val"))
        cands["best UNet on val (TTA)"] = lambda s: P.pred(best_unet, s, True)
        if seeds:
            cands["seeds + best UNet (TTA)"] = lambda s: mean_of(seeds + [best_unet], s, True)
    weights = nnls_weights(P, runs + (["rf"] if P.rf is not None else []))
    cands["NNLS weights fitted on val"] = lambda s: sum(w * P.pred(m, s, True) for m, w in weights.items())

    ens = pd.DataFrame([{"ensemble": k, "val": P.rmse(f("val"), "val"), "test": P.rmse(f("test"), "test")}
                        for k, f in cands.items()])
    ens.to_csv(out_dir / "ensembles.csv", index=False)
    chosen = ens.loc[ens["val"].idxmin(), "ensemble"]

    # 4. test: chosen ensemble vs references, cell bootstrap
    refs = [r for r in ecfg.get("compare_to", []) if r in runs]
    preds = {"ensemble": cands[chosen]("test"), **{r: P.pred(r, "test", False) for r in refs}}
    man = pd.read_parquet(cfg["data"]["manifest_path"]).set_index("chip_id")
    ids = P.chip_id["test"]
    cells = spatial_cell(man.loc[ids, "lat"].values, man.loc[ids, "lon"].values,
                         float(cfg["splitting"]["cell_size_deg"]))
    boot, chip_rmse = cell_bootstrap(P, preds, cells, n_boot, seed)
    q = [100 * (1 - level) / 2, 100 * (1 + level) / 2]
    comparisons = []
    for r in refs:
        imp = 100 * (1 - boot["ensemble"] / boot[r])
        comparisons.append({
            "reference": r, "name": label(r),
            "rmse_reduction_pct": 100 * (1 - P.rmse(preds["ensemble"], "test") / P.rmse(preds[r], "test")),
            "ci_low": float(np.percentile(imp, q[0])), "ci_high": float(np.percentile(imp, q[1])),
            "chips_better": int((chip_rmse["ensemble"] < chip_rmse[r]).sum()), "n_chips": len(ids),
        })

    seed_test = single.set_index("run").loc[seeds, "test_plain"] if seeds else pd.Series(dtype=float)
    summary = {
        "members": runs, "chosen_on_val": chosen, "best_unet_on_val": best_unet,
        "nnls_weights": {m: float(w) for m, w in weights.items()},
        "member_error_correlation": corr,
        "seed_spread_test_plain": {"mean": float(seed_test.mean()), "sd": float(seed_test.std())} if len(seeds) > 1 else None,
        "test_rmse": P.rmse(preds["ensemble"], "test"),
        "test_rmse_ci": [float(np.percentile(boot["ensemble"], q[0])), float(np.percentile(boot["ensemble"], q[1]))],
        "comparisons": comparisons,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    write_markdown(summary, single, ens, out_dir / "summary.md", level)
    logger.info("chosen on val: %s | test RMSE %.5f [%.5f, %.5f] -> %s", chosen, summary["test_rmse"],
                *summary["test_rmse_ci"], out_dir)
    return summary


def write_markdown(s: dict, single: pd.DataFrame, ens: pd.DataFrame, path: Path, level: float) -> None:
    """Paste-ready tables."""
    pct = int(round(100 * level))
    lines = ["# TTA and ensembles", "",
             "RMSE on good-quality cells. TTA = mean over the 8 flip/rotation versions of each chip.", "",
             "## Single runs", "", "| Run | Val (plain) | Val (TTA) | Test (plain) | Test (TTA) |", "|---|---|---|---|---|"]
    for _, r in single.iterrows():
        cell = lambda v: "–" if pd.isna(v) else f"{v:.5f}"  # noqa: E731
        lines.append(f"| {r['name']} | {cell(r['val_plain'])} | {cell(r.get('val_tta'))} | "
                     f"{cell(r['test_plain'])} | {cell(r.get('test_tta'))} |")
    if s["seed_spread_test_plain"]:
        sp = s["seed_spread_test_plain"]
        lines += ["", f"Seed group, test RMSE (plain): {sp['mean']:.5f} ± {sp['sd']:.5f} (sd)."]
    c = s["member_error_correlation"]
    lines += ["", f"Correlation of members' val errors: median {c['median']:.3f} (min {c['min']:.3f})"
              + (f"; with the random forest: median {c['rf_median']:.3f}." if "rf_median" in c else "."),
              "", "## Ensembles (chosen on val)", "", "| Ensemble | Val | Test |", "|---|---|---|"]
    for _, r in ens.iterrows():
        mark = " **(chosen)**" if r["ensemble"] == s["chosen_on_val"] else ""
        lines.append(f"| {r['ensemble']}{mark} | {r['val']:.5f} | {r['test']:.5f} |")
    lo, hi = s["test_rmse_ci"]
    lines += ["", f"## Chosen ensemble on test: RMSE {s['test_rmse']:.5f} [{lo:.5f}, {hi:.5f}] ({pct}% cell bootstrap)", "",
              "| Compared with | RMSE reduction | CI | Chips better |", "|---|---|---|---|"]
    for r in s["comparisons"]:
        lines.append(f"| {r['name']} | {r['rmse_reduction_pct']:+.1f}% | [{r['ci_low']:+.1f}%, {r['ci_high']:+.1f}%] | "
                     f"{r['chips_better']}/{r['n_chips']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- CLI
def parse_args(argv=None) -> argparse.Namespace:
    """Command-line flags."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["predict", "report", "all"])
    p.add_argument("--config", default="configs/experiments.yaml")
    p.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args(argv)


def main(argv=None) -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    args = parse_args(argv)
    cfg = load_config(args.config)
    if "ensemble" not in cfg:
        raise SystemExit(f"{args.config} has no `ensemble:` section (see configs/experiments.yaml)")
    out_dir = Path(cfg["ensemble"].get("output_dir", "outputs/ensemble"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("predict", "all"):
        device = pick_device(args.device)
        for exp in cfg["ensemble"]["members"]:
            predict_run(cfg, exp, out_dir, device, args.batch_size, args.num_workers)
    if args.stage in ("report", "all"):
        report(cfg)


if __name__ == "__main__":
    main()
