"""Run after scripts/ens_predict.py: python scripts/ens_analyze.py -> outputs/ensemble/summary.json

Ensemble analysis: choose on val, report test once with a cell bootstrap."""
import os, sys, json
import numpy as np, pandas as pd
from scipy.optimize import nnls
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ".")  # repo root
from src.evaluate import spatial_cell

EXPS = ["b2_frozen", "prithvi_lora", "lora_lr5e-4_rep", "lora_lr5e-4_rep_refl", "lora_lr5e-4_rep_e50", "lora_lr5e-4_rep_deep3_e50",
        "lora_lr5e-4_rep_deep3_e50_s1", "lora_lr5e-4_rep_deep3_e50_s2", "lora_lr5e-4_rep_unet_e50",
        "lora_lr5e-4_rep_unetgn_e50", "lora_lr5e-4_rep_unetgn_lrd3e-4_e50"]
NEW = ["lora_lr5e-4_rep", "lora_lr5e-4_rep_refl", "lora_lr5e-4_rep_e50", "lora_lr5e-4_rep_deep3_e50"]
SEEDS = ["lora_lr5e-4_rep_deep3_e50", "lora_lr5e-4_rep_deep3_e50_s1", "lora_lr5e-4_rep_deep3_e50_s2"]
UNETS = ["lora_lr5e-4_rep_unet_e50", "lora_lr5e-4_rep_unetgn_e50", "lora_lr5e-4_rep_unetgn_lrd3e-4_e50"]
EXPS = [e for e in EXPS if os.path.exists(f"outputs/ensemble/{e}.npz")]  # skip runs not available yet
SEEDS = [e for e in SEEDS if e in EXPS]
UNETS = [e for e in UNETS if e in EXPS]
print("members:", EXPS)
D = {e: dict(np.load(f"outputs/ensemble/{e}.npz")) for e in EXPS}
ref = D[EXPS[0]]
for e in EXPS[1:]:
    for s in ("val", "test"):
        assert (D[e][f"{s}_chip_id"] == ref[f"{s}_chip_id"]).all(), "chip order differs"

# random forest predictions in the same (chip, 14, 14) layout
rf = pd.read_parquet("outputs/b1_rf/predictions.parquet")
rf["chip_id"] = rf.chip_id.astype(str)
def rf_grid(split):
    g = rf[rf.split == split].set_index(["chip_id", "row", "col"]).pred
    return np.stack([g.loc[c].sort_index().values.reshape(14, 14) for c in ref[f"{split}_chip_id"]])
RF = {s: rf_grid(s) for s in ("val", "test")}

Y = {s: ref[f"{s}_y"] for s in ("val", "test")}
M = {s: ref[f"{s}_mask"] == 1 for s in ("val", "test")}
def rmse(p, s): return float(np.sqrt(((p - Y[s])[M[s]] ** 2).mean()))
def pred(e, s, tta): return D[e][f"{s}_{'tta' if tta else 'plain'}"]

# 1. single models
rows = []
for e in EXPS:
    rows.append({"model": e, "val_plain": rmse(pred(e, "val", 0), "val"), "val_tta": rmse(pred(e, "val", 1), "val"),
                 "test_plain": rmse(pred(e, "test", 0), "test"), "test_tta": rmse(pred(e, "test", 1), "test")})
rows.append({"model": "b1_rf", "val_plain": rmse(RF["val"], "val"), "test_plain": rmse(RF["test"], "test")})
single = pd.DataFrame(rows)
print("single models\n", single.round(5).to_string(index=False))
_s = single.set_index("model").loc[SEEDS]
print(f"\n3-layer head over {len(SEEDS)} seeds: test plain {_s.test_plain.mean():.5f} +/- {_s.test_plain.std():.5f} (sd), "
      f"val plain {_s.val_plain.mean():.5f} +/- {_s.val_plain.std():.5f}")
UNET = single[single.model.isin(UNETS)].nsmallest(1, "val_tta").model.iloc[0]  # chosen on val
print("best UNet on val:", UNET)

# 2. error correlation between members (val, good cells)
res = np.stack([(pred(e, "val", 1) - Y["val"])[M["val"]] for e in EXPS] + [(RF["val"] - Y["val"])[M["val"]]])
cc = np.corrcoef(res)
names = EXPS + ["b1_rf"]
off = cc[:len(EXPS), :len(EXPS)][~np.eye(len(EXPS), dtype=bool)]
print(f"\nval residual correlation among Prithvi models: min {off.min():.3f}, median {np.median(off):.3f}; "
      f"Prithvi vs RF: median {np.median(cc[-1, :-1]):.3f}")

# 3. candidate ensembles, chosen on val
def mean_of(members, s, tta): return np.mean([pred(e, s, tta) for e in members], axis=0)
top3 = single[single.model != "b1_rf"].nsmallest(3, "val_tta").model.tolist()
cands = {
    "mean all Prithvi (plain)": lambda s: mean_of(EXPS, s, 0),
    "mean all Prithvi (TTA)": lambda s: mean_of(EXPS, s, 1),
    "mean 4 new runs (TTA)": lambda s: mean_of(NEW, s, 1),
    f"mean top-3 on val (TTA)": lambda s: mean_of(top3, s, 1),
    "3-layer head, 3 seeds (TTA)": lambda s: mean_of(SEEDS, s, 1),
    "best UNet single (TTA)": lambda s: pred(UNET, s, 1),
    "3 seeds + best UNet (TTA)": lambda s: mean_of(SEEDS + [UNET], s, 1),
}
# non-negative weights fitted on val (TTA preds of all 6 + RF), normalized to sum 1
Xv = np.stack([pred(e, "val", 1)[M["val"]] for e in EXPS] + [RF["val"][M["val"]]], 1)
w, _ = nnls(Xv, Y["val"][M["val"]]); w = w / w.sum()
def weighted(s):
    return sum(wi * (pred(e, s, 1) if e != "b1_rf" else RF[s]) for wi, e in zip(w, names))
cands["NNLS weights on val (TTA + RF)"] = weighted
print("\nNNLS weights:", {n: round(float(x), 3) for n, x in zip(names, w) if x > 1e-4})

ens = pd.DataFrame([{"ensemble": k, "val": rmse(f("val"), "val"), "test": rmse(f("test"), "test")} for k, f in cands.items()])
print("\nensembles (pick on val)\n", ens.round(5).to_string(index=False))
best = ens.loc[ens.val.idxmin(), "ensemble"]
print("chosen on val:", best, f"(top-3 = {top3})")

# 4. test: cell bootstrap of RMSE and improvement vs B2 and the original LoRA (plain, as in the main report)
man = pd.read_parquet("data/chips/manifest.parquet").set_index("chip_id")
ids = ref["test_chip_id"]
cells = spatial_cell(man.loc[ids, "lat"].values, man.loc[ids, "lon"].values, 0.25)
P_best = cands[best]("test")
comp = {"ensemble": P_best, "b2_frozen": pred("b2_frozen", "test", 0), "prithvi_lora": pred("prithvi_lora", "test", 0),
        "deep3 single (plain)": pred("lora_lr5e-4_rep_deep3_e50", "test", 0)}
sq = {k: ((v - Y["test"]) ** 2 * M["test"]).sum((1, 2)) for k, v in comp.items()}
n = M["test"].sum((1, 2))
uc = np.unique(cells); idx = {c: np.nonzero(cells == c)[0] for c in uc}
rng = np.random.default_rng(42); B = 1000
boot = {k: [] for k in comp}
for _ in range(B):
    sel = np.concatenate([idx[c] for c in rng.choice(uc, len(uc))])
    for k in comp:
        boot[k].append(np.sqrt(sq[k][sel].sum() / n[sel].sum()))
boot = {k: np.array(v) for k, v in boot.items()}
point = {k: np.sqrt(sq[k].sum() / n.sum()) for k in comp}
def ci(a): return np.percentile(a, [2.5, 97.5])
print(f"\nTEST  {best}: RMSE {point['ensemble']:.5f} CI [{ci(boot['ensemble'])[0]:.5f}, {ci(boot['ensemble'])[1]:.5f}]")
for ref_name in ("b2_frozen", "prithvi_lora", "deep3 single (plain)"):
    imp = 100 * (1 - boot["ensemble"] / boot[ref_name])
    p_imp = 100 * (1 - point["ensemble"] / point[ref_name])
    chip_better = int(((sq["ensemble"] / n) < (sq[ref_name] / n)).sum())
    print(f"  vs {ref_name:22s}: {p_imp:+.1f}% CI [{ci(imp)[0]:+.1f}%, {ci(imp)[1]:+.1f}%]  better on {chip_better}/{len(n)} chips")

out = {"single": single.to_dict("records"), "ensembles": ens.to_dict("records"), "chosen": best,
       "nnls_weights": {n_: float(x) for n_, x in zip(names, w)}, "test_point": {k: float(v) for k, v in point.items()}}
json.dump(out, open("outputs/ensemble/summary.json", "w"), indent=2)
np.save("outputs/ensemble/test_pred_chosen.npy", P_best)
