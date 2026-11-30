"""Run: python scripts/ens_predict.py (needs the trained checkpoints) -> outputs/ensemble/<run>.npz

Val/test predictions (plain and 8-way flip/rotation TTA) for every Prithvi run, saved for ensembling."""
import os, sys, time, numpy as np, torch
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ".")  # repo root
from pathlib import Path
from torch.utils.data import DataLoader
from src.dataset import AlbedoChipDataset
from src.evaluate import load_prithvi
EXPS = ["b2_frozen", "prithvi_lora", "lora_lr5e-4_rep", "lora_lr5e-4_rep_refl", "lora_lr5e-4_rep_e50", "lora_lr5e-4_rep_deep3_e50",
        "lora_lr5e-4_rep_deep3_e50_s1", "lora_lr5e-4_rep_deep3_e50_s2", "lora_lr5e-4_rep_unet_e50",
        "lora_lr5e-4_rep_unetgn_e50", "lora_lr5e-4_rep_unetgn_lrd3e-4_e50"]
out = Path("outputs/ensemble"); out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
def run(model, x, tc, lc, k, flip):
    xt = torch.rot90(x, k, dims=(-2, -1)); xt = torch.flip(xt, dims=(-1,)) if flip else xt
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = model(xt, tc, lc).float()
    y = torch.flip(y, dims=(-1,)) if flip else y
    return torch.rot90(y, -k, dims=(-2, -1))
for exp in EXPS:
    f = out / f"{exp}.npz"
    if not Path(f"checkpoints/{exp}/best.pt").exists(): print("no checkpoint, skipping", exp); continue
    if f.exists(): print("exists", f); continue
    t0 = time.time(); model, cfg, _ = load_prithvi(Path(f"checkpoints/{exp}/best.pt"), dev); res = {}
    for split in ("val", "test"):
        dl = DataLoader(AlbedoChipDataset("data/chips/manifest.parquet", split, augment=False), batch_size=16, num_workers=4)
        P, T, Y, M, ids = [], [], [], [], []
        with torch.no_grad():
            for b in dl:
                x, tc, lc = b["x"].to(dev), b["temporal_coords"].to(dev), b["location_coords"].to(dev)
                P.append(run(model, x, tc, lc, 0, False).cpu().numpy())
                T.append(torch.stack([run(model, x, tc, lc, k, fl) for k in range(4) for fl in (False, True)]).mean(0).cpu().numpy())
                Y.append(b["y"].numpy()); M.append(b["mask"].numpy()); ids += list(b["chip_id"])
        res.update({f"{split}_plain": np.concatenate(P), f"{split}_tta": np.concatenate(T), f"{split}_y": np.concatenate(Y),
                    f"{split}_mask": np.concatenate(M), f"{split}_chip_id": np.array(ids)})
    np.savez_compressed(f, **res); print(f"{exp}: {time.time()-t0:.0f}s")
    del model; torch.cuda.empty_cache()
