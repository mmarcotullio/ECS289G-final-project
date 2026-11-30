"""Training loop for the Prithvi albedo regressor (frozen probe or LoRA fine-tuning).

1. MaskedAlbedoLoss: Huber loss on the 14x14 grid, masked by the MCD43A3 mandatory quality flag.
2. Optimizer and scheduler: AdamW with differential learning rates for backbone vs. decoder
   (via model.trainable_parameter_groups()) and a cosine schedule with linear warmup.
3. Loop: tracks train loss and validation masked RMSE/MAE/bias, saves best and last checkpoints,
   and appends one JSON line per epoch to <output_dir>/<experiment_name>/metrics.jsonl.

Usage:
    python -m src.train --config configs/config.yaml --fine-tune-mode frozen --experiment-name b2_frozen
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import AlbedoChipDataset
from src.models import build_model

logger = logging.getLogger("train")


# ----------------------------------------------------------------------------- config
def load_config(path: str | Path) -> dict[str, Any]:
    """Read the YAML config."""
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- loss
class MaskedAlbedoLoss(nn.Module):
    """Huber loss averaged over the cells that have a good MODIS retrieval."""

    def __init__(self, kind: str = "masked_huber", huber_delta: float = 0.05):
        super().__init__()
        if kind != "masked_huber":
            raise ValueError(f"loss_fn must be 'masked_huber', got {kind!r}")
        self.delta = huber_delta

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean Huber loss over cells where mask == 1."""
        per = nn.functional.huber_loss(pred, target, reduction="none", delta=self.delta)
        return (per * mask).sum() / mask.sum().clamp(min=1.0)


# ----------------------------------------------------------------------------- optimizer / scheduler
def build_optimizer(model, tcfg: dict[str, Any]) -> torch.optim.Optimizer:
    """AdamW with a higher rate for the new decoder than for the LoRA adapters."""
    groups = model.trainable_parameter_groups()
    param_groups = [{"params": groups["decoder"], "lr": float(tcfg["learning_rate_decoder"]), "name": "decoder"}]
    if groups["backbone"]:
        param_groups.append(
            {"params": groups["backbone"], "lr": float(tcfg["learning_rate_backbone"]), "name": "backbone"}
        )
    return torch.optim.AdamW(param_groups, weight_decay=float(tcfg.get("weight_decay", 0.05)))


def build_scheduler(optimizer, tcfg: dict[str, Any], steps_per_epoch: int):
    """Linear warmup, then cosine decay to zero. Stepped once per batch."""
    total = max(1, int(tcfg["max_epochs"]) * steps_per_epoch)
    warmup = int(tcfg.get("warmup_epochs", 0)) * steps_per_epoch
    kind = tcfg.get("lr_scheduler", "cosine")

    def lr_lambda(step: int) -> float:
        """Learning-rate multiplier at a given step."""
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if kind != "cosine":
            return 1.0
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ----------------------------------------------------------------------------- data
def build_dataloaders(cfg: dict[str, Any], batch_size: int, num_workers: int):
    """Train (with flips/rotations) and validation loaders from the manifest."""
    dcfg = cfg["data"]
    manifest, chips_root = dcfg["manifest_path"], dcfg.get("chips_dir")
    train_ds = AlbedoChipDataset(manifest, "train", chips_root, augment=True, seed=cfg["project"]["random_seed"])
    val_ds = AlbedoChipDataset(manifest, "val", chips_root, augment=False)
    pin = torch.cuda.is_available()
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_dl, val_dl


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move the tensors in a batch to the device; leave chip ids alone."""
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, loader, device, loss_fn, use_coords: bool, amp_dtype) -> dict[str, float]:
    """Validation metrics pooled over all good cells, so batches with more masked cells do not count extra."""
    model.eval()
    sq = ab = bias = n = loss_sum = 0.0
    for batch in loader:
        batch = _to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(batch["x"], batch["temporal_coords"] if use_coords else None, batch["location_coords"] if use_coords else None)
        pred = pred.float()
        y, m = batch["y"], batch["mask"]
        loss_sum += loss_fn(pred, y, m).item() * m.sum().item()
        err = (pred - y) * m
        sq += (err**2).sum().item()
        ab += err.abs().sum().item()
        bias += err.sum().item()
        n += m.sum().item()
    n = max(n, 1.0)
    return {"val_loss": loss_sum / n, "val_rmse": math.sqrt(sq / n), "val_mae": ab / n, "val_bias": bias / n, "val_pixels": n}


# ----------------------------------------------------------------------------- training
def train(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Train one model, validating and checkpointing every epoch. Returns the run summary."""
    set_seed(cfg["project"]["random_seed"])
    tcfg = cfg["training"]
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    out_dir = Path(cfg["project"]["output_dir"]) / cfg["project"]["experiment_name"]
    ckpt_dir = Path(cfg["project"].get("checkpoint_dir", "checkpoints")) / cfg["project"]["experiment_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_resolved.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    train_dl, val_dl = build_dataloaders(cfg, int(tcfg["batch_size"]), int(tcfg.get("num_workers", 4)))
    steps_per_epoch = len(train_dl) if not args.max_steps_per_epoch else min(len(train_dl), args.max_steps_per_epoch)

    model = build_model(cfg).to(device)
    counts = model.count_parameters()
    logger.info("model=%s mode=%s params=%s device=%s", cfg["model"]["name"], model.fine_tune_mode, counts, device)

    loss_fn = MaskedAlbedoLoss(tcfg.get("loss_fn", "masked_huber"), float(tcfg.get("huber_delta", 0.05)))
    optimizer = build_optimizer(model, tcfg)
    scheduler = build_scheduler(optimizer, tcfg, steps_per_epoch)

    # Mixed precision: bf16 where supported, else fp16 with loss scaling, else off.
    amp_enabled = bool(tcfg.get("amp", True)) and device.type == "cuda"
    amp_dtype = None
    if amp_enabled:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    use_coords = bool(cfg["model"].get("use_temporal_location_metadata", True))
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    metrics_path = out_dir / "metrics.jsonl"
    best_rmse, best_epoch, history = float("inf"), -1, []
    step = 0
    for epoch in range(int(tcfg["max_epochs"])):
        model.train()
        t0, run_loss, run_n = time.time(), 0.0, 0
        for i, batch in enumerate(train_dl):
            if args.max_steps_per_epoch and i >= args.max_steps_per_epoch:
                break
            batch = _to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(batch["x"], batch["temporal_coords"] if use_coords else None, batch["location_coords"] if use_coords else None)
            loss = loss_fn(pred.float(), batch["y"], batch["mask"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)  # clip on true gradient magnitudes
                torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            run_loss += loss.item()
            run_n += 1
            if args.log_every and step % args.log_every == 0:
                logger.info("epoch %d step %d loss %.5f lr %.2e", epoch, step, loss.item(), optimizer.param_groups[0]["lr"])

        val = evaluate(model, val_dl, device, loss_fn, use_coords, amp_dtype)
        rec = {"epoch": epoch, "step": step, "train_loss": run_loss / max(run_n, 1), "epoch_time_s": time.time() - t0, **val}
        history.append(rec)
        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info("epoch %d train_loss %.5f val_rmse %.5f val_mae %.5f val_bias %+.5f (%.0fs)",
                    epoch, rec["train_loss"], val["val_rmse"], val["val_mae"], val["val_bias"], rec["epoch_time_s"])

        state = {"epoch": epoch, "model": _trainable_state_dict(model), "config": cfg, "metrics": rec}
        torch.save(state, ckpt_dir / "last.pt")
        if val["val_rmse"] < best_rmse:  # model selection on validation RMSE
            best_rmse, best_epoch = val["val_rmse"], epoch
            torch.save(state, ckpt_dir / "best.pt")

    summary = {"best_val_rmse": best_rmse, "best_epoch": best_epoch, "epochs": len(history), "params": counts}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("done: %s", summary)
    return summary


def _trainable_state_dict(model) -> dict[str, torch.Tensor]:
    """Save only trainable tensors (decoder + LoRA adapters); the frozen backbone is reloadable."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable or k.startswith("decoder.")}


def load_trained(model, ckpt_path: str | Path, strict: bool = False):
    """Load a checkpoint into a freshly built model. Not strict, because the frozen backbone is not in the file."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["model"], strict=strict)
    return state


# ----------------------------------------------------------------------------- CLI
def parse_args(argv=None) -> argparse.Namespace:
    """Command-line flags; most override a config value."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--fine-tune-mode", choices=["frozen", "lora"], help="override model.fine_tune_mode")
    p.add_argument("--experiment-name", help="override project.experiment_name")
    p.add_argument("--epochs", type=int, help="override training.max_epochs")
    p.add_argument("--batch-size", type=int, help="override training.batch_size")
    p.add_argument("--lr-decoder", type=float, help="override training.learning_rate_decoder")
    p.add_argument("--lr-backbone", type=float, help="override training.learning_rate_backbone")
    p.add_argument("--decoder-padding", choices=["zeros", "replicate", "reflect"],
                   help="override model.decoder_padding_mode (padding of the decoder's 3x3 conv)")
    p.add_argument("--reflectance-skip", action="store_true",
                   help="set model.reflectance_skip: feed block-averaged input reflectances to the decoder")
    p.add_argument("--decoder-depth", type=int, help="override model.decoder_depth (number of 3x3 conv layers, default 1)")
    p.add_argument("--decoder-type", choices=["conv", "unet"],
                   help="override model.decoder_type (conv = original head on the last block; unet = multi-level UNet)")
    p.add_argument("--decoder-norm", choices=["batch", "group"],
                   help="override model.decoder_norm (UNet decoder only; group = GroupNorm, batch-size independent)")
    p.add_argument("--seed", type=int, help="override project.random_seed (init, shuffling, augmentation; splits are fixed by the manifest)")
    p.add_argument("--num-workers", type=int)
    p.add_argument("--device", help="cuda, cuda:1, or cpu (default: auto)")
    p.add_argument("--max-steps-per-epoch", type=int, default=None)
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args(argv)


def apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Command-line flags take precedence over the YAML."""
    if args.fine_tune_mode:
        cfg["model"]["fine_tune_mode"] = args.fine_tune_mode
    if args.experiment_name:
        cfg["project"]["experiment_name"] = args.experiment_name
    if args.epochs is not None:
        cfg["training"]["max_epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr_decoder is not None:
        cfg["training"]["learning_rate_decoder"] = args.lr_decoder
    if args.lr_backbone is not None:
        cfg["training"]["learning_rate_backbone"] = args.lr_backbone
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    if args.decoder_padding:
        cfg["model"]["decoder_padding_mode"] = args.decoder_padding
    if args.reflectance_skip:
        cfg["model"]["reflectance_skip"] = True
    if args.decoder_depth is not None:
        cfg["model"]["decoder_depth"] = args.decoder_depth
    if args.seed is not None:
        cfg["project"]["random_seed"] = args.seed
    if args.decoder_type:
        cfg["model"]["decoder_type"] = args.decoder_type
    if args.decoder_norm:
        cfg["model"]["decoder_norm"] = args.decoder_norm
    return cfg


def main(argv=None) -> None:
    """Load the config, apply overrides, and train."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    args = parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args)
    train(cfg, args)


if __name__ == "__main__":
    main()
