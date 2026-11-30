#!/usr/bin/env bash
# Decoder / learning-rate experiments on top of the original LoRA run (configs/config.yaml settings otherwise).
# Run from the repo root, one at a time (concurrent runs on one 16 GB GPU slowed each other down ~7x).
# Each 50-epoch run takes ~22 min on an RTX 5070 Ti. Then evaluate with configs/experiments.yaml (see README).
set -euo pipefail

COMMON="--fine-tune-mode lora --lr-backbone 5e-4 --num-workers 6 --log-every 0"   # LoRA LR 10x the original 5e-5
ONE="--decoder-depth 1"   # runs 1-3 and 5 used the original one-layer head; the config default is now three

# 0. frozen baseline (B2): same 3-layer head, 50 epochs and seeds as the final model, without LoRA
python -m src.train --fine-tune-mode frozen --epochs 50 --num-workers 6 --log-every 0 --experiment-name final_baseline/b2_frozen_deep3_e50
for s in 1 2; do
  python -m src.train --fine-tune-mode frozen --epochs 50 --num-workers 6 --log-every 0 --seed $s \
      --experiment-name final_baseline/b2_frozen_deep3_e50_s$s
done

# 1. learning rate + replicate padding (30 epochs, like the original run)
python -m src.train $COMMON --epochs 30 $ONE --decoder-padding replicate --experiment-name lora_lr5e-4_rep
# 2. same + block-averaged input reflectances into the head
python -m src.train $COMMON --epochs 30 $ONE --decoder-padding replicate --reflectance-skip --experiment-name lora_lr5e-4_rep_refl
# 3. same as 1 with 50 epochs
python -m src.train $COMMON --epochs 50 $ONE --decoder-padding replicate --experiment-name lora_lr5e-4_rep_e50
# 4. 3-layer conv head, three seeds
python -m src.train $COMMON --epochs 50 --decoder-padding replicate --decoder-depth 3 --experiment-name final_LoRA_method/lora_lr5e-4_rep_deep3_e50
for s in 1 2; do
  python -m src.train $COMMON --epochs 50 --decoder-padding replicate --decoder-depth 3 --seed $s \
      --experiment-name final_LoRA_method/lora_lr5e-4_rep_deep3_e50_s$s
done
# 5. multi-level UNet decoder: BatchNorm, GroupNorm, GroupNorm with a lower decoder LR
python -m src.train $COMMON --epochs 50 $ONE --decoder-padding replicate --decoder-type unet --experiment-name lora_lr5e-4_rep_unet_e50
python -m src.train $COMMON --epochs 50 $ONE --decoder-padding replicate --decoder-type unet --decoder-norm group \
    --experiment-name lora_lr5e-4_rep_unetgn_e50
python -m src.train $COMMON --epochs 50 $ONE --decoder-padding replicate --decoder-type unet --decoder-norm group --lr-decoder 3e-4 \
    --experiment-name lora_lr5e-4_rep_unetgn_lrd3e-4_e50
