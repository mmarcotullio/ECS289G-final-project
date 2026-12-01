# Decoder experiments, test-time augmentation and ensembles

Follow-up work on top of the main pipeline in README.md. The original LoRA adapters barely moved at
`learning_rate_backbone: 5e-5`, so these runs use 5e-4 and try decoder changes.

## Final models
* **B2** (`checkpoints/final_baseline/`): frozen backbone, three-layer conv head, replicate padding, 50 epochs, seeds 42, 1, 2.
* **Fine-tuned** (`checkpoints/final_LoRA_method/`): the same head, padding, epochs and seeds, plus LoRA adapters at learning rate 5e-4.

The two differ only in the adapters. `configs/experiments.yaml` lists them as `ensemble.frozen_group` and `ensemble.seed_group`,
and `scripts/make_report_figures.py` averages each over its seeds. The remaining runs below are the experiments that led here.

## Code
* `src/models.py` / `src/train.py`: decoder options. Checkpoints store their own settings, so the original one-layer checkpoints still load;
  `configs/config.yaml` now sets the three-layer head with replicate padding for new runs.
  Set them in the config (`model:` section) or with `train.py` flags:

  | config key | flag | values |
  |---|---|---|
  | `decoder_type` | `--decoder-type` | `conv` (head on the last block, default) or `unet` (multi-level UNet) |
  | `decoder_depth` | `--decoder-depth` | conv head: number of 3x3 conv layers (1 = original head; config default 3) |
  | `decoder_padding_mode` | `--decoder-padding` | `zeros` (original), `replicate` (config default), `reflect` |
  | `reflectance_skip` | `--reflectance-skip` | conv head: also feed block-averaged input reflectances |
  | `decoder_norm` | `--decoder-norm` | UNet only: `batch` (default) or `group` |
  | `unet_layers` | – | UNet only: transformer blocks used as feature levels (default `[5, 11, 17, 23]`) |
  | `project.random_seed` | `--seed` | training seed (splits stay fixed by the manifest) |
* `scripts/run_head_experiments.sh`: the exact training command for every run.
* `configs/experiments.yaml`: all runs, for `src.evaluate` and `src.ensemble`.
* `src/ensemble.py`: test-time augmentation (8 flips/rotations per chip) and ensembles, chosen on val and
  reported on test with the same cell bootstrap as `src.evaluate`.
* `src/figures.py`: extra report figures from the saved predictions (study area, per-chip comparisons,
  error breakdown).

## Running
```bash
bash scripts/run_head_experiments.sh                               # 9 runs, ~22 min each on one GPU
python -m src.evaluate all --config configs/experiments.yaml       # -> outputs/evaluation_experiments/
python -m src.ensemble all --config configs/experiments.yaml       # -> outputs/ensemble/summary.md
python -m src.figures                                              # -> outputs/evaluation/figures_extra/
```

## Vegetation structure figures
`src/cell_features.py` builds a per-cell test table (30 m NDVI mean and patchiness, brightness, albedo, and the
squared errors of B1, and of B2 and the fine-tuned model each averaged over their three seeds) and a cluster-bootstrap binned gain.
It needs `outputs/ensemble/*.npz` from `src.ensemble predict`.
```bash
python scripts/fig_gain_vs_patchiness.py          # gain vs within-cell NDVI std: B2 vs B1, and tuned vs B2
python scripts/fig_tuned_gain_vs_brightness.py    # tuned vs B2 by brightness, with error spread and bias
```
Both write to `outputs/evaluation/figures_extra/`.
