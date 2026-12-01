# Desert Vegetation Impact on Surface Albedo

A spatiotemporal Earth Observation study investigating whether fine-tuning a 30m geospatial foundation model (**Prithvi-EO-2.0**) on multi-temporal multispectral imagery improves estimation of Black-Sky surface albedo across the Mojave Desert.

## Research Question
Does fine-tuning a geospatial foundation model (`Prithvi-EO-2.0`) on multi-temporal 30m surface reflectance improve prediction of coarse-resolution (500m `MODIS MCD43A3`) Black-Sky albedo over the Mojave Desert, and how does accuracy vary with vegetation density?

## Hypothesis
There exists a knowledge gap in how vegetation structure and sparse canopy distribution impact surface albedo in desert ecosystems, which matters because desert vegetation is typically much darker than highly reflective bare soil, meaning that shrub encroachment or degradation drastically alters land-surface climate feedbacks in ways coarse models average out. We expect that fine-tuning a multi-temporal 30m geospatial foundation model (Prithvi-EO-2.0) on Harmonized Landsat Sentinel-2 (HLS) imagery to predict 500m MODIS Black-Sky Albedo will outperform traditional spectral-index baselines, because Prithvi's 3D spatiotemporal self-attention captures the fine-scale texture, shadow-casting, and spatial contrast of sparse desert vegetation that pixel-averaged reflectance indices miss. We will test this by evaluating spatially held-out chips in the Mojave Desert against MODIS MCD43A3 Black-Sky Albedo, and conclude we were wrong if the fine-tuned model fails to reduce root-mean-square error (RMSE) by at least 10% over a Random Forest baseline trained on summary spectral indices. Errors are also compared across NDVI quartiles to see whether any gain is concentrated in more vegetated chips; spatial attribution maps are exploratory and not part of the test.

## Data Architecture
To respect the spatial resolution and spectral pretraining distribution of `Prithvi-EO-2.0`, inputs and targets are paired across scales. HLS and WorldCover come from Microsoft Planetary Computer STAC; MCD43A3 comes from NASA LP DAAC (free Earthdata login required):

1. **Model Inputs ($X$) — Harmonized Landsat Sentinel-2 (`HLS V2`, 30m):**
   * **Spectral Bands (6 bands in exact pretraining order):** Blue (`B02`), Green (`B03`), Red (`B04`), Narrow NIR (`B8A`), SWIR1 (`B11`), SWIR2 (`B12`) in surface reflectance.
   * **Temporal Dimension:** $T = 4$ seasonal composites to capture phenology and soil moisture variations.
   * **Patch Geometry:** `224 × 224` pixels at 30m (`6.72 km × 6.72 km` footprint).
2. **Supervision Targets ($Y$) — `MODIS/061/MCD43A3` (500m Daily 16-Day BRDF/Albedo, tile h08v05):**
   * **Target Variable:** Shortwave broadband Black-Sky Albedo (`Albedo_BSA_shortwave`), averaged over the four seasonal midpoints.
   * **Quality Mask:** `BRDF_Albedo_Band_Mandatory_Quality_shortwave` (from the same product); a cell is kept if at least 3 of 4 seasonal retrievals are full BRDF inversions.
   * **Spatial Alignment:** Each `224 × 224` 30m HLS chip maps onto a co-registered `14 × 14` grid of 480m cells, each sampled from the nearest ~463m MODIS pixel.
3. **Study Area & Stratification:**
   * **Region:** Mojave Desert bounding box (`-118.0, 33.7, -114.0, 37.0`). Chips with more than 5% built-up, cropland, permanent-water, or tree cover per `ESA WorldCover` are excluded, which removes cities, farms, lakes, and the forested ranges on the box's edges; WorldCover is used only for this filter.
   * **Vegetation Fraction Proxy:** Mean chip NDVI from the HLS composites, used only for post-hoc error stratification (sparse vs. denser shrubland).
   * **Spatial Splits:** Chips are grouped into `0.25°` cells (~25 km) and whole cells are assigned to train/val/test (70/15/15), so no test chip shares a cell with a training chip.

## Repository Structure
* `configs/config.yaml`: Central configuration for the Mojave bounding box, land-cover filter, temporal windows, splits, model hyperparameters, and training settings.
* `src/data_pipeline.py`: Builds the chip grid, filters chips with WorldCover, makes cloud-masked seasonal HLS composites (Planetary Computer), samples quality-screened MCD43A3 targets (LP DAAC), and writes the chips and manifest.
* `src/dataset.py`: PyTorch Dataset for the 4D spatiotemporal chips, cell-based spatial splitting, and tabular features for the random forest.
* `src/models.py`: Prithvi-EO-2.0 backbone wrapper (TerraTorch) with frozen or LoRA fine-tuning, spatial aggregation decoder, and the random forest baseline.
* `src/train.py`: Training loop with quality-masked pixel loss and differential learning rates.
* `src/train_rf.py`: Baseline B1 (random forest on per-cell spectral summary features) and reference predictors; writes per-cell predictions.
* `src/evaluate.py`: Test-set evaluation: RMSE/MAE/MBE/R², NDVI-quartile stratification, cluster-bootstrap CIs over 0.25° cells, paired Wilcoxon tests on per-chip MSE, the 10% hypothesis check, and report figures.
* `src/interpret.py`: Exploratory spatial attribution (patch occlusion) comparing where the frozen and fine-tuned models look against 30m NDVI and reflectance.
* `src/ensemble.py`, `src/figures.py`, `src/cell_features.py`, `scripts/`, `configs/experiments.yaml`: Follow-up decoder and learning-rate experiments, test-time augmentation, ensembles, and extra report figures (see Experiments below).
* `figures/final/`: The report's tables and figures. `figures/stale/` holds earlier figures made with the original one-layer runs.

## Setup
Requires Python 3.10+ (TerraTorch) and a CUDA GPU. The pinned torch build targets CUDA 12.6 wheels, which run on NVIDIA driver 525 or newer.

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

The Prithvi-EO-2.0-300M-TL weights (1.2 GB) are downloaded from Hugging Face into `~/.cache/huggingface` the first time a model is built.
To do so, run once from the repo root:
```bash
python -c "from src.models import PrithviAlbedoRegressor; PrithviAlbedoRegressor(fine_tune_mode='frozen')"
```

## Running
Build the dataset (the `modis` stage needs a NASA Earthdata login in `~/.netrc`, see `src/data_pipeline.py`):
```bash
python -m src.data_pipeline grid
python -m src.data_pipeline hls --limit 1400 --parallel 12   # random subset of the 2,956 grid positions; --sites for six test sites, no flag for all
python -m src.data_pipeline modis
python -m src.data_pipeline manifest
```

Train once `data/chips/manifest.parquet` exists (chip format in `src/dataset.py`):
```bash
python -m src.train --fine-tune-mode frozen --epochs 50 --experiment-name final_baseline/b2_frozen_deep3_e50                    # Baseline B2
python -m src.train --fine-tune-mode lora --lr-backbone 5e-4 --epochs 50 --experiment-name final_LoRA_method/lora_lr5e-4_rep_deep3_e50   # fine-tuned
```

Metrics are written to `outputs/<experiment>/metrics.jsonl` and checkpoints to `checkpoints/<experiment>/`. Both use the three-layer decoder set in `configs/config.yaml`; add `--seed 1` and `--seed 2` for the other two seeds. Run `python -m src.train --help` for all overrides.

Baseline B1 (random forest) and the reference predictors (train-set mean, OLS on the six band means, and the fixed Liang 2001 narrow-to-broadband formula). This needs no GPU and takes a few minutes on a laptop:
```bash
python -m src.train_rf            # add --tune to pick min_samples_leaf/max_features on val; --n-estimators 200 if memory is tight
```

To compare whether preserving seasonal information helps a random forest, run both variants with the same settings:
```bash
python -m src.train_rf --n-estimators 100 --n-jobs 4
python -m src.train_rf --seasonal --n-estimators 100 --n-jobs 4
```
The seasonal forest extracts band means, standard deviations, NDVI, SAVI, and EVI for each of the four seasons and includes chip latitude and longitude once (62 features). It writes to `outputs/b1_rf_seasonal/` and is included in the report when its predictions are available. The 10% RMSE criterion still uses the original B1.

Evaluate on the spatial test split, then make the exploratory occlusion maps. Both run on CPU, Apple-silicon GPU (`--device mps`) or CUDA:
```bash
python -m src.evaluate all        # Prithvi predictions (cached per model) + metrics, CIs, tests, figures
python -m src.interpret           # 1 chip per NDVI quartile, 32px patches; --patch-px 56 is faster
```
Results go to `outputs/evaluation/` (`summary.md` with the result tables and the hypothesis verdict, CSVs, `figures/`) and `outputs/interpret/`.

`data/` and `outputs/` are not tracked in git; to skip the data build, copy `data/` into the repo root from someone who has it. All trained checkpoints are in `checkpoints/` (B2 in `checkpoints/final_baseline/`, the fine-tuned model in `checkpoints/final_LoRA_method/`). They hold only the trained decoder and LoRA weights, so the Prithvi weights above are still needed.

## Experiments
The first LoRA run (`prithvi_lora`: one-layer decoder, adapter learning rate 5e-5, 30 epochs) was no better than its frozen counterpart, so follow-up runs raised the adapter learning rate to 5e-4 and tried decoder changes: replicate padding, a deeper conv head, block-averaged reflectances fed to the head, and a UNet decoder. The three-layer head was kept.

* **B2** (`checkpoints/final_baseline/`): frozen backbone, three-layer conv head, replicate padding, 50 epochs, seeds 42, 1, 2.
* **Fine-tuned** (`checkpoints/final_LoRA_method/`): the same head, padding, epochs and seeds, plus LoRA adapters at learning rate 5e-4.

The two differ only in the adapters. `configs/experiments.yaml` lists every run, with B2 as `ensemble.frozen_group` and the fine-tuned model as `ensemble.seed_group`. Each checkpoint stores its own settings, so the earlier one-layer checkpoints still load.

```bash
bash scripts/run_head_experiments.sh                               # the exact training command for every run
python -m src.evaluate all --config configs/experiments.yaml       # per-run metrics -> outputs/evaluation_experiments/
python -m src.ensemble all --config configs/experiments.yaml       # predictions, test-time augmentation, ensembles -> outputs/ensemble/
python scripts/make_report_figures.py                              # report tables and figures -> figures/final/
python scripts/fig_gain_vs_patchiness.py                           # gain vs within-cell NDVI patchiness
python scripts/fig_tuned_gain_vs_brightness.py                     # fine-tuned vs B2 by brightness
```
The last three need the predictions from `src.ensemble`. Decoder options are flags of `src.train` (`python -m src.train --help`).

## Results
The dataset has 1,480 chips for 2022 and 2023, from 1,400 randomly sampled grid positions plus three hand-picked test sites, after the land-cover, cloud, and albedo-quality filters. They are split 1,063 train / 228 val / 189 test across 201 spatial cells.

Test-split results (35,290 good cells; 95% cluster-bootstrap intervals). B2 and the fine-tuned model use the same three-layer decoder, 50 epochs, and three seeds (42, 1, 2); their rows are the mean over seeds.

| Model | RMSE | R² | RMSE reduction vs B1 | RMSE reduction vs B2 |
|---|---|---|---|---|
| B1 random forest | 0.0129 [0.0116, 0.0143] | 0.950 | | |
| Seasonal random forest | 0.0123 [0.0111, 0.0136] | 0.954 | 4.7% [1.6, 8.0] | |
| B2 frozen Prithvi | 0.0073 [0.0065, 0.0083] | 0.984 | 43.2% [37.5, 49.2] | |
| Fine-tuned Prithvi (LoRA) | 0.0071 [0.0063, 0.0079] | 0.985 | 44.9% [39.7, 50.9] | 3.0% [0.9, 5.1] |

* The fine-tuned model reduces RMSE by 44.9% over B1, so the 10% criterion is met.
* Its gain over the matched frozen baseline is 3.0%, with an interval that excludes zero. The two differ only in the LoRA adapters.
* The original runs (one-layer decoder, 30 epochs: `b2_frozen`, `prithvi_lora`) are kept for reference; that LoRA run was no better than its frozen counterpart.

Checkpoints: `checkpoints/final_baseline/` (B2, three seeds) and `checkpoints/final_LoRA_method/` (fine-tuned, three seeds). The report's tables and figures are in `figures/final/` and are rebuilt with `python scripts/make_report_figures.py` after `python -m src.ensemble predict`.
