# Desert Vegetation Impact on Surface Albedo

A spatiotemporal Earth Observation study investigating whether fine-tuning a 30m geospatial foundation model (**Prithvi-EO-2.0**) on multi-temporal multispectral imagery improves estimation of Black-Sky surface albedo across the Mojave Desert.

## Research Question
Can fine-tuning a geospatial foundation model (`Prithvi-EO-2.0`) using multi-temporal 30m satellite surface reflectance data improve the model's ability to identify desert vegetation patterns (e.g., shrub encroachment, sparse canopies) that influence surface albedo in coarse-resolution satellite observations (`MODIS MCD43A3`)?

## Hypothesis
There exists a knowledge gap in how vegetation structure and sparse canopy distribution impact surface albedo in desert ecosystems, which matters because desert vegetation is typically much darker than highly reflective bare soil, meaning that shrub encroachment or degradation drastically alters land-surface climate feedbacks in ways coarse models average out. We expect that fine-tuning a multi-temporal 30m geospatial foundation model (Prithvi-EO-2.0) on Harmonized Landsat Sentinel-2 (HLS) imagery to predict 500m MODIS Black-Sky Albedo will outperform traditional spectral-index baselines, because Prithvi's 3D spatiotemporal self-attention captures the fine-scale texture, shadow-casting, and spatial contrast of sparse desert vegetation that pixel-averaged reflectance indices miss. We will test this by evaluating spatially held-out chips in the Mojave Desert against MODIS MCD43A3 Black-Sky Albedo, and conclude we were wrong if the fine-tuned model fails to reduce root-mean-square error (RMSE) by at least 10% over a Random Forest baseline trained on summary spectral indices, or if spatial attribution maps show no coherent alignment with physical shrub/vegetation boundaries.

## Data Architecture
To respect the spatial resolution and spectral pretraining distribution of `Prithvi-EO-2.0`, inputs and targets are paired across scales using Microsoft Planetary Computer STAC:

1. **Model Inputs ($X$) — Harmonized Landsat Sentinel-2 (`HLS V2`, 30m):**
   * **Spectral Bands (6 bands in exact pretraining order):** Blue (`B02`), Green (`B03`), Red (`B04`), Narrow NIR (`B8A`), SWIR1 (`B11`), SWIR2 (`B12`) in surface reflectance.
   * **Temporal Dimension:** $T = 4$ seasonal composites to capture phenology and soil moisture variations.
   * **Patch Geometry:** `224 × 224` pixels at 30m (`6.72 km × 6.72 km` footprint).
2. **Supervision Targets ($Y$) — `MODIS/061/MCD43A3` & `MCD43A2` (500m Daily 16-Day BRDF/Albedo):**
   * **Target Variables:** Shortwave broadband Black-Sky Albedo (`Albedo_BSA_shortwave`).
   * **Quality Masks:** Filtered using `BRDF_Albedo_Band_Mandatory_Quality_shortwave` from `MCD43A2`.
   * **Spatial Alignment:** Each `224 × 224` 30m HLS chip maps onto a co-registered `14 × 14` grid of ~480m/500m albedo pixels.
3. **Study Area & Stratification:**
   * **Region:** Mojave Desert bounding box (`-118.0, 33.7, -114.0, 37.0`). Chips with more than 5% built-up, cropland, or permanent-water cover per `ESA WorldCover` are excluded; WorldCover is used only for this filter.
   * **Vegetation Fraction Proxy:** Mean chip NDVI from the HLS composites, used only for post-hoc error stratification (sparse vs. denser shrubland).
   * **Spatial Splits:** Chips are grouped into `0.25°` cells (~25 km) and whole cells are assigned to train/val/test (70/15/15), so no test chip neighbours a training chip.

## Repository Structure
* `configs/config.yaml`: Central configuration for the Mojave bounding box, land-cover filter, temporal windows, splits, model hyperparameters, and training settings.
* `src/data_pipeline.py`: STAC-based extraction (Microsoft Planetary Computer), cloud/BRDF filtering, and co-registration for HLS V2 and MODIS MCD43A3/A2, WorldCover-based chip filtering; writes chips and the manifest.
* `src/dataset.py`: PyTorch Dataset for the 4D spatiotemporal chips, cell-based spatial splitting, and tabular features for the random forest.
* `src/models.py`: Prithvi-EO-2.0 backbone wrapper (TerraTorch) with frozen or LoRA fine-tuning, spatial aggregation decoder, and the random forest baseline.
* `src/train.py`: Training loop with quality-masked pixel loss and differential learning rates.
* `src/evaluate.py`: Evaluation suite for Black-Sky albedo accuracy, NDVI-stratified errors, and bootstrap significance tests.
* `src/interpret.py`: Spatial attribution (patch occlusion / Grad-CAM) linking 30m desert vegetation texture to 500m albedo anomalies.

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
Train on real chips once `data/chips/manifest.parquet` exists (format in `src/dataset.py`):
```bash
python -m src.train --fine-tune-mode frozen --experiment-name b2_frozen   # Baseline B2
python -m src.train --fine-tune-mode lora   --experiment-name prithvi_lora  # fine-tuned
```

Metrics are written to `outputs/<experiment>/metrics.jsonl` and checkpoints to `checkpoints/<experiment>/`. Run `python -m src.train --help` for all overrides.
