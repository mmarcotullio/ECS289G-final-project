# Desert Vegetation Impact on Albedo-Driven Radiative Forcing

A spatiotemporal Earth Observation study investigating whether fine-tuning a 30m geospatial foundation model (**Prithvi-EO-2.0**) on multi-temporal multispectral imagery improves estimation of Black-Sky surface albedo and shortwave radiative forcing across US desert landscapes.

## Research Question
Can fine-tuning a geospatial foundation model (`Prithvi-EO-2.0`) using multi-temporal 30m satellite surface reflectance data improve the model's ability to identify desert vegetation patterns (e.g., shrub encroachment, sparse canopies) that influence albedo-driven radiative forcing in coarse-resolution satellite observations (`MODIS MCD43A3`)?

## Hypothesis
There exists a knowledge gap in how vegetation structure and sparse canopy distribution impact surface albedo and radiative forcing in desert ecosystems, which matters because desert vegetation is typically much darker than highly reflective bare soil, meaning that shrub encroachment or degradation drastically alters land-surface climate feedbacks in ways coarse models average out. We expect that fine-tuning a multi-temporal 30m geospatial foundation model (Prithvi-EO-2.0) on Harmonized Landsat Sentinel-2 (HLS) imagery to predict 500m MODIS Black-Sky Albedo will outperform traditional spectral-index baselines, because Prithvi's 3D spatiotemporal self-attention captures the fine-scale texture, shadow-casting, and spatial contrast of sparse desert vegetation that pixel-averaged reflectance indices miss. We will test this by evaluating out-of-region spatial holdout tiles in the US Southwest against MODIS MCD43A3 Black-Sky Albedo and TOA radiative forcing targets (contrasted against local bare-soil baselines), and conclude we were wrong if the fine-tuned model fails to reduce root-mean-square error (RMSE) by at least 10% over a Random Forest baseline trained on summary spectral indices, or if spatial attribution maps show no coherent alignment with physical shrub/vegetation boundaries.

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
3. **Radiative Forcing & Stratification Ancillary Data:**
   * **Incoming Solar Radiation ($SW_{\downarrow}$):** `ERA5` (`surface_solar_radiation_downwards`, Microsoft Planetary Computer) paired with an ERA5-based surface-albedo radiative kernel ($K_{\alpha}$) to convert albedo perturbations ($\Delta\alpha$) into TOA radiative forcing ($\Delta RF$, $\text{W/m}^2$).
   * **Land Cover & Structure Reference:** `ESA WorldCover` / `NLCD` (bare soil vs. shrubland/grassland) used strictly for spatial baseline contrasts and post-hoc error stratification.

## Repository Structure
* `configs/config.yaml`: Central configuration for the US desert bounding box, temporal windows, model hyperparameters, and training settings.
* `src/data_pipeline.py`: STAC-based extraction (Microsoft Planetary Computer), cloud/BRDF filtering, and co-registration for HLS V2, MODIS, ERA5, the radiative kernel, and reference land cover.
* `src/dataset.py`: PyTorch Dataset and spatial-block DataLoaders handling 4D spatiotemporal tensors and multi-scale grids.
* `src/models.py`: Prithvi-EO-2.0 backbone wrapper (TerraTorch) with LoRA/full fine-tuning, spatial pooling decoder, and baseline model definitions.
* `src/train.py`: Training loop with quality-masked pixel loss and differential learning rates.
* `src/evaluate.py`: Evaluation suite for Black-Sky albedo accuracy, bare-soil-relative radiative forcing error, and spatial generalization.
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
