# Project Plan

## 1. Methodology

### 1.1 Problem Formulation
We formulate the task as **cross-scale spatiotemporal regression**: given a multi-temporal stack of 30m 6-band HLS surface reflectance imagery $X \in \mathbb{R}^{6 \times T \times 224 \times 224}$, predict the co-registered 500m shortwave Black-Sky Albedo grid $Y \in \mathbb{R}^{14 \times 14}$ (where each target cell aggregates a $16 \times 16$ block of 30m pixels).

### 1.2 Model Architecture & Fine-Tuning Strategy
* **Backbone:** `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL` with pretrained weights.
* **Spatial Aggregation Decoder:** Token embeddings from the ViT encoder are reshaped to spatial feature maps and passed through a convolutional neck + adaptive average pooling to output the $14 \times 14$ albedo grid.
* **Fine-Tuning Regime:** LoRA adaptation on the top four transformer blocks paired with a full-LR decoder head, trained with a **quality-masked Huber loss**.

---

## 2. Baselines

1. **B1 — Tabular Random Forest on Summary Spectral Indices:**
   * Trained on $16 \times 16$-pixel aggregated band means, standard deviations (texture proxy for sparse canopies), and indices (`NDVI`, `SAVI`, `EVI`) plus lat/lon.
   * This is the reference baseline for the hypothesis falsification criterion: fine-tuned Prithvi-EO-2.0 must reduce RMSE by at least 10% over this model.
2. **B2 — Frozen Prithvi-EO-2.0 + Linear/Conv Probe:**
   * Same `PrithviAlbedoRegressor` architecture as the fine-tuned model with the backbone frozen; only the $14 \times 14$ regression head is trained.
   * Isolates the contribution of backbone adaptation versus pretrained features alone.

---

## 3. Evaluation Plan

1. **Data Partitioning (Spatial Holdout):**
   * Group chips into `0.25°` cells (~25 km) over the Mojave bounding box and assign whole cells to Train 70% / Val 15% / Test 15%. Chips are non-overlapping, so no test chip shares a cell with a training chip.
2. **Core Quantitative Metrics:**
   * **Black-Sky Albedo:** RMSE, MAE, Mean Bias Error (MBE), and $R^2$ against high-quality `MCD43A3` retrievals.
3. **Vegetation Stratification:**
   * Stratify errors across quartiles of mean chip NDVI (from the HLS composites) to test performance in highly sparse vs. denser shrubland.
4. **Statistical Significance & Uncertainty:**
   * Cell-bootstrapped 95% confidence intervals and paired Wilcoxon signed-rank tests.
5. **Physical Interpretability:**
   * Spatial attribution mapping to verify that high-attribution areas align with physical vegetation structures (shrubs, woody encroachment boundaries) rather than bare soil artifacts.

---

## 4. Steps

* **Environment & Data Pipeline (`src/data_pipeline.py`)**
  * Set up Microsoft Planetary Computer STAC access (`pystac-client`, `planetary-computer`) for HLS and WorldCover, and NASA Earthdata access (`earthaccess`) for MCD43A3.
  * Extract, cloud-mask, co-register, and save `224 × 224` HLS chips and `14 × 14` `MCD43A3` BSA grids across the Mojave bounding box, skipping chips with >5% built-up, cropland, water or tree cover per ESA WorldCover.
  * Record mean chip NDVI in the manifest for stratification.
* **Dataset, Spatial Splits & Baselines (`src/dataset.py`, `src/models.py`)**
  * Implement `0.25°` cell-based spatial splitting and PyTorch DataLoaders.
  * Train and evaluate **B1 (Random Forest on spectral indices)**.
* **Prithvi-EO-2.0 Integration & Fine-Tuning (`src/models.py`, `src/train.py`)**
  * Load `Prithvi-EO-2.0-300M-TL`, attach the spatial aggregation decoder.
  * Train **B2 (frozen Prithvi probe)** and **fine-tuned Prithvi-EO-2.0 (LoRA)**.
* **Comprehensive Evaluation (`src/evaluate.py`)**
  * Run evaluation on the spatial test set, stratifying by mean chip NDVI.
* **Pattern Attribution & Error Analysis (`src/interpret.py`)**
  * Generate spatial attribution maps focusing on sparse vegetation textures.
* **Synthesis & Reporting**
  * Compile results and explicitly evaluate against the hypothesis falsification criteria.
