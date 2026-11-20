# Project Plan

## 1. Methodology

### 1.1 Problem Formulation
We formulate the task as **cross-scale spatiotemporal regression**: given a multi-temporal stack of 30m 6-band HLS surface reflectance imagery $X \in \mathbb{R}^{6 \times T \times 224 \times 224}$, predict the co-registered 500m shortwave Black-Sky Albedo grid $Y \in \mathbb{R}^{14 \times 14}$ (where each target cell aggregates a $16 \times 16$ block of 30m pixels).

### 1.2 Radiative Forcing Derivation ($\Delta RF$)
Predicted Black-Sky Albedo $\hat{\alpha}$ is converted to local albedo-driven shortwave radiative forcing at the top of the atmosphere ($\Delta RF_{\text{TOA}}$, in $\text{W/m}^2$) via:
$$\Delta RF_{\text{TOA}} = - SW_{\downarrow} \cdot K_{\alpha} \cdot (\alpha - \alpha_{\text{ref}})$$
where:
* $SW_{\downarrow}$ is downward surface shortwave solar flux ($\text{W/m}^2$) from ERA5 (Microsoft Planetary Computer).
* $K_{\alpha}$ is the local surface-albedo radiative kernel (TOA flux change per unit albedo change, normalized by $SW_{\downarrow}$), sampled per chip from a published ERA5-based radiative kernel dataset.
* $\alpha_{\text{ref}}$ is the **Spatial Contrast Reference**: The mean Black-Sky albedo of local bare-soil/non-vegetated reference pixels within the same spatial block, isolating the specific radiative forcing driven by desert vegetation structure and shadowing.

### 1.3 Model Architecture & Fine-Tuning Strategy
* **Backbone:** `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL` with pretrained weights.
* **Spatial Aggregation Decoder:** Token embeddings from the ViT encoder are reshaped to spatial feature maps and passed through a convolutional neck + adaptive average pooling to output the $14 \times 14$ albedo grid.
* **Fine-Tuning Regime:** LoRA adaptation (or full block unfreezing if VRAM permits) on the top transformer blocks paired with a full-LR decoder head, trained with a **quality-masked Huber / MSE loss**.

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

1. **Data Partitioning (Zero Spatial Leakage):**
   * Divide the US desert study region into non-overlapping `50 km × 50 km` spatial blocks (Train 70%, Val 15%, Test 15%) with a `5 km` buffer zone discarded.
2. **Core Quantitative Metrics (Albedo & Radiative Forcing):**
   * **Black-Sky Albedo:** RMSE, MAE, Mean Bias Error (MBE), and $R^2$ against high-quality `MCD43A3` retrievals.
   * **Radiative Forcing ($\Delta RF$):** RMSE ($\text{W/m}^2$) and MAE ($\text{W/m}^2$) of derived $\Delta RF_{\text{TOA}}$ relative to bare soil.
3. **Regime & Ecological Stratification:**
   * **Vegetation Cover Fraction:** Stratify errors across sub-pixel vegetation fraction quartiles (using ESA WorldCover / NLCD) to test performance in highly sparse vs. dense shrubland areas.
4. **Statistical Significance & Uncertainty:**
   * Block-bootstrapped 95% confidence intervals and paired Wilcoxon signed-rank tests.
5. **Physical Interpretability:**
   * Spatial attribution mapping to verify that high-attribution areas align with physical vegetation structures (shrubs, woody encroachment boundaries) rather than bare soil artifacts.

---

## 4. Steps

* **Environment & Data Pipeline (`src/data_pipeline.py`)**
  * Set up Microsoft Planetary Computer STAC access (`pystac-client`, `planetary-computer`).
  * Extract, cloud-mask, co-register, and save `224 × 224` HLS chips and `14 × 14` `MCD43A3` BSA grids across the US Southwest bounding box.
  * Sample ERA5 $SW_{\downarrow}$ and the ERA5-based radiative kernel $K_{\alpha}$ onto each chip.
* **Dataset, Spatial Splits & Baselines (`src/dataset.py`, `src/models.py`)**
  * Implement `50 km` spatial block splitting and PyTorch DataLoaders.
  * Train and evaluate **B1 (Random Forest on spectral indices)**.
* **Prithvi-EO-2.0 Integration & Fine-Tuning (`src/models.py`, `src/train.py`)**
  * Load `Prithvi-EO-2.0-300M-TL`, attach the spatial aggregation decoder.
  * Train **B2 (frozen Prithvi probe)** and **fine-tuned Prithvi-EO-2.0** (LoRA or full unfreezing).
* **Comprehensive Evaluation (`src/evaluate.py`)**
  * Run evaluation on the spatial test set, stratifying by vegetation density.
* **Pattern Attribution & Error Analysis (`src/interpret.py`)**
  * Generate spatial attribution maps focusing on sparse vegetation textures.
* **Synthesis & Reporting**
  * Compile results and explicitly evaluate against the hypothesis falsification criteria.
