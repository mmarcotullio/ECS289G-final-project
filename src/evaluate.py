# ==============================================================================
# Evaluation & Hypothesis Testing
# ==============================================================================
# 1. Black-Sky Albedo Metrics:
#    - RMSE, MAE, MBE, and R^2 against high-quality MCD43A3 BSA retrievals.
#
# 2. Derived Radiative Forcing (Delta-RF) Evaluation:
#    - Compute forcing: Delta_RF = - SW_down * K_alpha * (alpha - alpha_bare_soil_reference)
#      (SW_down from ERA5, K_alpha from the ERA5-based radiative kernel, both loaded per chip by the dataset).
#    - Report Delta-RF RMSE and MAE across test tiles.
#
# 3. Vegetation Density Stratification:
#    - Stratify errors by sub-pixel vegetation fraction to evaluate performance in highly sparse vs. dense shrub patches.
#
# 4. Statistical Significance:
#    - Block-bootstrapped 95% confidence intervals and paired Wilcoxon signed-rank tests against both baselines (B1 Random Forest, B2 frozen Prithvi).
