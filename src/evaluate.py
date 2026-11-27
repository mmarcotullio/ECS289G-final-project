# ==============================================================================
# Evaluation & Hypothesis Testing
# ==============================================================================
# 1. Black-Sky Albedo Metrics:
#    - RMSE, MAE, MBE, and R^2 against high-quality MCD43A3 BSA retrievals on the test split.
#
# 2. Vegetation Stratification:
#    - Stratify errors by quartiles of mean chip NDVI (manifest.ndvi_mean) to compare performance in
#      highly sparse vs. denser shrubland.
#
# 3. Statistical Significance:
#    - Cell-bootstrapped 95% confidence intervals and paired Wilcoxon signed-rank tests of the
#      fine-tuned model against B1 (Random Forest) and B2 (frozen Prithvi).
#    - Report whether the >= 10% RMSE reduction over B1 (config.evaluation.target_rmse_improvement_pct) is met.
