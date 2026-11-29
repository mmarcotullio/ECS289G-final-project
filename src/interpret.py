# ==============================================================================
# Exploratory Spatial Attribution
# ==============================================================================
# 1. Patch Occlusion:
#    - Mask small regions of the input and record the change in predicted albedo, for both
#      B2 (frozen) and the fine-tuned model.
#
# 2. Comparison with Vegetation:
#    - Compare occlusion maps against 30m NDVI from the same chips.
#    - Supporting figures only; the hypothesis is tested on accuracy in src/evaluate.py.
