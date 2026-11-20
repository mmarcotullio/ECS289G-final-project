# ==============================================================================
# Spatial Block Splitting & PyTorch Spatiotemporal Dataset
# ==============================================================================
# 1. Spatial Splitting (create_splits):
#    - Assign chips to 50 km spatial blocks.
#    - Partition blocks into train, val, and test, enforcing a 5 km buffer to prevent leakage.
#
# 2. AlbedoChipDataset(torch.utils.data.Dataset):
#    - Load multi-temporal HLS inputs (6, T, 224, 224), normalized via Prithvi stats.
#    - Load target 14x14 Black-Sky albedo tensor, quality mask, SW_down, K_alpha, and land-cover.
#    - Apply synchronized spatial augmentations during training.
#
# 3. TabularFeatureExtractor (for Baseline B1, Random Forest):
#    - Extract 16x16-block summary statistics (per-band means and standard deviations), vegetation indices
#      (NDVI, SAVI, EVI), and lat/lon to feed the Random Forest.
