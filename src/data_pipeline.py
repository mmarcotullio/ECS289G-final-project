# ==============================================================================
# Geospatial Data Ingestion & Co-Registration via Microsoft Planetary Computer
# ==============================================================================
# This module uses pystac-client and planetary-computer to extract and align data:
#
# 1. Sample Grid Generation:
#    - Generate a regular grid of 6.72 km x 6.72 km chip bounding boxes across the Mojave bbox
#      (config.region_and_time.study_area_bbox).
#    - Land-cover filter: read the ESA WorldCover window for each chip (MPC collection "esa-worldcover") and skip
#      the chip if built-up, cropland or permanent-water classes (config.data.landcover_filter.excluded_classes)
#      exceed max_excluded_fraction. WorldCover is used for nothing else.
#
# 2. HLS V2 Surface Reflectance Extraction (30m):
#    - Query the MPC STAC catalog for Harmonized Landsat Sentinel-2.
#    - Apply Fmask cloud/shadow masking.
#    - Compute median composites per seasonal window for the 6 bands: [Blue, Green, Red, Narrow NIR, SWIR1, SWIR2].
#    - Export as (6, T=4, 224, 224) tensors with temporal and location coordinates.
#
# 3. MODIS MCD43A3 & MCD43A2 Target Alignment:
#    - Query MPC STAC for MODIS MCD43A3 (Albedo_BSA_shortwave) and MCD43A2 (Quality mask).
#    - Reproject and resample onto the 14x14 (480m) target grid aligned with each HLS chip.
#    - Store binary quality mask (1 = good BRDF inversion, 0 = poor/missing); drop chips below
#      config.data.min_valid_quality_fraction.
#
# 4. Output Manifest:
#    - Compute mean chip NDVI from the composites (vegetation proxy for stratification).
#    - Write manifest.parquet with chip_id, path, lat, lon, ndvi_mean; then run dataset.create_splits.
