# ==============================================================================
# Geospatial Data Ingestion & Co-Registration via Microsoft Planetary Computer
# ==============================================================================
# This module uses pystac-client and planetary-computer to extract and align data:
#
# 1. Sample Grid Generation:
#    - Generate a regular grid of 6.72 km x 6.72 km chip bounding boxes across the US desert bbox.
#
# 2. HLS V2 Surface Reflectance Extraction (30m):
#    - Query the MPC STAC catalog for Harmonized Landsat Sentinel-2.
#    - Apply cloud/shadow masking.
#    - Compute median composites for the 6 required bands: [Blue, Green, Red, Narrow NIR, SWIR1, SWIR2].
#    - Export as (6, T=4, 224, 224) tensors with metadata.
#
# 3. MODIS MCD43A3 & MCD43A2 Target Alignment:
#    - Query MPC STAC for MODIS MCD43A3 (Albedo_BSA_shortwave) and MCD43A2 (Quality mask).
#    - Reproject and resample onto the 14x14 (480m) target grid aligned with each HLS chip.
#    - Store binary quality mask (1 = good BRDF inversion, 0 = poor/missing).
#
# 4. Ancillary Radiative & Land-Cover Layers:
#    - Extract ERA5 downward shortwave radiation (SW_down, surface_solar_radiation_downwards) via MPC STAC,
#      averaged over each seasonal window and sampled per chip.
#    - Load the published ERA5-based surface-albedo radiative kernel (K_alpha) from config.data.radiative_kernel_path
#      and sample it onto each chip (monthly climatology matched to the seasonal windows).
#    - Extract ESA WorldCover / NLCD masks to identify bare-soil vs. shrubland pixels, used to compute the
#      bare-soil spatial contrast reference (alpha_ref, see PLAN.md 1.2) and for vegetation-fraction stratification.
#
# 5. Output Manifest:
#    - Write a master parquet index recording chip_id, paths, and vegetation fraction.
