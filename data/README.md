# Data

Everything here except this file is gitignored; build it with `python -m src.data_pipeline` or copy it from the shared drive.

* `raw/modis/*.hdf`: MCD43A3 albedo granules (tile h08v05, one per season midpoint for 2022 and 2023); the source of the albedo targets.
* `chips/grid.parquet`: the 2,956 candidate chip positions over the Mojave box; tells the `hls` stage where to pull imagery.
* `chips/hls/*.npz`: seasonal HLS composites per position and year, before targets are attached; kept so the `modis` stage can be rerun without re-downloading imagery.
* `chips/*.npz`: the final chips (HLS input, 14x14 albedo target, quality mask, coordinates); what the models train and evaluate on.
* `chips/manifest.parquet`: index of the final chips with location, NDVI, and train/val/test split; what the dataset loader reads.
