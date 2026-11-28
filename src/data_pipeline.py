"""Chip extraction: HLS v2 inputs (Planetary Computer), ESA WorldCover filter, MCD43A3 albedo targets (LP DAAC).

Stages (run in order):
    python -m src.data_pipeline grid                      # chip grid over the Mojave bbox -> data/chips/grid.parquet
    python -m src.data_pipeline hls [--limit N | --sites] [--parallel P]  # WorldCover filter + HLS composites -> data/chips/hls/
    python -m src.data_pipeline modis                     # download MCD43A3, sample 14x14 targets -> data/chips/*.npz
    python -m src.data_pipeline manifest                  # manifest.parquet with NDVI and spatial splits

The modis stage needs a NASA Earthdata login (https://urs.earthdata.nasa.gov), either in ~/.netrc
(machine urs.earthdata.nasa.gov login USER password PASS) or as EARTHDATA_USERNAME / EARTHDATA_PASSWORD.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from pyproj import Transformer
from rasterio.windows import from_bounds

logger = logging.getLogger("pipeline")

MPC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
S30_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]
L30_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07"]
HLS_NODATA = -9999
WC_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]  # ESA WorldCover codes; 10 tree, 40 crop, 50 built-up, 80 water
FMASK_BAD_BITS = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)  # cirrus, cloud, adjacent, shadow, snow

# MODIS sinusoidal grid: 10-degree tiles of 2400 x 2400 pixels (~463 m), counted from the upper-left corner.
MODIS_SINU = "+proj=sinu +R=6371007.181 +nadgrids=@null +wktext"
MODIS_TILE_M = 1111950.5197
MODIS_PX_M = MODIS_TILE_M / 2400
MODIS_X0, MODIS_Y0 = -20015109.354, 10007554.677
ALBEDO_SDS = "Albedo_BSA_shortwave"
QA_SDS = "BRDF_Albedo_Band_Mandatory_Quality_shortwave"

# Hand-picked Mojave sites spanning bare playa to denser shrub/Joshua-tree cover (lat, lon).
SITES = {
    "barstow_creosote": (35.00, -116.50),
    "soda_lake_playa": (35.15, -116.10),
    "kelso_dunes": (34.92, -115.75),
    "cima_dome_joshua": (35.30, -115.60),
    "mid_hills_blackbrush": (35.15, -115.35),
    "lanfair_valley": (35.10, -115.10),
}


def load_config(path: str) -> dict:
    """Read the YAML config."""
    with open(path) as f:
        return yaml.safe_load(f)


def _stac():
    """Planetary Computer STAC client; asset hrefs are signed on the fly."""
    import planetary_computer as pc
    import pystac_client

    return pystac_client.Client.open(MPC_STAC, modifier=pc.sign_inplace)


# ----------------------------------------------------------------------------- seasons
def season_ranges(year: int, windows: list[list[str]]) -> list[tuple[dt.date, dt.date]]:
    """Seasonal (start, end) dates for a year; a window whose start month > end month starts the previous year."""
    out = []
    for start, end in windows:
        sm, sd = map(int, start.split("-"))
        em, ed = map(int, end.split("-"))
        sy = year - 1 if sm > em else year
        out.append((dt.date(sy, sm, sd), dt.date(year, em, ed)))
    return out


def midpoint(a: dt.date, b: dt.date) -> dt.date:
    """Middle day of a window; used as the composite date and the MODIS sampling date."""
    return a + (b - a) / 2


# ----------------------------------------------------------------------------- stage: grid
def build_grid(cfg: dict) -> pd.DataFrame:
    """Tile the bbox with non-overlapping chips snapped to the 30 m HLS grid; keep chips whose centre is inside."""
    d, r = cfg["data"], cfg["region_and_time"]
    chip_m = d["chip_size_px"] * 30
    lon0, lat0, lon1, lat1 = r["study_area_bbox"]
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{d['utm_epsg']}", always_xy=True)
    to_ll = Transformer.from_crs(f"EPSG:{d['utm_epsg']}", "EPSG:4326", always_xy=True)
    xs, ys = to_utm.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    x_start = int(np.floor(min(xs) / 30) * 30)
    y_start = int(np.ceil(max(ys) / 30) * 30)
    rows = []
    for i, y0 in enumerate(np.arange(y_start, min(ys), -chip_m)):
        for j, x0 in enumerate(np.arange(x_start, max(xs), chip_m)):
            lon, lat = to_ll.transform(x0 + chip_m / 2, y0 - chip_m / 2)
            if lon0 <= lon <= lon1 and lat0 <= lat <= lat1:
                rows.append({"grid_id": f"r{i:03d}c{j:03d}", "x0": int(x0), "y0": int(y0), "lat": lat, "lon": lon})
    grid = pd.DataFrame(rows)
    out = Path(d["chips_dir"]) / "grid.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.to_parquet(out, index=False)
    logger.info("grid: %d chip positions -> %s", len(grid), out)
    return grid


def chip_bounds(row, chip_m: int):
    """(left, bottom, right, top) in UTM metres; (x0, y0) is the chip's upper-left corner."""
    return (row.x0, row.y0 - chip_m, row.x0 + chip_m, row.y0)


def chip_lonlat_bbox(row, chip_m: int, utm_epsg: int):
    """Lon/lat box enclosing the chip, for STAC searches."""
    to_ll = Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)
    x0, y0, x1, y1 = chip_bounds(row, chip_m)
    lons, lats = to_ll.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    return [min(lons), min(lats), max(lons), max(lats)]


# ----------------------------------------------------------------------------- stage: hls
def worldcover_fractions(cat, bbox_ll) -> np.ndarray:
    """Fraction of the chip footprint in each WorldCover class (order of WC_CLASSES)."""
    items = [i for i in cat.search(collections=["esa-worldcover"], bbox=bbox_ll).items() if "2021" in i.id]
    counts = np.zeros(len(WC_CLASSES))
    for it in items:
        with rasterio.open(it.assets["map"].href) as ds:
            win = from_bounds(*bbox_ll, transform=ds.transform)
            arr = ds.read(1, window=win, boundless=True, fill_value=0)
        counts += [(arr == c).sum() for c in WC_CLASSES]
    return counts / counts.sum() if counts.sum() else np.full(len(WC_CLASSES), np.nan)


def excluded_fraction(fracs: np.ndarray, excluded: list[int]) -> float:
    """Combined share of the excluded classes; a chip with no WorldCover data counts as fully excluded."""
    if not np.isfinite(fracs).all():
        return 1.0
    return float(sum(fracs[WC_CLASSES.index(c)] for c in excluded))


def _read_item(item, bounds, chip_px: int):
    """One HLS scene cropped to the chip, in Prithvi band order, with Fmask-flagged pixels set to NaN."""
    bands = S30_BANDS if ".S30." in item.id else L30_BANDS
    out = np.full((6, chip_px, chip_px), np.nan, dtype=np.float32)
    with rasterio.open(item.assets["Fmask"].href) as ds:
        win = from_bounds(*bounds, transform=ds.transform)
        fmask = ds.read(1, window=win, boundless=True, fill_value=255, out_shape=(chip_px, chip_px))
    good = (fmask != 255) & ((fmask & FMASK_BAD_BITS) == 0)
    if good.mean() < 0.05:  # scene barely covers the chip, or is almost all cloud
        return None
    for b, name in enumerate(bands):
        with rasterio.open(item.assets[name].href) as ds:
            win = from_bounds(*bounds, transform=ds.transform)
            arr = ds.read(1, window=win, boundless=True, fill_value=HLS_NODATA, out_shape=(chip_px, chip_px))
        ok = good & (arr != HLS_NODATA)
        out[b][ok] = arr[ok]
    return out


def hls_composite(cat, row, season, cfg: dict):
    """Per-pixel median of the least-cloudy scenes in one season. Returns (composite, clear fraction)."""
    d = cfg["data"]
    chip_px = d["chip_size_px"]
    bounds = chip_bounds(row, chip_px * 30)
    bbox_ll = chip_lonlat_bbox(row, chip_px * 30, d["utm_epsg"])
    zone_tag = f"T{d['utm_epsg'] % 100:02d}"  # only tiles in our UTM zone, so every scene is on the same grid
    search = cat.search(
        collections=["hls2-s30", "hls2-l30"], bbox=bbox_ll,
        datetime=f"{season[0].isoformat()}/{season[1].isoformat()}",
        query={"eo:cloud_cover": {"lt": d["hls_max_cloud_cover"]}},
    )
    items = [i for i in search.items() if zone_tag in i.id]
    items.sort(key=lambda i: i.properties.get("eo:cloud_cover", 100))
    items = items[: d["hls_max_items_per_season"]]
    if not items:
        return None, 0.0
    with ThreadPoolExecutor(max_workers=d.get("hls_workers", 6)) as ex:
        stacks = [s for s in ex.map(lambda it: _read_item(it, bounds, chip_px), items) if s is not None]
    if not stacks:
        return None, 0.0
    stack = np.stack(stacks)  # (n, 6, H, W)
    with np.errstate(all="ignore"):
        comp = np.nanmedian(stack, axis=0)
    clear = float(np.isfinite(comp[0]).mean())
    for b in range(6):  # fill small gaps with the band mean so the tensor is dense
        band = comp[b]
        band[~np.isfinite(band)] = np.nanmean(band) if np.isfinite(band).any() else 0.0
    return comp, clear


def select_positions(cfg: dict, grid: pd.DataFrame, limit: int | None, sites: bool) -> pd.DataFrame:
    """Positions to process: the named sites, a random subset, or the whole grid."""
    d, chip_m = cfg["data"], cfg["data"]["chip_size_px"] * 30
    if sites:
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{d['utm_epsg']}", always_xy=True)
        rows = []
        for name, (lat, lon) in SITES.items():
            x, y = to_utm.transform(lon, lat)
            hit = grid[(grid.x0 <= x) & (x < grid.x0 + chip_m) & (grid.y0 - chip_m <= y) & (y < grid.y0)]
            if len(hit):
                rows.append(hit.iloc[0])
                logger.info("site %s -> %s", name, hit.iloc[0].grid_id)
        return pd.DataFrame(rows)
    if limit:  # seeded, so a larger --limit extends a smaller one instead of redrawing it
        return grid.sample(n=min(limit, len(grid)), random_state=cfg["project"]["random_seed"])
    return grid


def process_position(row, cfg: dict, overwrite: bool) -> str:
    """WorldCover filter + seasonal HLS composites for one grid position (all years). Returns a status string."""
    d, r = cfg["data"], cfg["region_and_time"]
    out_dir = Path(d["chips_dir"]) / "hls"
    lc, chip_m = d["landcover_filter"], d["chip_size_px"] * 30
    pending = [y for y in r["years"] if overwrite or not (out_dir / f"{row.grid_id}_{y}.npz").exists()]
    if not pending:
        return f"{row.grid_id}: exists"
    cat = _stac()
    wc = worldcover_fractions(cat, chip_lonlat_bbox(row, chip_m, d["utm_epsg"]))
    frac = excluded_fraction(wc, lc["excluded_classes"])
    if frac > lc["max_excluded_fraction"]:
        return f"{row.grid_id}: skipped, {100 * frac:.1f}% excluded land cover"
    status = []
    for year in pending:
        comps, clears, tcoords = [], [], []
        for s in season_ranges(year, r["seasonal_windows"]):
            comp, clear = hls_composite(cat, row, s, cfg)
            if comp is None or clear < d["min_clear_fraction"]:
                # one cloudy season drops the whole chip-year
                status.append(f"{year} dropped (season {s[0]} clear={clear:.2f})")
                comps = None
                break
            comps.append(comp)
            clears.append(clear)
            mid = midpoint(*s)
            tcoords.append([mid.year, mid.timetuple().tm_yday])
        if comps is None:
            continue
        hls = np.stack(comps, axis=1).astype(np.float32)  # (6, T, H, W)
        red, nir = hls[2].mean(0) / 10000, hls[3].mean(0) / 10000  # four-season mean reflectance
        ndvi_mean = float(np.nanmean((nir - red) / (nir + red + 1e-6)))
        np.savez_compressed(
            out_dir / f"{row.grid_id}_{year}.npz",
            hls=hls, temporal_coords=np.array(tcoords, np.float32),
            location_coords=np.array([row.lat, row.lon], np.float32),
            x0=row.x0, y0=row.y0, clear_fraction=min(clears), ndvi_mean=ndvi_mean, wc_fractions=wc,
        )
        status.append(f"{year} saved (ndvi={ndvi_mean:.3f})")
    return f"{row.grid_id}: " + "; ".join(status)


def run_hls(cfg: dict, grid: pd.DataFrame, limit: int | None, sites: bool, overwrite: bool, parallel: int) -> None:
    """Run process_position over the selected positions, one worker process per position when parallel > 1."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    (Path(cfg["data"]["chips_dir"]) / "hls").mkdir(parents=True, exist_ok=True)
    positions = select_positions(cfg, grid, limit, sites)
    logger.info("hls stage: %d positions, %d parallel", len(positions), parallel)
    rows = [row for _, row in positions.iterrows()]
    if parallel <= 1:
        for row in rows:
            logger.info(process_position(row, cfg, overwrite))
        return
    with ProcessPoolExecutor(max_workers=parallel) as ex:
        futures = [ex.submit(process_position, row, cfg, overwrite) for row in rows]
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                logger.info("[%d/%d] %s", n, len(rows), fut.result())
            except Exception as e:  # keep going on a bad chip
                logger.warning("[%d/%d] failed: %s", n, len(rows), e)


# ----------------------------------------------------------------------------- stage: modis
def modis_dates(cfg: dict) -> list[dt.date]:
    """One date per composite: the midpoint of each seasonal window."""
    r = cfg["region_and_time"]
    return [midpoint(*s) for y in r["years"] for s in season_ranges(y, r["seasonal_windows"])]


def download_modis(cfg: dict) -> dict[dt.date, Path]:
    """Fetch the MCD43A3 granule for each season midpoint, skipping files already on disk."""
    import earthaccess

    d = cfg["data"]
    out_dir = Path(d["modis_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    auth = earthaccess.login(strategy="netrc") if (Path.home() / ".netrc").exists() else earthaccess.login(strategy="environment")
    if not auth.authenticated:
        sys.exit("Earthdata login failed: add credentials to ~/.netrc or EARTHDATA_USERNAME/EARTHDATA_PASSWORD")
    files = {}
    for date in modis_dates(cfg):
        existing = list(out_dir.glob(f"MCD43A3.A{date.year}{date.timetuple().tm_yday:03d}.{d['modis_tile']}.*.hdf"))
        if existing:
            files[date] = existing[0]
            continue
        granules = earthaccess.search_data(
            short_name="MCD43A3", version="061", temporal=(date.isoformat(), date.isoformat()),
            bounding_box=tuple(cfg["region_and_time"]["study_area_bbox"]),
        )
        tag = f"MCD43A3.A{date.year}{date.timetuple().tm_yday:03d}.{d['modis_tile']}."
        granules = [g for g in granules if tag in str(g)]  # a date query matches all 16-day windows; keep the exact day
        if not granules:
            logger.warning("no MCD43A3 granule for %s", date)
            continue
        paths = earthaccess.download(granules[:1], str(out_dir))
        files[date] = Path(paths[0])
        logger.info("downloaded %s", paths[0])
    return files


def read_modis(path: Path):
    """Albedo (0..1, fill -> NaN) and mandatory QA from one granule. pyhdf, since many GDAL builds lack HDF4."""
    from pyhdf.SD import SD, SDC

    sd = SD(str(path), SDC.READ)
    a = sd.select(ALBEDO_SDS)
    albedo = a[:].astype(np.float32)
    attrs = a.attributes()
    fill = attrs.get("_FillValue", 32767)
    albedo[albedo == fill] = np.nan
    albedo *= attrs.get("scale_factor", 0.001)
    qa = sd.select(QA_SDS)[:].astype(np.int16)
    sd.end()
    return albedo, qa


def tile_origin(tile: str):
    """Upper-left corner of a tile such as 'h08v05', in sinusoidal metres."""
    h, v = int(tile[1:3]), int(tile[4:6])
    return MODIS_X0 + h * MODIS_TILE_M, MODIS_Y0 - v * MODIS_TILE_M


def sample_targets(hls_npz: Path, modis: dict[dt.date, tuple], cfg: dict):
    """14x14 target for one chip: nearest MODIS pixel at each cell centre, averaged over the seasons with good QA."""
    d = cfg["data"]
    g, chip_m = d["target_grid_px"], d["chip_size_px"] * 30
    cell = chip_m / g
    z = np.load(hls_npz)
    x0, y0 = float(z["x0"]), float(z["y0"])
    # cell centres in UTM (rows run north to south), then their row/col in the MODIS tile
    cx = x0 + cell / 2 + cell * np.arange(g)
    cy = y0 - cell / 2 - cell * np.arange(g)
    xx, yy = np.meshgrid(cx, cy)
    to_sinu = Transformer.from_crs(f"EPSG:{d['utm_epsg']}", MODIS_SINU, always_xy=True)
    sx, sy = to_sinu.transform(xx.ravel(), yy.ravel())
    ox, oy = tile_origin(d["modis_tile"])
    col = np.clip(((np.asarray(sx) - ox) // MODIS_PX_M).astype(int), 0, 2399)
    row = np.clip(((oy - np.asarray(sy)) // MODIS_PX_M).astype(int), 0, 2399)

    year = int(z["temporal_coords"][-1, 0])
    dates = [date for date in modis if date.year == year]
    vals, goods = [], []
    for date in sorted(dates)[: len(z["temporal_coords"])]:
        albedo, qa = modis[date]
        a, q = albedo[row, col].reshape(g, g), qa[row, col].reshape(g, g)
        good = np.isin(q, d["modis_good_quality_values"]) & np.isfinite(a)
        vals.append(np.where(good, a, np.nan))
        goods.append(good)
    vals, goods = np.stack(vals), np.stack(goods)
    n_good = goods.sum(0)
    with np.errstate(all="ignore"):
        target = np.nanmean(vals, axis=0)
    mask = (n_good >= d["modis_min_good_seasons"]).astype(np.uint8)  # cells below this are left out of the loss
    target = np.where(mask == 1, target, 0.0).astype(np.float32)
    return target, mask


def run_modis(cfg: dict) -> None:
    """Attach albedo targets to every HLS composite and write the final chips.

    The land-cover filter is applied again from the stored class fractions, so changing it in the
    config only needs this stage rerun. Chips that no longer pass are deleted.
    """
    d = cfg["data"]
    files = download_modis(cfg)
    modis = {date: read_modis(p) for date, p in files.items()}
    hls_dir, out_dir = Path(d["chips_dir"]) / "hls", Path(d["chips_dir"])
    lc = d["landcover_filter"]
    kept = dropped = dropped_lc = 0
    for npz in sorted(hls_dir.glob("*.npz")):
        z = np.load(npz)
        if excluded_fraction(z["wc_fractions"], lc["excluded_classes"]) > lc["max_excluded_fraction"]:
            dropped_lc += 1
            (out_dir / npz.name).unlink(missing_ok=True)
            continue
        target, mask = sample_targets(npz, modis, cfg)
        if mask.mean() < d["min_valid_quality_fraction"]:
            dropped += 1
            (out_dir / npz.name).unlink(missing_ok=True)
            continue
        np.savez_compressed(
            out_dir / npz.name, hls=z["hls"], albedo=target, qa_mask=mask,
            temporal_coords=z["temporal_coords"], location_coords=z["location_coords"],
            ndvi_mean=z["ndvi_mean"], clear_fraction=z["clear_fraction"], wc_fractions=z["wc_fractions"],
        )
        kept += 1
    logger.info("modis stage done: %d chips written, %d dropped for albedo quality, %d by land-cover filter", kept, dropped, dropped_lc)


# ----------------------------------------------------------------------------- stage: manifest
def run_manifest(cfg: dict) -> None:
    """Index the final chips and assign spatial splits."""
    from src.dataset import create_splits

    d, s = cfg["data"], cfg["splitting"]
    rows = []
    for npz in sorted(Path(d["chips_dir"]).glob("*.npz")):
        z = np.load(npz)
        lat, lon = z["location_coords"]
        rows.append({
            "chip_id": npz.stem, "path": npz.name, "lat": float(lat), "lon": float(lon),
            "year": int(z["temporal_coords"][-1, 0]), "ndvi_mean": float(z["ndvi_mean"]),
            "qa_fraction": float(z["qa_mask"].mean()), "clear_fraction": float(z["clear_fraction"]),
        })
    if not rows:
        sys.exit("no chips found; run the modis stage first")
    man = create_splits(pd.DataFrame(rows), s["cell_size_deg"], tuple(s["split_ratios"].values()), cfg["project"]["random_seed"])
    man.to_parquet(d["manifest_path"], index=False)
    logger.info("manifest: %d chips -> %s\n%s", len(man), d["manifest_path"], man["split"].value_counts().to_string())


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    """Run one pipeline stage from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["grid", "hls", "modis", "manifest"])
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--limit", type=int, help="hls: random subset of grid positions")
    p.add_argument("--sites", action="store_true", help="hls: only the hand-picked SITES")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--parallel", type=int, default=1, help="hls: grid positions processed concurrently")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    grid_path = Path(cfg["data"]["chips_dir"]) / "grid.parquet"

    if args.stage == "grid":
        build_grid(cfg)
    elif args.stage == "hls":
        grid = pd.read_parquet(grid_path) if grid_path.exists() else build_grid(cfg)
        run_hls(cfg, grid, args.limit, args.sites, args.overwrite, args.parallel)
    elif args.stage == "modis":
        run_modis(cfg)
    else:
        run_manifest(cfg)


if __name__ == "__main__":
    main()
