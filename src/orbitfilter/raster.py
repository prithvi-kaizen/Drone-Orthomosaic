from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import array_bounds


@dataclass
class RasterData:
    image: np.ndarray
    profile: dict
    transform: object
    crs: object
    path: Path


def read_rgb(path: str | Path) -> RasterData:
    path = Path(path)
    with rasterio.open(path) as src:
        bands = min(3, src.count)
        image = src.read(list(range(1, bands + 1)))
        if bands == 1:
            image = np.repeat(image, 3, axis=0)
        profile = src.profile.copy()
        return RasterData(image=image, profile=profile, transform=src.transform, crs=src.crs, path=path)


def read_mask(path: str | Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1)


def normalize_image(image: np.ndarray, mean: list[float], std: list[float]) -> np.ndarray:
    image = image.astype(np.float32)
    if image.max() > 1.5:
        image = image / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32)[:, None, None]
    std_arr = np.asarray(std, dtype=np.float32)[:, None, None]
    return (image - mean_arr) / std_arr


def write_mask_geotiff(
    path: str | Path,
    mask: np.ndarray,
    reference_profile: dict,
    dtype: str = "uint8",
    nodata: int | None = 0,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = reference_profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        height=int(mask.shape[0]),
        width=int(mask.shape[1]),
        dtype=dtype,
        nodata=nodata,
        compress="lzw",
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(mask.astype(dtype), 1)
    return path


def pixel_area_sqm(transform: object, crs: object | None = None) -> float:
    x_res = abs(float(transform.a))
    y_res = abs(float(transform.e))
    return x_res * y_res


def centroid_wgs84(width: int, height: int, transform: object, crs: object | None) -> tuple[float, float]:
    left, bottom, right, top = array_bounds(height, width, transform)
    x = (left + right) / 2.0
    y = (bottom + top) / 2.0
    if crs is None:
        return (y, x)
    if str(crs).upper() in {"EPSG:4326", "OGC:CRS84"}:
        return (y, x)
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(x, y)
    return (lat, lon)
