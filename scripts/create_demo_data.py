#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


def create_demo_pair(out_dir: str | Path = "data/processed/demo_pair", width: int = 256, height: int = 256) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t1 = np.zeros((3, height, width), dtype=np.uint8)
    t1[:] = np.array([120, 160, 90], dtype=np.uint8)[:, None, None]
    t1[:, 40:110, 40:120] = np.array([80, 180, 70], dtype=np.uint8)[:, None, None]
    t1[:, 130:210, 25:95] = np.array([230, 230, 225], dtype=np.uint8)[:, None, None]
    t1[:, 40:100, 160:230] = np.array([55, 90, 190], dtype=np.uint8)[:, None, None]

    t2 = t1.copy()
    t2[:, 45:120, 45:140] = np.array([150, 90, 50], dtype=np.uint8)[:, None, None]
    t2[:, 150:230, 130:220] = np.array([210, 40, 45], dtype=np.uint8)[:, None, None]

    transform = from_origin(500000.0, 2100000.0, 0.5, 0.5)
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 3,
        "dtype": "uint8",
        "crs": "EPSG:32643",
        "transform": transform,
    }
    t1_path = out_dir / "demo_t1.tif"
    t2_path = out_dir / "demo_t2.tif"
    for path, image in [(t1_path, t1), (t2_path, t2)]:
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(image)
    return t1_path, t2_path


if __name__ == "__main__":
    t1_path, t2_path = create_demo_pair()
    print(t1_path)
    print(t2_path)
