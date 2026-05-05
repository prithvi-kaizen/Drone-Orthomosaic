from __future__ import annotations

import json
from pathlib import Path

from orbitfilter.change import ChangeStats
from orbitfilter.raster import centroid_wgs84


def build_report(
    tile_id: str,
    t1_path: str | Path,
    t2_path: str | Path,
    stats: ChangeStats,
    profile: dict,
) -> dict:
    lat, lon = centroid_wgs84(
        width=profile["width"],
        height=profile["height"],
        transform=profile["transform"],
        crs=profile.get("crs"),
    )
    return {
        "tile_id": tile_id,
        "t1": str(t1_path),
        "t2": str(t2_path),
        "changed_area_sqm": stats.changed_area_sqm,
        "changed_pixels": stats.changed_pixels,
        "dominant_change": stats.dominant_change,
        "centroid_wgs84": [lat, lon],
        "transitions": stats.transitions,
    }


def write_report(path: str | Path, report: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return path
