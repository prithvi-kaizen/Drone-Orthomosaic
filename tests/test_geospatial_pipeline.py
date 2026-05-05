from __future__ import annotations

import json

import rasterio

from orbitfilter.pipeline import analyze_pair
from scripts.create_demo_data import create_demo_pair


def test_analyze_pair_writes_georeferenced_outputs(tmp_path) -> None:
    t1, t2 = create_demo_pair(tmp_path / "inputs", width=128, height=128)
    report = analyze_pair(t1, t2, tmp_path / "outputs", patch_size=64, overlap=16, morphology_kernel=1)
    with rasterio.open(t1) as src, rasterio.open(report["change_mask"]) as mask:
        assert mask.crs == src.crs
        assert mask.transform == src.transform
        assert mask.width == src.width
        assert mask.height == src.height
        assert mask.dtypes[0] == "uint8"
    with open(report["report"], "r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["changed_area_sqm"] > 0
    assert "centroid_wgs84" in saved
