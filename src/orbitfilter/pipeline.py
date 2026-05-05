from __future__ import annotations

from pathlib import Path

from orbitfilter.change import compute_change
from orbitfilter.classes import DEFAULT_CLASSES
from orbitfilter.inference import predict_class_map
from orbitfilter.raster import pixel_area_sqm, read_rgb, write_mask_geotiff
from orbitfilter.reporting import build_report, write_report


def analyze_pair(
    t1_path: str | Path,
    t2_path: str | Path,
    out_dir: str | Path,
    checkpoint_path: str | Path | None = None,
    classes: list[str] | None = None,
    patch_size: int = 512,
    overlap: int = 64,
    mean: list[float] | None = None,
    std: list[float] | None = None,
    morphology_kernel: int = 3,
    morphology_iterations: int = 1,
    device: str = "auto",
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = classes or DEFAULT_CLASSES

    pred_t1, profile = predict_class_map(
        t1_path,
        checkpoint_path=checkpoint_path,
        classes=class_names,
        patch_size=patch_size,
        overlap=overlap,
        mean=mean,
        std=std,
        device=device,
    )
    pred_t2, _ = predict_class_map(
        t2_path,
        checkpoint_path=checkpoint_path,
        classes=class_names,
        patch_size=patch_size,
        overlap=overlap,
        mean=mean,
        std=std,
        device=device,
    )

    reference = read_rgb(t1_path)
    stats = compute_change(
        pred_t1,
        pred_t2,
        pixel_area_sqm(reference.transform, reference.crs),
        classes=class_names,
        kernel_size=morphology_kernel,
        iterations=morphology_iterations,
    )
    mask_path = write_mask_geotiff(out_dir / "change_mask.tif", stats.change_mask, profile)
    report = build_report(
        tile_id=Path(t1_path).stem,
        t1_path=t1_path,
        t2_path=t2_path,
        stats=stats,
        profile=profile,
    )
    report["change_mask"] = str(mask_path)
    report_path = write_report(out_dir / "report.json", report)
    report["report"] = str(report_path)
    return report
