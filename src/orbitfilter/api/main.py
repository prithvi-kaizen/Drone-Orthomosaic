from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from orbitfilter.config import load_config
from orbitfilter.pipeline import analyze_pair

app = FastAPI(title="OrbitFilter Orthomosaic Change Detection", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(
    t1: UploadFile = File(...),
    t2: UploadFile = File(...),
    checkpoint_path: str | None = Form(default=None),
    config_path: str = Form(default="configs/segmentation.yaml"),
    bundle: bool = Form(default=False),
):
    cfg = load_config(config_path)
    run_id = uuid4().hex[:12]
    work_dir = Path(tempfile.gettempdir()) / "orbitfilter" / run_id
    input_dir = work_dir / "inputs"
    out_dir = work_dir / "outputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    t1_path = input_dir / (t1.filename or "t1.tif")
    t2_path = input_dir / (t2.filename or "t2.tif")

    with t1_path.open("wb") as f:
        shutil.copyfileobj(t1.file, f)
    with t2_path.open("wb") as f:
        shutil.copyfileobj(t2.file, f)

    try:
        report = analyze_pair(
            t1_path=t1_path,
            t2_path=t2_path,
            out_dir=out_dir,
            checkpoint_path=checkpoint_path,
            classes=cfg["classes"],
            patch_size=cfg["tiling"]["patch_size"],
            overlap=cfg["tiling"]["overlap"],
            mean=cfg["normalization"]["mean"],
            std=cfg["normalization"]["std"],
            morphology_kernel=cfg["change_detection"]["morphology_kernel"],
            morphology_iterations=cfg["change_detection"]["morphology_iterations"],
        )
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    if not bundle:
        return report

    zip_path = work_dir / "orbitfilter_result.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(report["change_mask"], arcname="change_mask.tif")
        zf.write(report["report"], arcname="report.json")
    return FileResponse(zip_path, media_type="application/zip", filename="orbitfilter_result.zip")
