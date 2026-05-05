# OrbitFilter: Drone Orthomosaic Change Detection

OrbitFilter segments raw drone or aerial orthomosaic imagery into land-cover classes, compares two registered captures of the same site, writes a georeferenced change mask, and emits a structured JSON report for GIS or workflow integration.

Default classes:

- `background`
- `impervious_surface`
- `building`
- `bare_earth`
- `vegetation`
- `water`

## Architecture

```mermaid
flowchart LR
  A["GeoTIFF T1"] --> B["Tiling + normalization"]
  C["GeoTIFF T2"] --> B
  B --> D["DeepLabV3+ ResNet-50 or demo baseline"]
  D --> E["Class map T1"]
  D --> F["Class map T2"]
  E --> G["Pixel diff + morphology"]
  F --> G
  G --> H["GeoTIFF change mask"]
  G --> I["Transition stats + report.json"]
  H --> J["QGIS / API output"]
  I --> J
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a tiny synthetic orthomosaic pair and run the full pipeline without a trained checkpoint:

```bash
python scripts/create_demo_data.py
python scripts/analyze_pair.py \
  --t1 data/processed/demo_pair/demo_t1.tif \
  --t2 data/processed/demo_pair/demo_t2.tif \
  --out outputs/demo
```

Outputs:

- `outputs/demo/change_mask.tif`
- `outputs/demo/report.json`

The output GeoTIFF preserves the CRS and affine transform from T1, so it can be opened directly in QGIS.

## Dataset Setup

HF-first profiles are defined in `scripts/prepare_dataset.py`:

- `inria` -> `blanchon/INRIA-Aerial-Image-Labeling`
- `oscd_rgb` -> `blanchon/OSCD_RGB`
- `remote_sensing_cd` -> `Mercyiris/remote-sensing-change-detection`

Download a small Hugging Face sample:

```bash
python scripts/prepare_dataset.py --source hf --dataset oscd_rgb --out data/processed --limit 20
```

For LoveDA, Potsdam, or another local semantic segmentation dataset, place files in this shape:

```text
data/processed/
  train/
    images/
    masks/
  val/
    images/
    masks/
```

Masks should contain integer class ids matching `configs/segmentation.yaml`. Unsupported labels can be mapped to `background` or `255` for `ignore_index` before training.

## Training

The training stack uses `segmentation_models_pytorch.DeepLabV3Plus` with a ResNet-50 ImageNet encoder, CrossEntropyLoss, AdamW, ReduceLROnPlateau, and per-class IoU logging.

```bash
python scripts/train.py --config configs/segmentation.yaml
```

Best checkpoint:

```text
outputs/checkpoints/seg_best.pt
```

Then run model-backed change detection:

```bash
python scripts/analyze_pair.py \
  --t1 path/to/t1.tif \
  --t2 path/to/t2.tif \
  --checkpoint outputs/checkpoints/seg_best.pt \
  --out outputs/site_run
```

If `--checkpoint` is omitted, OrbitFilter uses a deterministic rule baseline so the full I/O, reporting, API, and GIS output paths remain testable.

## FastAPI Server

```bash
PYTHONPATH=src uvicorn orbitfilter.api.main:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Analyze:

```bash
curl -X POST http://localhost:8000/analyze \
  -F "t1=@data/processed/demo_pair/demo_t1.tif" \
  -F "t2=@data/processed/demo_pair/demo_t2.tif"
```

Add `-F "bundle=true"` to receive a zip containing `change_mask.tif` and `report.json`.

## Docker

```bash
docker build -t orbitfilter .
docker run --rm -p 8000:8000 orbitfilter
```

## Report Shape

```json
{
  "tile_id": "demo_t1",
  "t1": "demo_t1.tif",
  "t2": "demo_t2.tif",
  "changed_area_sqm": 123.0,
  "changed_pixels": 492,
  "dominant_change": "vegetation -> bare_earth",
  "centroid_wgs84": [18.9, 77.0],
  "transitions": [
    {
      "from": "vegetation",
      "to": "bare_earth",
      "transition": "vegetation -> bare_earth",
      "pixels": 492,
      "area_sqm": 123.0
    }
  ],
  "change_mask": "outputs/demo/change_mask.tif",
  "report": "outputs/demo/report.json"
}
```

## Tests

```bash
pytest
```

The test suite covers tiling, overlap reconstruction, georeferenced mask writing, transition statistics, report JSON, and a tiny end-to-end pair analysis.
