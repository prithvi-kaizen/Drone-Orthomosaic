#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


HF_DATASETS = {
    "inria": "blanchon/INRIA-Aerial-Image-Labeling",
    "oscd_rgb": "blanchon/OSCD_RGB",
    "remote_sensing_cd": "Mercyiris/remote-sensing-change-detection",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare geospatial datasets for OrbitFilter.")
    parser.add_argument("--source", choices=["hf", "local"], default="hf")
    parser.add_argument("--dataset", default="oscd_rgb", help="HF profile name or dataset repo id.")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.source == "local":
        print(f"Local source selected. Place files under {out}/train/images and {out}/train/masks.")
        return

    repo_id = HF_DATASETS.get(args.dataset, args.dataset)
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install the `datasets` package to download Hugging Face datasets.") from exc

    dataset = load_dataset(repo_id, split="train", streaming=False)
    metadata = {"repo_id": repo_id, "rows_sampled": min(args.limit, len(dataset))}
    sample_dir = out / "hf_samples" / args.dataset
    sample_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(dataset.select(range(min(args.limit, len(dataset))))):
        row_meta = {}
        for key, value in row.items():
            if hasattr(value, "save"):
                suffix = ".png"
                path = sample_dir / f"{idx:04d}_{key}{suffix}"
                value.save(path)
                row_meta[key] = str(path)
            else:
                row_meta[key] = str(value)[:500]
        with (sample_dir / f"{idx:04d}.json").open("w", encoding="utf-8") as f:
            json.dump(row_meta, f, indent=2)

    with (out / "dataset_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
