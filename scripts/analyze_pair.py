#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbitfilter.config import load_config
from orbitfilter.pipeline import analyze_pair


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a registered orthomosaic pair.")
    parser.add_argument("--t1", required=True)
    parser.add_argument("--t2", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", default="outputs/demo")
    parser.add_argument("--config", default="configs/segmentation.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = analyze_pair(
        t1_path=args.t1,
        t2_path=args.t2,
        out_dir=args.out,
        checkpoint_path=args.checkpoint,
        classes=cfg["classes"],
        patch_size=cfg["tiling"]["patch_size"],
        overlap=cfg["tiling"]["overlap"],
        mean=cfg["normalization"]["mean"],
        std=cfg["normalization"]["std"],
        morphology_kernel=cfg["change_detection"]["morphology_kernel"],
        morphology_iterations=cfg["change_detection"]["morphology_iterations"],
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
