#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbitfilter.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OrbitFilter land-cover segmentation.")
    parser.add_argument("--config", default="configs/segmentation.yaml")
    args = parser.parse_args()
    checkpoint = train(args.config)
    print(checkpoint)


if __name__ == "__main__":
    main()
