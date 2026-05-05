from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from orbitfilter.raster import normalize_image, read_mask, read_rgb
from orbitfilter.tiling import Window, extract_patch, sliding_windows


IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class PatchItem:
    image_path: Path
    mask_path: Path | None
    window: Window


def _list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def _mask_for_image(image_path: Path, image_root: Path, mask_root: Path) -> Path | None:
    rel = image_path.relative_to(image_root)
    candidates = [
        mask_root / rel,
        (mask_root / rel).with_suffix(".tif"),
        (mask_root / rel).with_suffix(".tiff"),
        (mask_root / rel).with_suffix(".png"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


class LocalSemanticSegmentationDataset(Dataset):
    """GeoTIFF/PIL semantic segmentation dataset with optional sliding-window patches."""

    def __init__(
        self,
        root: str | Path,
        image_dir: str = "images",
        mask_dir: str = "masks",
        patch_size: int = 512,
        overlap: int = 64,
        mean: list[float] | None = None,
        std: list[float] | None = None,
        ignore_index: int = 255,
    ) -> None:
        self.root = Path(root)
        self.image_root = self.root / image_dir
        self.mask_root = self.root / mask_dir
        self.patch_size = patch_size
        self.overlap = overlap
        self.mean = mean or [0.485, 0.456, 0.406]
        self.std = std or [0.229, 0.224, 0.225]
        self.ignore_index = ignore_index
        self.items: list[PatchItem] = []

        if not self.image_root.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_root}")
        if not self.mask_root.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_root}")

        for image_path in _list_images(self.image_root):
            mask_path = _mask_for_image(image_path, self.image_root, self.mask_root)
            if mask_path is None:
                continue
            height, width = _image_size(image_path)
            for window in sliding_windows(height, width, patch_size, overlap):
                self.items.append(PatchItem(image_path=image_path, mask_path=mask_path, window=window))

        if not self.items:
            raise ValueError(f"No image/mask pairs found under {self.root}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        item = self.items[index]
        image = _read_any_image_chw(item.image_path)
        mask = _read_any_mask(item.mask_path)
        image_patch = extract_patch(image, item.window, self.patch_size, fill_value=0)
        mask_patch = extract_patch(mask, item.window, self.patch_size, fill_value=self.ignore_index)
        image_patch = normalize_image(image_patch, self.mean, self.std)
        return {
            "image": torch.from_numpy(image_patch).float(),
            "mask": torch.from_numpy(mask_patch.astype(np.int64)).long(),
            "path": str(item.image_path),
        }


class LocalChangeDetectionDataset(Dataset):
    """LEVIR/OSCD-style local folders: t1/, t2/, mask/."""

    def __init__(self, root: str | Path, t1_dir: str = "t1", t2_dir: str = "t2", mask_dir: str = "mask") -> None:
        self.root = Path(root)
        self.t1_root = self.root / t1_dir
        self.t2_root = self.root / t2_dir
        self.mask_root = self.root / mask_dir
        self.items: list[tuple[Path, Path, Path | None]] = []
        for t1 in _list_images(self.t1_root):
            rel = t1.relative_to(self.t1_root)
            t2 = self.t2_root / rel
            mask = _mask_for_image(t1, self.t1_root, self.mask_root) if self.mask_root.exists() else None
            if t2.exists():
                self.items.append((t1, t2, mask))
        if not self.items:
            raise ValueError(f"No bi-temporal pairs found under {self.root}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, str]:
        t1, t2, mask = self.items[index]
        return {"t1": str(t1), "t2": str(t2), "mask": str(mask) if mask else ""}


def _image_size(path: Path) -> tuple[int, int]:
    if path.suffix.lower() in {".tif", ".tiff"}:
        import rasterio

        with rasterio.open(path) as src:
            return src.height, src.width
    with Image.open(path) as img:
        width, height = img.size
    return height, width


def _read_any_image_chw(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".tif", ".tiff"}:
        return read_rgb(path).image
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"))
    return np.moveaxis(arr, -1, 0)


def _read_any_mask(path: Path | None) -> np.ndarray:
    if path is None:
        raise FileNotFoundError("mask path is required")
    if path.suffix.lower() in {".tif", ".tiff"}:
        return read_mask(path)
    with Image.open(path) as img:
        return np.asarray(img)
