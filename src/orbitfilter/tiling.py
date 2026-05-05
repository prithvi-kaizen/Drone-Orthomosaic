from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Window:
    row: int
    col: int
    height: int
    width: int


def sliding_windows(height: int, width: int, patch_size: int = 512, overlap: int = 64) -> list[Window]:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if overlap < 0 or overlap >= patch_size:
        raise ValueError("overlap must be >= 0 and smaller than patch_size")

    stride = patch_size - overlap

    def starts(length: int) -> list[int]:
        if length <= patch_size:
            return [0]
        values = list(range(0, length - patch_size + 1, stride))
        last = length - patch_size
        if values[-1] != last:
            values.append(last)
        return values

    return [
        Window(row=r, col=c, height=min(patch_size, height - r), width=min(patch_size, width - c))
        for r in starts(height)
        for c in starts(width)
    ]


def extract_patch(array: np.ndarray, window: Window, patch_size: int = 512, fill_value: int | float = 0) -> np.ndarray:
    """Extract a fixed-size patch from CHW or HW arrays, padding image edges."""
    if array.ndim not in (2, 3):
        raise ValueError("array must be HW or CHW")

    if array.ndim == 2:
        patch = np.full((patch_size, patch_size), fill_value, dtype=array.dtype)
        patch[: window.height, : window.width] = array[
            window.row : window.row + window.height,
            window.col : window.col + window.width,
        ]
        return patch

    channels = array.shape[0]
    patch = np.full((channels, patch_size, patch_size), fill_value, dtype=array.dtype)
    patch[:, : window.height, : window.width] = array[
        :,
        window.row : window.row + window.height,
        window.col : window.col + window.width,
    ]
    return patch


def merge_patches(
    patches: Iterable[np.ndarray],
    windows: Iterable[Window],
    output_shape: tuple[int, int],
    patch_size: int = 512,
) -> np.ndarray:
    """Average overlapping CHW or HW patches back into the original image size."""
    windows = list(windows)
    patches = list(patches)
    if len(windows) != len(patches):
        raise ValueError("patches and windows must have the same length")

    first = patches[0]
    if first.ndim == 2:
        acc = np.zeros(output_shape, dtype=np.float32)
        weight = np.zeros(output_shape, dtype=np.float32)
        for patch, window in zip(patches, windows, strict=True):
            region = patch[: window.height, : window.width]
            acc[window.row : window.row + window.height, window.col : window.col + window.width] += region
            weight[window.row : window.row + window.height, window.col : window.col + window.width] += 1
        return acc / np.maximum(weight, 1)

    channels = first.shape[0]
    acc = np.zeros((channels, *output_shape), dtype=np.float32)
    weight = np.zeros(output_shape, dtype=np.float32)
    for patch, window in zip(patches, windows, strict=True):
        region = patch[:, : window.height, : window.width]
        acc[:, window.row : window.row + window.height, window.col : window.col + window.width] += region
        weight[window.row : window.row + window.height, window.col : window.col + window.width] += 1
    return acc / np.maximum(weight[None, ...], 1)
