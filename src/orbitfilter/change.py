from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orbitfilter.classes import DEFAULT_CLASSES, class_name


@dataclass
class ChangeStats:
    change_mask: np.ndarray
    transition_matrix: np.ndarray
    changed_pixels: int
    changed_area_sqm: float
    dominant_change: str
    transitions: list[dict]


def compute_change(
    pred_t1: np.ndarray,
    pred_t2: np.ndarray,
    pixel_area_sqm: float,
    classes: list[str] | None = None,
    kernel_size: int = 3,
    iterations: int = 1,
) -> ChangeStats:
    if pred_t1.shape != pred_t2.shape:
        raise ValueError(f"T1/T2 predictions must have the same shape, got {pred_t1.shape} and {pred_t2.shape}")
    class_names = classes or DEFAULT_CLASSES
    raw_mask = (pred_t1 != pred_t2).astype(np.uint8)
    change_mask = clean_change_mask(raw_mask, kernel_size=kernel_size, iterations=iterations)
    matrix = transition_matrix(pred_t1, pred_t2, len(class_names), mask=change_mask)
    changed_pixels = int(change_mask.sum())
    transitions = transition_records(matrix, pixel_area_sqm, class_names)
    dominant = transitions[0]["transition"] if transitions else "none"
    return ChangeStats(
        change_mask=change_mask,
        transition_matrix=matrix,
        changed_pixels=changed_pixels,
        changed_area_sqm=float(changed_pixels * pixel_area_sqm),
        dominant_change=dominant,
        transitions=transitions,
    )


def clean_change_mask(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    if kernel_size <= 1 or iterations <= 0:
        return mask.astype(np.uint8)
    try:
        import cv2

        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=iterations)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        return closed.astype(np.uint8)
    except Exception:
        eroded = _binary_erode(mask.astype(bool), kernel_size, iterations)
        opened = _binary_dilate(eroded, kernel_size, iterations)
        dilated = _binary_dilate(opened, kernel_size, iterations)
        closed = _binary_erode(dilated, kernel_size, iterations)
        return closed.astype(np.uint8)


def _binary_erode(mask: np.ndarray, kernel_size: int, iterations: int) -> np.ndarray:
    result = mask.astype(bool)
    pad = kernel_size // 2
    for _ in range(iterations):
        padded = np.pad(result, pad, mode="constant", constant_values=False)
        out = np.ones_like(result, dtype=bool)
        for r in range(kernel_size):
            for c in range(kernel_size):
                out &= padded[r : r + result.shape[0], c : c + result.shape[1]]
        result = out
    return result


def _binary_dilate(mask: np.ndarray, kernel_size: int, iterations: int) -> np.ndarray:
    result = mask.astype(bool)
    pad = kernel_size // 2
    for _ in range(iterations):
        padded = np.pad(result, pad, mode="constant", constant_values=False)
        out = np.zeros_like(result, dtype=bool)
        for r in range(kernel_size):
            for c in range(kernel_size):
                out |= padded[r : r + result.shape[0], c : c + result.shape[1]]
        result = out
    return result


def transition_matrix(pred_t1: np.ndarray, pred_t2: np.ndarray, num_classes: int, mask: np.ndarray | None = None) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    valid = pred_t1 != pred_t2
    if mask is not None:
        valid &= mask.astype(bool)
    for src, dst in zip(pred_t1[valid].ravel(), pred_t2[valid].ravel(), strict=False):
        if 0 <= src < num_classes and 0 <= dst < num_classes:
            matrix[int(src), int(dst)] += 1
    return matrix


def transition_records(matrix: np.ndarray, pixel_area_sqm: float, classes: list[str] | None = None) -> list[dict]:
    class_names = classes or DEFAULT_CLASSES
    records = []
    for src in range(matrix.shape[0]):
        for dst in range(matrix.shape[1]):
            if src == dst or matrix[src, dst] == 0:
                continue
            pixels = int(matrix[src, dst])
            records.append(
                {
                    "from": class_name(src, class_names),
                    "to": class_name(dst, class_names),
                    "transition": f"{class_name(src, class_names)} -> {class_name(dst, class_names)}",
                    "pixels": pixels,
                    "area_sqm": float(pixels * pixel_area_sqm),
                }
            )
    return sorted(records, key=lambda item: item["pixels"], reverse=True)
