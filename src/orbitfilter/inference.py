from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from orbitfilter.classes import DEFAULT_CLASSES
from orbitfilter.config import resolve_device
from orbitfilter.model import build_model, load_checkpoint
from orbitfilter.raster import normalize_image, read_rgb
from orbitfilter.tiling import extract_patch, merge_patches, sliding_windows


@torch.no_grad()
def predict_class_map(
    image_path: str | Path,
    checkpoint_path: str | Path | None = None,
    classes: list[str] | None = None,
    patch_size: int = 512,
    overlap: int = 64,
    mean: list[float] | None = None,
    std: list[float] | None = None,
    device: str = "auto",
) -> tuple[np.ndarray, dict]:
    raster = read_rgb(image_path)
    class_names = classes or DEFAULT_CLASSES
    if checkpoint_path and Path(checkpoint_path).exists():
        pred = _model_predict(
            raster.image,
            checkpoint_path=checkpoint_path,
            class_names=class_names,
            patch_size=patch_size,
            overlap=overlap,
            mean=mean or [0.485, 0.456, 0.406],
            std=std or [0.229, 0.224, 0.225],
            device=resolve_device(device),
        )
        return pred, raster.profile
    return rule_based_predict(raster.image, class_names), raster.profile


def _model_predict(
    image: np.ndarray,
    checkpoint_path: str | Path,
    class_names: list[str],
    patch_size: int,
    overlap: int,
    mean: list[float],
    std: list[float],
    device: str,
) -> np.ndarray:
    model = build_model(num_classes=len(class_names), encoder_weights=None).to(device)
    load_checkpoint(model, str(checkpoint_path), device=device)
    model.eval()
    _, height, width = image.shape
    windows = sliding_windows(height, width, patch_size, overlap)
    prob_patches = []
    for window in windows:
        patch = extract_patch(image, window, patch_size, fill_value=0)
        patch = normalize_image(patch, mean, std)
        tensor = torch.from_numpy(patch[None, ...]).float().to(device)
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        prob_patches.append(probs)
    probs = merge_patches(prob_patches, windows, (height, width), patch_size)
    return probs.argmax(axis=0).astype(np.uint8)


def rule_based_predict(image: np.ndarray, class_names: list[str] | None = None) -> np.ndarray:
    """Small deterministic baseline for demos/tests when no trained checkpoint exists."""
    names = class_names or DEFAULT_CLASSES
    ids = {name: idx for idx, name in enumerate(names)}
    rgb = image.astype(np.float32)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    r, g, b = rgb[0], rgb[1], rgb[2]
    brightness = (r + g + b) / 3.0
    vegetation_index = g - np.maximum(r, b)
    water_index = b - np.maximum(r, g)

    pred = np.full(brightness.shape, ids.get("background", 0), dtype=np.uint8)
    pred[brightness > 0.72] = ids.get("impervious_surface", 0)
    pred[(r > 0.45) & (g > 0.30) & (b < 0.35)] = ids.get("bare_earth", 0)
    pred[(vegetation_index > 0.08) & (g > 0.25)] = ids.get("vegetation", 0)
    pred[(water_index > 0.08) & (b > 0.25)] = ids.get("water", 0)
    pred[(r > 0.52) & (g < 0.42) & (b < 0.42)] = ids.get("building", 0)
    return pred
