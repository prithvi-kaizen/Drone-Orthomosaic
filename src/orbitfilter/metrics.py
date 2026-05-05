from __future__ import annotations

import numpy as np
import torch


def intersection_over_union(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> tuple[np.ndarray, float]:
    preds = preds.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()
    valid = targets != ignore_index
    ious: list[float] = []
    for cls in range(num_classes):
        pred_cls = (preds == cls) & valid
        target_cls = (targets == cls) & valid
        intersection = np.logical_and(pred_cls, target_cls).sum()
        union = np.logical_or(pred_cls, target_cls).sum()
        ious.append(float(intersection / union) if union else np.nan)
    miou = float(np.nanmean(ious)) if np.any(~np.isnan(ious)) else 0.0
    return np.asarray(ious, dtype=np.float32), miou
