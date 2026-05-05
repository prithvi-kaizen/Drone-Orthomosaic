from __future__ import annotations

import torch
from torch import nn


def build_model(
    num_classes: int,
    architecture: str = "deeplabv3plus",
    encoder: str = "resnet50",
    encoder_weights: str | None = "imagenet",
) -> nn.Module:
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError("Install segmentation-models-pytorch to build the segmentation model.") from exc

    arch = architecture.lower()
    if arch not in {"deeplabv3plus", "deeplabv3+"}:
        raise ValueError(f"Unsupported architecture: {architecture}")
    return smp.DeepLabV3Plus(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
    )


def load_checkpoint(model: nn.Module, checkpoint_path: str, device: str = "cpu") -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    return model
