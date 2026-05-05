from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from orbitfilter.config import load_config, resolve_device
from orbitfilter.datasets import LocalSemanticSegmentationDataset
from orbitfilter.metrics import intersection_over_union
from orbitfilter.model import build_model


def build_dataset_from_config(cfg: dict, split: str) -> LocalSemanticSegmentationDataset:
    dataset_cfg = cfg["dataset"]
    root = Path(dataset_cfg["root"]) / dataset_cfg.get(f"{split}_split", split)
    if not root.exists():
        root = Path(dataset_cfg["root"])
    return LocalSemanticSegmentationDataset(
        root=root,
        image_dir=dataset_cfg.get("image_dir", "images"),
        mask_dir=dataset_cfg.get("mask_dir", "masks"),
        patch_size=cfg["tiling"]["patch_size"],
        overlap=cfg["tiling"]["overlap"],
        mean=cfg["normalization"]["mean"],
        std=cfg["normalization"]["std"],
        ignore_index=dataset_cfg.get("ignore_index", 255),
    )


def train(config_path: str = "configs/segmentation.yaml") -> Path:
    cfg = load_config(config_path)
    classes = cfg["classes"]
    device = resolve_device(cfg["training"].get("device", "auto"))
    ignore_index = cfg["dataset"].get("ignore_index", 255)

    train_ds = build_dataset_from_config(cfg, "train")
    val_ds = build_dataset_from_config(cfg, "val")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"].get("num_workers", 2),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"].get("num_workers", 2),
    )

    model = build_model(
        num_classes=len(classes),
        architecture=cfg["model"]["architecture"],
        encoder=cfg["model"]["encoder"],
        encoder_weights=cfg["model"].get("encoder_weights", "imagenet"),
    ).to(device)
    loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)

    best_miou = -1.0
    checkpoint_path = Path(cfg["training"]["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch} train"):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())

        val_ious, val_miou = evaluate(model, val_loader, len(classes), ignore_index, device)
        scheduler.step(val_miou)
        print(
            f"epoch={epoch} train_loss={train_loss / max(len(train_loader), 1):.4f} "
            f"val_miou={val_miou:.4f} per_class_iou={dict(zip(classes, val_ious.round(4), strict=True))}"
        )
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "config": cfg,
                    "best_miou": best_miou,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
            print(f"saved best checkpoint: {checkpoint_path}")
    return checkpoint_path


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, num_classes: int, ignore_index: int, device: str):
    model.eval()
    iou_sum = None
    count = 0
    for batch in tqdm(loader, desc="validate"):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        preds = model(images).argmax(dim=1)
        ious, _ = intersection_over_union(preds, masks, num_classes, ignore_index)
        if iou_sum is None:
            iou_sum = ious
        else:
            iou_sum += ious
        count += 1
    mean_ious = iou_sum / max(count, 1)
    return mean_ious, float(torch.nanmean(torch.tensor(mean_ious)).item())
