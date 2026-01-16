import argparse
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from src.data.datasets import SegmentationDataset, build_split_paths
from src.data.split import split_dataset
from src.models.baselines import build_model
from src.models.textfilm_unet import TextFiLMUNet
from src.utils.checkpoint import save_checkpoint
from src.utils.logger import setup_logger
from src.utils.losses import DiceBCELoss
from src.utils.metrics import dice_score, iou_score
from src.utils.seed import seed_everything


def load_text_embedding(path: str, foreground_class: str | None = None) -> torch.Tensor:
    data = torch.load(path, map_location="cpu")
    classes = data["classes"]
    E = data["E"]
    if foreground_class is None:
        return E.mean(dim=0)
    if foreground_class not in classes:
        raise ValueError(f"Foreground class {foreground_class} not found in {classes}")
    idx = classes.index(foreground_class)
    return E[idx]


def build_dataloaders(cfg: dict, text_emb: torch.Tensor | None) -> Tuple[DataLoader, DataLoader]:
    image_paths, mask_paths = build_split_paths(cfg["dataset"]["root"])
    train_idx, val_idx, _ = split_dataset(
        cfg["dataset"]["root"] + "/images",
        cfg["dataset"]["root"] + "/masks",
        seed=cfg["dataset"]["split_seed"],
        val_ratio=cfg["dataset"]["val_ratio"],
        test_ratio=cfg["dataset"]["test_ratio"],
    )
    train_images = [image_paths[i] for i in train_idx]
    train_masks = [mask_paths[i] for i in train_idx]
    val_images = [image_paths[i] for i in val_idx]
    val_masks = [mask_paths[i] for i in val_idx]

    train_set = SegmentationDataset(
        train_images,
        train_masks,
        img_size=cfg["dataset"]["img_size"],
        train=True,
        text_emb=text_emb,
        num_classes=cfg["model"]["num_classes"],
    )
    val_set = SegmentationDataset(
        val_images,
        val_masks,
        img_size=cfg["dataset"]["img_size"],
        train=False,
        text_emb=text_emb,
        num_classes=cfg["model"]["num_classes"],
    )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
    )
    return train_loader, val_loader


def train_model(cfg: dict) -> None:
    seed_everything(cfg["dataset"]["split_seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger = setup_logger("train", log_file=None)
    logger.info("Using device: %s", device)

    text_emb = None
    if cfg["model"]["name"] == "textfilm_unet":
        text_emb = load_text_embedding(cfg["text_proto_path"], cfg.get("foreground_class"))
        text_emb = text_emb.to(device)
        model = TextFiLMUNet(
            in_ch=cfg["model"]["in_channels"],
            out_ch=cfg["model"]["num_classes"],
            text_dim=text_emb.shape[0],
            base_ch=cfg["model"]["base_ch"],
        ).to(device)
    else:
        model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], cfg["model"]["in_channels"]).to(device)

    train_loader, val_loader = build_dataloaders(cfg, text_emb)

    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])
    scaler = GradScaler(enabled=cfg["train"]["amp"] and device == "cuda")

    best_dice = 0.0
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            optimizer.zero_grad()
            with autocast(enabled=cfg["train"]["amp"] and device == "cuda"):
                if cfg["model"]["name"] == "textfilm_unet":
                    logits = model(images, text_emb)
                else:
                    logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        model.eval()
        val_dices = []
        val_ious = []
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                masks = batch["mask"].to(device)
                if cfg["model"]["name"] == "textfilm_unet":
                    logits = model(images, text_emb)
                else:
                    logits = model(images)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                val_dices.append(dice_score(preds, masks))
                val_ious.append(iou_score(preds, masks))

        mean_dice = torch.cat(val_dices).mean().item()
        mean_iou = torch.cat(val_ious).mean().item()
        logger.info("Epoch %d | loss %.4f | val dice %.4f | val iou %.4f", epoch + 1, total_loss / len(train_loader), mean_dice, mean_iou)

        if mean_dice > best_dice:
            best_dice = mean_dice
            save_checkpoint(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "dice": best_dice,
                    "config": cfg,
                },
                output_dir / f"{cfg['dataset']['name']}_{cfg['model']['name']}_best.pt",
            )

        scheduler.step()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_model(cfg)


if __name__ == "__main__":
    main()
