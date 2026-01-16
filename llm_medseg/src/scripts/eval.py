import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.datasets import SegmentationDataset, build_split_paths
from src.data.split import split_dataset
from src.models.baselines import build_model
from src.models.textfilm_unet import TextFiLMUNet
from src.utils.metrics import dice_score, iou_score


def load_text_embedding(path: str, foreground_class: str | None = None) -> torch.Tensor:
    data = torch.load(path, map_location="cpu")
    classes = data["classes"]
    E = data["E"]
    if foreground_class is None:
        return E.mean(dim=0)
    idx = classes.index(foreground_class)
    return E[idx]


def evaluate_model(cfg: dict, checkpoint_path: str) -> pd.DataFrame:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text_emb = None
    if cfg["model"]["name"] == "textfilm_unet":
        text_emb = load_text_embedding(cfg["text_proto_path"], cfg.get("foreground_class")).to(device)
        model = TextFiLMUNet(
            in_ch=cfg["model"]["in_channels"],
            out_ch=cfg["model"]["num_classes"],
            text_dim=text_emb.shape[0],
            base_ch=cfg["model"]["base_ch"],
        ).to(device)
    else:
        model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], cfg["model"]["in_channels"]).to(device)

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()

    image_paths, mask_paths = build_split_paths(cfg["dataset"]["root"])
    _, _, test_idx = split_dataset(
        cfg["dataset"]["root"] + "/images",
        cfg["dataset"]["root"] + "/masks",
        seed=cfg["dataset"]["split_seed"],
        val_ratio=cfg["dataset"]["val_ratio"],
        test_ratio=cfg["dataset"]["test_ratio"],
    )

    test_images = [image_paths[i] for i in test_idx]
    test_masks = [mask_paths[i] for i in test_idx]

    test_set = SegmentationDataset(
        test_images,
        test_masks,
        img_size=cfg["dataset"]["img_size"],
        train=False,
        text_emb=text_emb,
        num_classes=cfg["model"]["num_classes"],
    )
    test_loader = DataLoader(test_set, batch_size=cfg["train"]["batch_size"], shuffle=False)

    dices = []
    ious = []
    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            if cfg["model"]["name"] == "textfilm_unet":
                logits = model(images, text_emb)
            else:
                logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            dices.append(dice_score(preds, masks))
            ious.append(iou_score(preds, masks))

    mean_dice = torch.cat(dices).mean().item()
    mean_iou = torch.cat(ious).mean().item()

    results_dir = Path(cfg["results_dir"]) / cfg["dataset"]["name"]
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"{cfg['model']['name']}.csv"

    df = pd.DataFrame(
        [
            {
                "dataset": cfg["dataset"]["name"],
                "model": cfg["model"]["name"],
                "dice": mean_dice,
                "iou": mean_iou,
            }
        ]
    )
    df.to_csv(result_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df = evaluate_model(cfg, args.checkpoint)
    print(df)


if __name__ == "__main__":
    main()
