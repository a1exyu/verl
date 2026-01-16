import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.scripts.eval import evaluate_model
from src.scripts.train import train_model


MODEL_LIST = ["unet", "attunet", "unetpp", "deeplabv3p", "segformer", "textfilm_unet"]


def load_base_config(dataset: str) -> dict:
    config_path = Path("configs") / f"{dataset}_textfilm.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["kvasir", "isic"])
    args = parser.parse_args()

    summary = []
    for model_name in MODEL_LIST:
        cfg = load_base_config(args.dataset)
        cfg["model"]["name"] = model_name
        if model_name != "textfilm_unet":
            cfg.pop("text_proto_path", None)
            cfg.pop("foreground_class", None)
        train_model(cfg)
        checkpoint = Path(cfg["output_dir"]) / f"{cfg['dataset']['name']}_{cfg['model']['name']}_best.pt"
        df = evaluate_model(cfg, str(checkpoint))
        summary.append(df)

    summary_df = pd.concat(summary, ignore_index=True)
    summary_path = Path(cfg["results_dir"]) / f"{cfg['dataset']['name']}_results_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(summary_df)


if __name__ == "__main__":
    main()
