import argparse
import json
from pathlib import Path

import torch

from src.models.text_encoder import encode_with_clip, encode_with_sentence_transformer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="prompts json")
    parser.add_argument("--output", required=True, help="output .pt")
    parser.add_argument("--encoder", choices=["clip", "sbert"], default="clip")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    classes = data["classes"]
    prompts = data["prompts"]

    class_embeddings = []
    for class_name in classes:
        class_prompts = prompts[class_name]
        if args.encoder == "clip":
            emb = encode_with_clip(class_prompts, device=args.device)
        else:
            emb = encode_with_sentence_transformer(class_prompts, device=args.device)
        class_embeddings.append(emb.mean(dim=0))

    E = torch.stack(class_embeddings, dim=0)
    output = {
        "classes": classes,
        "E": E,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)


if __name__ == "__main__":
    main()
