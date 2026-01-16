from typing import List

import torch


def encode_with_clip(prompts: List[str], device: str = "cpu") -> torch.Tensor:
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    model.eval()

    with torch.no_grad():
        tokens = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(device)
        outputs = model(**tokens)
        embeddings = outputs.pooler_output
    return embeddings.cpu()


def encode_with_sentence_transformer(prompts: List[str], device: str = "cpu") -> torch.Tensor:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    embeddings = model.encode(prompts, convert_to_tensor=True)
    return embeddings.cpu()
