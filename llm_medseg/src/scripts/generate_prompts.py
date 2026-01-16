import argparse
import json
from typing import Dict, List

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


DATASET_CLASSES = {
    "kvasir": ["background", "polyp"],
    "isic": ["background", "lesion"],
}


def build_prompt(class_name: str, num_prompts: int) -> str:
    return (
        "Generate a JSON array of {n} short descriptive prompts for the class '{cls}'. "
        "Each prompt should mention appearance, texture, boundary, or location cues. "
        "Return only the JSON array."
    ).format(n=num_prompts, cls=class_name)


def generate_prompts_for_class(
    model, tokenizer, class_name: str, num_prompts: int, max_new_tokens: int = 256
) -> List[str]:
    prompt = build_prompt(class_name, num_prompts)
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, top_p=0.9, temperature=0.8)
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(p) for p in parsed][:num_prompts]
    except json.JSONDecodeError:
        pass
    return [text]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASET_CLASSES.keys())
    parser.add_argument("--output", required=True)
    parser.add_argument("--num_prompts", type=int, default=20)
    parser.add_argument("--model", default="google/flan-t5-base")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    model.eval()

    classes = DATASET_CLASSES[args.dataset]
    prompt_bank: Dict[str, List[str]] = {}
    for class_name in classes:
        prompt_bank[class_name] = generate_prompts_for_class(model, tokenizer, class_name, args.num_prompts)

    output = {
        "classes": classes,
        "prompts": prompt_bank,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
