# LLM-TextFiLM-Seg (Course Project Template)

This project provides a **simple but effective** pipeline for medical image segmentation that combines:

1. **LLM-generated prompt banks** for each class (anatomy/lesion).
2. **Text encoders** (CLIP or sentence-transformers) to obtain class prototypes.
3. **TextFiLM conditioning** inside a U-Net-like network to guide feature learning.

The code is designed to be small, modular, and **fully runnable** with standard datasets such as **Kvasir-SEG** and **ISIC 2018 Task 1**.

---

## 1. Directory Structure

```
llm_medseg/
  README.md
  requirements.txt
  configs/
    kvasir_textfilm.yaml
    isic_textfilm.yaml
    baseline_unet.yaml
    baseline_deeplabv3p.yaml
    baseline_unetpp.yaml
    baseline_attunet.yaml
    baseline_segformer.yaml
  data/
  prompts/
  src/
    __init__.py
    utils/
      seed.py
      logger.py
      metrics.py
      losses.py
      ema.py
      checkpoint.py
    data/
      datasets.py
      transforms.py
      split.py
    models/
      baselines.py
      text_encoder.py
      text_film.py
      textfilm_unet.py
    scripts/
      generate_prompts.py
      encode_prompts.py
      train.py
      eval.py
      run_all_baselines.py
```

---

## 2. Data Layout

### Kvasir-SEG
```
llm_medseg/data/kvasir/
  images/
    *.jpg
  masks/
    *.png
```

### ISIC 2018 Task 1
```
llm_medseg/data/isic/
  images/
    *.jpg
  masks/
    *.png
```

Masks are binary (0 = background, 1 = foreground).

---

## 3. Install

```bash
cd llm_medseg
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Prompt Bank Generation

1. **Generate prompts** with an LLM (Flan-T5 by default):

```bash
python -m src.scripts.generate_prompts --dataset kvasir --output prompts/kvasir_prompts.json
python -m src.scripts.generate_prompts --dataset isic --output prompts/isic_prompts.json
```

2. **Encode prompts** into class prototypes (CLIP by default):

```bash
python -m src.scripts.encode_prompts --input prompts/kvasir_prompts.json --output prompts/kvasir_class_proto.pt
python -m src.scripts.encode_prompts --input prompts/isic_prompts.json --output prompts/isic_class_proto.pt
```

---

## 5. Training

### TextFiLM-UNet
```bash
python -m src.scripts.train --config configs/kvasir_textfilm.yaml
python -m src.scripts.train --config configs/isic_textfilm.yaml
```

### Baselines
```bash
python -m src.scripts.train --config configs/baseline_unet.yaml
```

---

## 6. Evaluation

```bash
python -m src.scripts.eval --config configs/kvasir_textfilm.yaml --checkpoint checkpoints/kvasir_textfilm_best.pt
```

---

## 7. Run All Baselines

```bash
python -m src.scripts.run_all_baselines --dataset kvasir
```

---

## 8. Configuration Fields

Each YAML config controls:

- `dataset.name`: kvasir or isic
- `dataset.root`: data path
- `dataset.img_size`: input size
- `dataset.split_seed`: random seed
- `model.name`: baseline or textfilm_unet
- `model.num_classes`: number of segmentation classes
- `train`: batch size, epochs, lr, optimizer
- `text_proto_path`: class prototype `.pt` for TextFiLM

See `configs/*.yaml` for working examples.
