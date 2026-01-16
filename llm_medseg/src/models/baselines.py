from typing import Any

import torch
import torch.nn as nn


class SegFormerWrapper(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 3) -> None:
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        config = SegformerConfig(
            num_labels=num_classes,
            num_channels=in_channels,
            decoder_hidden_size=256,
        )
        self.model = SegformerForSemanticSegmentation(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=x)
        logits = outputs.logits
        if logits.shape[-2:] != x.shape[-2:]:
            logits = nn.functional.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits


def build_model(name: str, num_classes: int, in_channels: int = 3) -> nn.Module:
    name = name.lower()
    if name == "unet":
        import segmentation_models_pytorch as smp

        return smp.Unet(encoder_name="resnet34", in_channels=in_channels, classes=num_classes)
    if name == "attunet":
        import segmentation_models_pytorch as smp

        return smp.Unet(encoder_name="resnet34", in_channels=in_channels, classes=num_classes, decoder_attention_type="scse")
    if name == "unetpp":
        import segmentation_models_pytorch as smp

        return smp.UnetPlusPlus(encoder_name="resnet34", in_channels=in_channels, classes=num_classes)
    if name == "deeplabv3p":
        import segmentation_models_pytorch as smp

        return smp.DeepLabV3Plus(encoder_name="resnet50", in_channels=in_channels, classes=num_classes)
    if name == "segformer":
        return SegFormerWrapper(num_classes=num_classes, in_channels=in_channels)

    raise ValueError(f"Unknown model name: {name}")
