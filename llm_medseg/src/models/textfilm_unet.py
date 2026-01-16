import torch
import torch.nn as nn

from .text_film import TextFiLM


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TextFiLMUNet(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 1, text_dim: int = 512, base_ch: int = 32) -> None:
        super().__init__()
        self.inc = ConvBlock(in_ch, base_ch)
        self.down1 = DownBlock(base_ch, base_ch * 2)
        self.down2 = DownBlock(base_ch * 2, base_ch * 4)
        self.down3 = DownBlock(base_ch * 4, base_ch * 8)
        self.down4 = DownBlock(base_ch * 8, base_ch * 16)

        self.up1 = UpBlock(base_ch * 16, base_ch * 8)
        self.up2 = UpBlock(base_ch * 8, base_ch * 4)
        self.up3 = UpBlock(base_ch * 4, base_ch * 2)
        self.up4 = UpBlock(base_ch * 2, base_ch)

        self.film1 = TextFiLM(base_ch * 8, text_dim)
        self.film2 = TextFiLM(base_ch * 4, text_dim)
        self.film3 = TextFiLM(base_ch * 2, text_dim)
        self.film4 = TextFiLM(base_ch, text_dim)

        self.outc = nn.Conv2d(base_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.film1(x, text_emb)
        x = self.up2(x, x3)
        x = self.film2(x, text_emb)
        x = self.up3(x, x2)
        x = self.film3(x, text_emb)
        x = self.up4(x, x1)
        x = self.film4(x, text_emb)
        return self.outc(x)
