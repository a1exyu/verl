import torch
import torch.nn as nn


class TextFiLM(nn.Module):
    def __init__(self, feat_channels: int, text_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(text_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, feat_channels * 2),
        )

    def forward(self, feat: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        if text_emb.dim() == 1:
            text_emb = text_emb.unsqueeze(0)
        if text_emb.size(0) == 1 and feat.size(0) > 1:
            text_emb = text_emb.expand(feat.size(0), -1)
        params = self.mlp(text_emb)
        gamma, beta = params.chunk(2, dim=1)
        gamma = 1 + torch.tanh(gamma)
        beta = beta
        gamma = gamma.view(-1, feat.size(1), 1, 1)
        beta = beta.view(-1, feat.size(1), 1, 1)
        return feat * gamma + beta
