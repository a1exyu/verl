from copy import deepcopy

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = deepcopy(model).eval()
        for param in self.shadow.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for s_param, param in zip(self.shadow.parameters(), model.parameters(), strict=True):
            s_param.data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def state_dict(self) -> dict:
        return self.shadow.state_dict()
