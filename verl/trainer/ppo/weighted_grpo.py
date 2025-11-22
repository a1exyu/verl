# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utility helpers for Weighted GRPO sample weighting."""

from collections.abc import Sequence
from typing import Any

import torch

__all__ = ["build_group_ids_tensor", "normalize_group_weights"]


def build_group_ids_tensor(uids: Sequence[Any], device: torch.device) -> torch.Tensor:
    """Convert arbitrary uid labels into dense integer group ids."""

    if len(uids) == 0:
        return torch.empty(0, dtype=torch.long, device=device)

    mapping: dict[str, int] = {}
    group_ids = torch.empty(len(uids), dtype=torch.long, device=device)
    for idx, uid in enumerate(uids):
        key = str(uid)
        gid = mapping.setdefault(key, len(mapping))
        group_ids[idx] = gid
    return group_ids


def normalize_group_weights(
    scores: torch.Tensor, group_ids: torch.Tensor, temperature: float, epsilon: float = 0.0
) -> torch.Tensor:
    """Apply group-wise softmax with temperature and optional uniform clamping."""

    if scores.numel() == 0:
        return scores

    tau = max(temperature, 1e-4)
    weights = torch.zeros_like(scores)
    unique_ids = torch.unique(group_ids, sorted=False)
    for gid in unique_ids.tolist():
        mask = group_ids == gid
        group_scores = scores[mask]
        if group_scores.numel() == 1:
            group_weights = torch.ones_like(group_scores)
        else:
            logits = group_scores / tau
            logits = logits - logits.max()
            group_weights = torch.softmax(logits, dim=0)
            if epsilon > 0:
                uniform = torch.full_like(group_weights, 1.0 / group_weights.numel())
                diff = group_weights - uniform
                max_dev = diff.abs().max()
                if max_dev > epsilon:
                    group_weights = uniform + diff * (epsilon / max_dev)
        weights[mask] = group_weights
    return weights
