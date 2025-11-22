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

"""Reusable actor side components."""

from torch import nn

__all__ = ["SampleWeightHead"]


class SampleWeightHead(nn.Module):
    """Two-layer MLP that maps hidden states to scalar weighting logits."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.0, layer_norm_eps: float = 1e-5):
        super().__init__()
        self.proj_in = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(hidden_dim, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)
        self.proj_out = nn.Linear(hidden_dim, 1)

    def forward(self, hidden_states):
        x = self.proj_in(hidden_states)
        x = self.activation(x)
        x = self.norm(x)
        x = self.dropout(x)
        return self.proj_out(x)
