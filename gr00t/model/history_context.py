"""Project causal FrameSamp features into an action policy's context stream."""

import copy

import torch
from torch import nn

from gr00t.data.memory_config import validate_memory_config
from gr00t.data.memory_transform import MEMORY_KEYS


class FrameSampContext(nn.Module):
    """Trainable feature/position projection; frozen cached vision stays detached."""

    def __init__(self, config, output_dim):
        super().__init__()
        self.config = copy.deepcopy(validate_memory_config(config))
        spec = self.config["memory_feature"]
        self.image_projection = nn.Linear(spec["img"]["input_dim"], output_dim)
        self.position_projection = (
            nn.Linear(spec["pos"]["input_dim"], output_dim, bias=False) if self.config["use_pos_emb"] else None
        )
        self.norm = nn.LayerNorm(output_dim)
        self.history_type = nn.Parameter(torch.empty(output_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.image_projection.weight)
        nn.init.zeros_(self.image_projection.bias)
        if self.position_projection is not None:
            nn.init.xavier_uniform_(self.position_projection.weight)
        self.norm.reset_parameters()
        nn.init.normal_(self.history_type, std=0.02)

    def forward(self, context, context_mask, inputs):
        if set(MEMORY_KEYS) - inputs.keys():
            raise ValueError("History policy requires all FrameSamp input fields")
        device, dtype = context.device, context.dtype
        images, positions, valid = (torch.as_tensor(inputs[key], device=device) for key in MEMORY_KEYS)
        spec = self.config["memory_feature"]
        if (
            context.ndim != 3
            or context.shape[-1] != self.image_projection.out_features
            or context_mask.shape != context.shape[:2]
            or images.ndim != 3
            or images.shape[0] != len(context)
            or images.shape[-1] != spec["img"]["input_dim"]
            or positions.shape != (*images.shape[:2], spec["pos"]["input_dim"])
            or valid.shape != images.shape[:2]
            or valid.dtype != torch.bool
            or images.shape[1] > self.config["budget"]
        ):
            raise ValueError("History/context shapes or mask dtype disagree with policy configuration")
        if not valid.any(-1).all() or not context_mask.bool().any(-1).all():
            raise ValueError("Every policy observation needs valid current and history tokens")
        images = images.detach().to(dtype).masked_fill(~valid[..., None], 0)
        positions = positions.detach().to(dtype).masked_fill(~valid[..., None], 0)
        if not torch.isfinite(images).all() or not torch.isfinite(positions).all():
            raise ValueError("Observed policy history must be finite")
        history = self.image_projection(images)
        if self.position_projection is not None:
            history = history + self.position_projection(positions)
        history = (self.norm(history) + self.history_type).masked_fill(~valid[..., None], 0)
        return torch.cat([context, history], dim=1), torch.cat([context_mask.bool(), valid], dim=1)
