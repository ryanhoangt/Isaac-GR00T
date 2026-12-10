"""Auxiliary reconstruction of within-demo, per-camera frozen feature changes."""

import torch
from torch import nn

from gr00t.rag.global_context import sinusoidal_progress_encoding


class FeatureDeltaDecoder(nn.Module):
    def __init__(self, input_dim=2048, dim=512, heads=8, num_views=2, temporal_scale=1000.0):
        super().__init__()
        if min(input_dim, dim, heads, num_views) < 1 or dim % 2 or dim % heads:
            raise ValueError("Decoder dimensions must be positive, even, and divisible by heads")
        self.input_dim = input_dim
        self.dim = dim
        self.num_views = num_views
        self.temporal_scale = temporal_scale
        self.previous_projection = nn.Linear(input_dim, dim)
        self.view_embedding = nn.Embedding(num_views, dim)
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, input_dim))

    def forward(self, global_tokens, features, frame_progress, frame_mask=None):
        if features.ndim != 4 or features.shape[2:] != (self.num_views, self.input_dim):
            raise ValueError("Features must have shape [batch, time, views, input_dim]")
        batch_size, time = features.shape[:2]
        if global_tokens.ndim != 3 or global_tokens.shape[0] != batch_size or global_tokens.shape[-1] != self.dim:
            raise ValueError("Global tokens must match the decoder batch and hidden dimension")
        if frame_progress.shape != (batch_size, time):
            raise ValueError("Frame progress must have shape [batch, time]")
        if frame_mask is None:
            frame_mask = torch.ones((batch_size, time), dtype=torch.bool, device=features.device)
        if frame_mask.shape != (batch_size, time) or frame_mask.dtype != torch.bool:
            raise ValueError("Frame mask must be boolean with shape [batch, time]")
        source = features.detach().masked_fill(~frame_mask[:, :, None, None], 0)
        valid = frame_mask[:, 1:] & frame_mask[:, :-1]
        if time < 2 or not valid.any():
            zero = global_tokens.float().sum() * 0
            return {"delta_loss": zero, "delta_target_mse": zero.detach()}
        positions = frame_progress[:, 1:].masked_fill(~valid, 0)
        if not (torch.isfinite(positions) & (positions >= 0) & (positions <= 1)).all():
            raise ValueError("Valid target positions must be finite and in [0, 1]")
        query = self.previous_projection(source[:, :-1].to(dtype=self.previous_projection.weight.dtype))
        query = (
            query
            + sinusoidal_progress_encoding(positions, self.dim, self.temporal_scale).to(query.dtype)[:, :, None]
        )
        query = query + self.view_embedding.weight.to(query.dtype)[None, None]
        query = query.flatten(1, 2)
        context = self.context_norm(global_tokens.to(dtype=self.context_norm.weight.dtype))
        attended, _ = self.attention(self.query_norm(query), context, context, need_weights=False)
        prediction = self.output(query + attended).unflatten(1, (time - 1, self.num_views))
        # Differences and regression are FP32 even with BF16 cached descriptors.
        # Select valid within-demo transitions before either reduction.
        target = source[:, 1:].float() - source[:, :-1].float()
        error = (prediction.float()[valid] - target[valid]).square().mean()
        return {"delta_loss": error, "delta_target_mse": target[valid].square().mean()}
