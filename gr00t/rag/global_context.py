"""Compress a complete support demonstration into global task tokens.

The Perceiver attention/FFN pattern is adapted from Phil Wang's
lucidrains/flamingo-pytorch (MIT; see LICENSE.flamingo). This version treats all
time/view descriptors as one context and masks variable-length demo padding.
It does not modify RA-VLA's action head or cache trainable global tokens.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def sinusoidal_progress_encoding(progress, dim, scale=1000.0):
    """Encode normalized demo positions with phases always computed in FP32."""
    frequencies = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32, device=progress.device) * (-math.log(10000.0) / dim)
    )
    phase = progress.float()[..., None] * scale * frequencies
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


def collate_global_demonstrations(demonstrations):
    """Batch step-1 demo records in caller order, without mixing demonstrations.

    Returns keyword arguments for GlobalTaskPerceiver.forward. Frame progress
    comes from the cache's original frame indices, not a new padded linspace.
    Camera order is the cache order: external, then wrist.
    """
    if not demonstrations:
        raise ValueError("At least one demonstration is required")
    features = [demo["features"] for demo in demonstrations]
    progress = [demo["frame_progress"] for demo in demonstrations]
    first = features[0]
    if first.ndim != 3:
        raise ValueError("Demo features must have shape [time, views, input_dim]")
    for x, p in zip(features, progress):
        if x.ndim != 3 or len(x) == 0 or x.shape[1:] != first.shape[1:]:
            raise ValueError("Nonempty demos must share camera count and feature dimension")
        if x.dtype != first.dtype or x.device != first.device or p.device != first.device:
            raise ValueError("Demo tensors must share a feature dtype and device")
        if p.shape != (len(x),):
            raise ValueError("Frame progress must have one value per sampled frame")
    padded = pad_sequence(features, batch_first=True)
    lengths = torch.tensor([len(x) for x in features], device=first.device)
    return {
        "features": padded,
        "frame_progress": pad_sequence(progress, batch_first=True),
        "frame_mask": torch.arange(padded.shape[1], device=first.device)[None, :] < lengths[:, None],
    }


class _PerceiverAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.context_norm = nn.LayerNorm(dim)
        self.latent_norm = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, context, latents, context_mask):
        context = self.context_norm(context)
        normalized_latents = self.latent_norm(latents)
        # Flamingo's resampler lets latents also attend to one another. This is
        # internal to the compressor, independent of action-head conditioning.
        kv_input = torch.cat((context, normalized_latents), dim=1)
        key_mask = torch.cat(
            (context_mask, torch.ones(latents.shape[:2], dtype=torch.bool, device=latents.device)), dim=1
        )
        q = self.to_q(normalized_latents)
        k, v = self.to_kv(kv_input).chunk(2, dim=-1)

        def split_heads(tensor):
            return tensor.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            split_heads(q),
            split_heads(k),
            split_heads(v),
            attn_mask=key_mask[:, None, None, :],
            dropout_p=0.0,
        )
        return self.to_out(out.transpose(1, 2).flatten(2))


class GlobalTaskPerceiver(nn.Module):
    """[B, T, V, input_dim] -> one [B, num_latents, dim] set per demo.

    frame_progress: [B, T] normalized original demo positions in [0, 1].
    frame_mask: optional boolean [B, T], True for real frames. Padding is
    ignored even when its features or positions contain NaNs. Empty demos
    are rejected. No dropout or demonstration swapping is applied.
    """

    def __init__(
        self,
        input_dim=2048,
        dim=512,
        num_latents=16,
        depth=2,
        heads=8,
        num_views=2,
        ff_mult=4,
        temporal_scale=1000.0,
    ):
        super().__init__()
        if min(input_dim, dim, num_latents, depth, heads, num_views, ff_mult) < 1:
            raise ValueError("Perceiver dimensions and depth must be positive")
        if dim % heads or dim % 2:
            raise ValueError("Hidden dimension must be even and divisible by heads")
        if not math.isfinite(temporal_scale) or temporal_scale <= 0:
            raise ValueError("temporal_scale must be finite and positive")
        self.input_dim = input_dim
        self.dim = dim
        self.num_latents = num_latents
        self.num_views = num_views
        self.temporal_scale = temporal_scale
        self.input_projection = nn.Linear(input_dim, dim)
        self.view_embedding = nn.Embedding(num_views, dim)
        self.latents = nn.Parameter(torch.randn(num_latents, dim))
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _PerceiverAttention(dim, heads),
                        nn.Sequential(
                            nn.LayerNorm(dim),
                            nn.Linear(dim, dim * ff_mult, bias=False),
                            nn.GELU(),
                            nn.Linear(dim * ff_mult, dim, bias=False),
                        ),
                    ]
                )
                for _ in range(depth)
            ]
        )
        self.output_norm = nn.LayerNorm(dim)

    def temporal_encoding(self, progress):
        # Compute phases in FP32 even under BF16/autocast. Scaling normalized
        # positions preserves useful phase differences for short demos too.
        return sinusoidal_progress_encoding(progress, self.dim, self.temporal_scale)

    def forward(self, features, frame_progress, frame_mask=None):
        if features.ndim != 4 or features.shape[2:] != (self.num_views, self.input_dim):
            raise ValueError("Features must have shape [batch, time, num_views, input_dim]")
        batch_size, time = features.shape[:2]
        if batch_size == 0 or time == 0 or not features.is_floating_point():
            raise ValueError("Features must be a nonempty floating-point tensor")
        if frame_progress.shape != (batch_size, time):
            raise ValueError("Frame progress must have shape [batch, time]")
        if frame_mask is None:
            frame_mask = torch.ones((batch_size, time), dtype=torch.bool, device=features.device)
        if frame_mask.shape != (batch_size, time) or frame_mask.dtype != torch.bool:
            raise ValueError("Frame mask must be boolean with shape [batch, time]")
        frame_mask = frame_mask.to(features.device)
        if not frame_mask.any(dim=1).all():
            raise ValueError("Each demonstration must contain at least one valid frame")
        progress = frame_progress.to(device=features.device, dtype=torch.float32).masked_fill(~frame_mask, 0)
        if not (torch.isfinite(progress) & (progress >= 0) & (progress <= 1)).all():
            raise ValueError("Valid frame progress must be finite and in [0, 1]")

        # Sanitize before the trainable projection: masking only attention
        # logits would still allow padded NaNs to contaminate weight gradients.
        features = features.masked_fill(~frame_mask[:, :, None, None], 0)
        context = self.input_projection(features.to(dtype=self.input_projection.weight.dtype))
        context = context + self.temporal_encoding(progress).to(context.dtype)[:, :, None, :]
        context = context + self.view_embedding.weight.to(context.dtype)[None, None, :, :]
        context = context.flatten(1, 2)  # One sequence spans the entire demo's time and views.
        context_mask = frame_mask[:, :, None].expand(-1, -1, self.num_views).flatten(1)
        latents = self.latents.to(context.dtype)[None, :, :].expand(batch_size, -1, -1)
        for attention, feed_forward in self.layers:
            latents = latents + attention(context, latents, context_mask)
            latents = latents + feed_forward(latents)
        return self.output_norm(latents)
