"""An initially closed global cross-attention residual for the RA-VLA DiT."""

import torch
from torch import nn
from torch.nn import functional as F


class GatedGlobalCrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=512, attention_dim=512, heads=8):
        super().__init__()
        if min(query_dim, context_dim, attention_dim, heads) < 1 or attention_dim % heads:
            raise ValueError("Attention dimensions must be positive and attention_dim divisible by heads")
        self.query_dim = query_dim
        self.context_dim = context_dim
        self.heads = heads
        self.head_dim = attention_dim // heads
        self.query_norm = nn.LayerNorm(query_dim)
        self.context_norm = nn.LayerNorm(context_dim)
        self.to_q = nn.Linear(query_dim, attention_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, attention_dim * 2, bias=False)
        # Keep this projection nonzero: closing both it and the gate would
        # prevent the new attention branch from receiving an initial signal.
        self.to_out = nn.Linear(attention_dim, query_dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, hidden_states, global_tokens):
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.query_dim:
            raise ValueError("Hidden states must have shape [batch, sequence, query_dim]")
        if (
            global_tokens.ndim != 3
            or global_tokens.shape[0] != len(hidden_states)
            or global_tokens.shape[-1] != self.context_dim
            or global_tokens.shape[1] == 0
        ):
            raise ValueError("Global tokens must have shape [batch, nonempty sequence, context_dim]")
        global_tokens = global_tokens.to(device=hidden_states.device, dtype=self.context_norm.weight.dtype)
        q = self.to_q(self.query_norm(hidden_states))
        k, v = self.to_kv(self.context_norm(global_tokens)).chunk(2, dim=-1)

        def split_heads(tensor):
            return tensor.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            split_heads(q),
            split_heads(k),
            split_heads(v),
            dropout_p=0.0,
        )
        residual = self.to_out(attended.transpose(1, 2).flatten(2))
        return hidden_states + self.gate.tanh() * residual
