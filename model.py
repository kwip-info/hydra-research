"""Hydra for independent training windows. Three shared paths, with per-token, per-factor routing."""
import torch
from torch import nn
from torch.nn import functional as F


class AttentionOp(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(attended.transpose(1, 2).reshape_as(x))


class GatedFFNOp(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


def scan(gain, value, initial=None):
    """Parallel affine prefix scan over time, optionally carrying a previous state."""
    if gain.shape != value.shape or gain.ndim != 3 or gain.size(1) == 0:
        raise ValueError("Expected matching [batch, time, state] tensors with nonempty time")
    if initial is not None:
        if initial.shape != gain[:, 0].shape:
            raise ValueError("Expected initial state [batch, state]")
        first = value[:, 0] + gain[:, 0] * initial
        value = torch.cat((first[:, None], value[:, 1:]), dim=1)
    stride = 1
    while stride < gain.size(1):
        tail = value[:, stride:] + gain[:, stride:] * value[:, :-stride]
        value = torch.cat((value[:, :stride], tail), dim=1)
        gain = torch.cat((gain[:, :stride], gain[:, stride:] * gain[:, :-stride]), dim=1)
        stride *= 2
    return value


class StateOp(nn.Module):
    def __init__(self, width, state):
        super().__init__()
        self.proj_in = nn.Linear(width, 3 * state)
        self.norm = nn.LayerNorm(state)
        self.proj_out = nn.Linear(state, width)
        self.log_base_decay = nn.Parameter(torch.empty(state).uniform_(-5, -1))

    def forward(self, x):
        gate, update, output_gate = self.proj_in(x).chunk(3, dim=-1)
        gain = (self.log_base_decay + gate).sigmoid()
        value = ((1 - gain) * update).float()
        value = scan(gain.float(), value)
        return self.proj_out(self.norm(value * output_gate.sigmoid()))


class Router(nn.Module):
    def __init__(self, width, factors, hidden):
        super().__init__()
        self.factors = factors
        self.proj = nn.Linear(width, factors * hidden)
        self.norm = nn.LayerNorm(hidden)
        self.logit = nn.Linear(hidden, 3)
        nn.init.zeros_(self.logit.weight)
        nn.init.zeros_(self.logit.bias)

    def forward(self, x):
        features = self.proj(x).unflatten(-1, (self.factors, -1))
        return self.logit(self.norm(features)).softmax(-1)


class FactorMix(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.gate = nn.Parameter(torch.tensor(-4.0))

    def forward(self, x):
        batch, length, factors, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch * length, factors, 3, 2, width // 2)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)) * (width // 2) ** -0.5
        mixed = (scores.softmax(-1) @ v).transpose(1, 2).reshape_as(x)
        return x + self.gate.sigmoid() * self.out_proj(mixed)


class HydraModel(nn.Module):
    paths = ("attention", "ffn", "state")

    def __init__(self, vocab_size=9, d_model=48, n_factors=2, n_heads=4, n_steps=3,
                 d_hidden=96, d_router=16, state_dim=24, max_seq_len=16, dropout=0.0):
        super().__init__()
        if min(n_heads, n_factors, n_steps, d_model, d_hidden, d_router, state_dim,
               vocab_size, max_seq_len) < 1:
            raise ValueError("Dimensions must be positive")
        if (n_heads % n_factors or d_model % n_heads or d_model % (2 * n_factors)
                or d_hidden % n_factors):
            raise ValueError("Incompatible head, factor or hidden widths")
        self.max_seq_len = max_seq_len
        self.factors = n_factors
        width = d_model // n_factors
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.ops = nn.ModuleList([AttentionOp(width, n_heads // n_factors),
                                  GatedFFNOp(width, d_hidden // n_factors), StateOp(width, state_dim)])
        self.routers = nn.ModuleList(Router(d_model, n_factors, d_router) for _ in range(n_steps))
        self.factor_mix = FactorMix(width)
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(n_steps))
        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)
        for layer in (self.token_emb, self.pos_emb, self.output_proj):
            nn.init.normal_(layer.weight, std=0.02)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, ids, *, disable=None, trace=False):
        """Zero one path without redistribution, or use uniform routing / no factor mixing."""
        if disable not in (None, "mix", "router", *self.paths):
            raise ValueError("Unknown ablation")
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.max_seq_len:
            raise ValueError("Expected [batch, time] within the context window")
        routes = []
        batch, length = ids.shape
        positions = torch.arange(length, device=ids.device)
        x = self.dropout(self.token_emb(ids) + self.pos_emb(positions))
        for norm, router in zip(self.norms, self.routers):
            h = norm(x)
            weights = router(h)
            if disable == "router":
                weights = torch.full_like(weights, 1 / 3)
            if trace:
                routes.append(weights.detach())
            weights = weights.transpose(1, 2).unsqueeze(-2)
            factors = h.unflatten(-1, (self.factors, -1)).transpose(1, 2)
            flat = factors.reshape(batch * self.factors, length, -1)
            paths = torch.stack([
                torch.zeros_like(flat) if name == disable else op(flat)
                for name, op in zip(self.paths, self.ops)
            ], dim=-1)
            paths = paths.unflatten(0, (batch, self.factors))
            blended = (paths * weights).sum(-1).transpose(1, 2)
            mixed = blended if disable == "mix" else self.factor_mix(blended)
            x = x + self.dropout(mixed.reshape_as(x))
        logits = self.output_proj(self.final_norm(x))
        return (logits, torch.stack(routes)) if trace else logits
