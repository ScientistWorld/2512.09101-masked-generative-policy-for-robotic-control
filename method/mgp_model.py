"""Masked Generative Policy (MGP): action tokenizer, masked transformer, samplers.

Paper mapping
-------------
* Sec. 3.1  ``ActionTokenizer``: VQ-VAE over action sequences, residual 1-D
  conv encoder/decoder, two stride-2 stages (4 actions per token), EMA
  codebook updates with reset of inactive codes, L1 reconstruction plus a
  0.02-weighted commitment loss.
* Sec. 3.2  ``MaskedGenerativeTransformer``: observation (point cloud) and
  robot state are encoded by MLPs (DP3-style point encoder) into two condition
  features; action-token embeddings pass 2 cross-attention layers over the
  condition and 2 self-attention layers; outputs are token logits. Training
  masks a random subset of tokens with [MASK] and perturbs a fixed ratio of
  the rest (``corrupt_tokens``). Executed tokens (the history H_i of Eq. 4/6)
  carry an "executed" embedding and are never corrupted.
* Sec. 3.3  ``masked_sample``: parallel Gumbel-max sampling with
  confidence-based re-masking (two iterations) -- MGP-Short and the initial
  full-horizon prediction of MGP-Long.
* Sec. 3.4  ``atr_refine``: Adaptive Token Refinement with posterior-confidence
  estimation (Eq. 4-6): rescore unexecuted tokens under the new observation,
  re-mask the lowest-confidence ``mask_ratio`` of them and resample.
* Ablations (Sec. 4): ``regenerate_remaining`` is MGP-w/o SM (mask every
  remaining token at a replan); MGP-Full Seq never refines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


# --------------------------------------------------------------------------
# Stage 1: action tokenizer
# --------------------------------------------------------------------------
@dataclass
class TokenizerConfig:
    action_dim: int = 3
    hidden: int = 128
    code_dim: int = 16
    num_codes: int = 512
    down_stages: int = 2  # two stride-2 stages -> 4 actions per token
    ema_decay: float = 0.99

    @property
    def actions_per_token(self) -> int:
        return 2 ** self.down_stages


class ResBlock1d(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, 1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class ActionTokenizer(nn.Module):
    def __init__(self, cfg: TokenizerConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        enc = [nn.Conv1d(cfg.action_dim, h, 3, padding=1), nn.ReLU()]
        for _ in range(cfg.down_stages):
            enc += [nn.Conv1d(h, h, 4, stride=2, padding=1), ResBlock1d(h, 1), ResBlock1d(h, 3)]
        enc += [nn.Conv1d(h, cfg.code_dim, 3, padding=1)]
        self.encoder = nn.Sequential(*enc)
        dec = [nn.Conv1d(cfg.code_dim, h, 3, padding=1), nn.ReLU()]
        for _ in range(cfg.down_stages):
            dec += [ResBlock1d(h, 3), ResBlock1d(h, 1), nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(h, h, 3, padding=1)]
        dec += [nn.ReLU(), nn.Conv1d(h, cfg.action_dim, 3, padding=1)]
        self.decoder = nn.Sequential(*dec)
        self.register_buffer("codebook", torch.randn(cfg.num_codes, cfg.code_dim) * 0.1)
        self.register_buffer("ema_count", torch.ones(cfg.num_codes))
        self.register_buffer("ema_sum", self.codebook.clone())
        self.register_buffer("initialized", torch.zeros((), dtype=torch.long))

    def encode_latents(self, actions):
        return self.encoder(actions.transpose(1, 2)).transpose(1, 2)

    def quantize(self, z):
        flat = z.reshape(-1, z.shape[-1])
        dist = (
            flat.pow(2).sum(1, keepdim=True)
            - 2.0 * flat @ self.codebook.t()
            + self.codebook.pow(2).sum(1)[None, :]
        )
        idx = dist.argmin(1)
        q = self.codebook[idx].view_as(z)
        return q, idx.view(z.shape[:-1])

    @torch.no_grad()
    def ema_update(self, z, idx):
        k = self.cfg.num_codes
        flat = z.detach().reshape(-1, z.shape[-1])
        flat_idx = idx.reshape(-1)
        if int(self.initialized) == 0:
            pick = torch.randint(flat.shape[0], (k,), device=flat.device)
            self.codebook.copy_(flat[pick])
            self.ema_sum.copy_(flat[pick])
            self.ema_count.fill_(1.0)
            self.initialized.fill_(1)
            return
        decay = self.cfg.ema_decay
        counts = torch.bincount(flat_idx, minlength=k).to(flat.dtype)
        sums = torch.zeros_like(self.ema_sum).index_add_(0, flat_idx, flat)
        self.ema_count.mul_(decay).add_(counts, alpha=1.0 - decay)
        self.ema_sum.mul_(decay).add_(sums, alpha=1.0 - decay)
        total = self.ema_count.sum()
        smoothed = (self.ema_count + 1e-5) / (total + k * 1e-5) * total
        self.codebook.copy_(self.ema_sum / smoothed[:, None])
        dead = self.ema_count < 1e-2
        n_dead = int(dead.sum())
        if n_dead:
            pick = torch.randint(flat.shape[0], (n_dead,), device=flat.device)
            self.codebook[dead] = flat[pick]
            self.ema_sum[dead] = flat[pick]
            self.ema_count[dead] = 1.0

    def forward(self, actions):
        z = self.encode_latents(actions)
        q, idx = self.quantize(z)
        if self.training:
            self.ema_update(z, idx)
        commit = F.mse_loss(z, q.detach())
        q_st = z + (q - z).detach()
        recon = self.decoder(q_st.transpose(1, 2)).transpose(1, 2)
        return recon, commit, idx

    @torch.no_grad()
    def encode(self, actions):
        _, idx = self.quantize(self.encode_latents(actions))
        return idx

    @torch.no_grad()
    def decode(self, tokens):
        q = self.codebook[tokens.clamp(0, self.cfg.num_codes - 1)]
        return self.decoder(q.transpose(1, 2)).transpose(1, 2)


# --------------------------------------------------------------------------
# Stage 2: conditional masked generative transformer
# --------------------------------------------------------------------------
@dataclass
class MGTConfig:
    num_codes: int = 512
    num_tokens: int = 32
    hidden: int = 256
    heads: int = 4
    cross_layers: int = 2
    self_layers: int = 2
    dropout: float = 0.1
    point_dim: int = 6
    robot_dim: int = 3

    @property
    def mask_id(self) -> int:
        return self.num_codes


class PointEncoder(nn.Module):
    """DP3-style encoder: per-point MLP with LayerNorm, max-pool, projection."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 256), nn.LayerNorm(256), nn.ReLU(),
        )
        self.proj = nn.Sequential(nn.Linear(256, out_dim), nn.LayerNorm(out_dim))

    def forward(self, points):
        return self.proj(self.mlp(points).max(dim=1).values)


class CrossBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * hidden, hidden))

    def forward(self, x, cond):
        attended, _ = self.attn(self.norm_q(x), cond, cond, need_weights=False)
        x = x + attended
        return x + self.ff(self.norm_ff(x))


class MaskedGenerativeTransformer(nn.Module):
    def __init__(self, cfg: MGTConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.point_encoder = PointEncoder(cfg.point_dim, h)
        self.robot_encoder = nn.Sequential(nn.Linear(cfg.robot_dim, h), nn.GELU(), nn.Linear(h, h), nn.LayerNorm(h))
        self.token_embed = nn.Embedding(cfg.num_codes + 1, h)
        self.pos_embed = nn.Parameter(torch.randn(1, cfg.num_tokens, h) * 0.02)
        self.exec_embed = nn.Embedding(2, h)
        self.cross = nn.ModuleList([CrossBlock(h, cfg.heads, cfg.dropout) for _ in range(cfg.cross_layers)])
        layer = nn.TransformerEncoderLayer(
            h, cfg.heads, 4 * h, cfg.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.self_attn = nn.TransformerEncoder(layer, cfg.self_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(h)
        self.head = nn.Linear(h, cfg.num_codes)

    def encode_condition(self, points, robot):
        return torch.stack([self.point_encoder(points), self.robot_encoder(robot)], dim=1)

    def logits(self, tokens, executed, cond):
        n = tokens.shape[1]
        x = self.token_embed(tokens) + self.pos_embed[:, :n] + self.exec_embed(executed.long())
        for block in self.cross:
            x = block(x, cond)
        x = self.self_attn(x)
        return self.head(self.norm(x))

    def forward(self, tokens, executed, points, robot):
        return self.logits(tokens, executed, self.encode_condition(points, robot))


def corrupt_tokens(tokens, executed, mask_id: int, num_codes: int, perturb_prob: float = 0.1):
    """Mask a random (cosine-scheduled) share of unexecuted tokens, perturb some others."""
    b, n = tokens.shape
    dev = tokens.device
    ratio = torch.cos(torch.rand(b, 1, device=dev) * math.pi / 2.0)
    mask = (torch.rand(b, n, device=dev) < ratio) & ~executed
    noisy = tokens.masked_fill(mask, mask_id)
    perturb = (~mask) & (~executed) & (torch.rand(b, n, device=dev) < perturb_prob)
    noisy = torch.where(perturb, torch.randint(0, num_codes, (b, n), device=dev), noisy)
    return noisy


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------
def gumbel_argmax(logits, temperature: float, generator: torch.Generator):
    """Eq. 3. Noise is drawn on CPU so results do not depend on the device RNG."""
    u = torch.rand(logits.shape, generator=generator).clamp_(1e-9, 1.0 - 1e-9).to(logits.device)
    g = -torch.log(-torch.log(u))
    return (logits / max(temperature, 1e-6) + g).argmax(-1)


@torch.no_grad()
def masked_sample(mgt, cond, tokens, executed, iterations: int, remask_ratio: float, temperature: float, generator):
    """Parallel mask-and-refine sampling of every [MASK] position in ``tokens``."""
    mask_id = mgt.cfg.mask_id
    for it in range(iterations):
        logits = mgt.logits(tokens, executed, cond)
        sampled = gumbel_argmax(logits, temperature, generator)
        conf = logits.softmax(-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        is_mask = tokens == mask_id
        tokens = torch.where(is_mask, sampled, tokens)
        if it < iterations - 1:
            n_gen = int(is_mask.sum(1).max())
            k = int(math.ceil(n_gen * remask_ratio))
            if k == 0:
                break
            conf = conf.masked_fill(~is_mask, float("inf"))
            low = conf.topk(k, dim=1, largest=False).indices
            tokens = tokens.scatter(1, low, mask_id)
    return tokens


@torch.no_grad()
def initial_plan(mgt, cond, temperature: float, generator, iterations: int = 2, remask_ratio: float = 0.5):
    b = cond.shape[0]
    n = mgt.cfg.num_tokens
    tokens = torch.full((b, n), mgt.cfg.mask_id, dtype=torch.long, device=cond.device)
    executed = torch.zeros((b, n), dtype=torch.bool, device=cond.device)
    return masked_sample(mgt, cond, tokens, executed, iterations, remask_ratio, temperature, generator)


@torch.no_grad()
def atr_refine(mgt, cond, tokens, n_exec: int, refine_steps: int, mask_ratio: float, temperature: float, generator):
    """Adaptive Token Refinement with posterior-confidence estimation (Eq. 4-6)."""
    b, n = tokens.shape
    remaining = n - n_exec
    if remaining <= 0:
        return tokens
    executed = (torch.arange(n, device=tokens.device) < n_exec)[None, :].expand(b, n)
    k = max(1, int(math.ceil(remaining * mask_ratio)))
    for _ in range(refine_steps):
        logits = mgt.logits(tokens, executed, cond)
        conf = logits.softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        conf = conf.masked_fill(executed, float("inf"))
        low = conf.topk(k, dim=1, largest=False).indices
        masked = tokens.scatter(1, low, mgt.cfg.mask_id)
        sampled = gumbel_argmax(mgt.logits(masked, executed, cond), temperature, generator)
        tokens = tokens.scatter(1, low, sampled.gather(1, low))
    return tokens


@torch.no_grad()
def regenerate_remaining(mgt, cond, tokens, n_exec: int, temperature: float, generator, iterations: int = 2):
    """MGP-w/o SM ablation: mask every unexecuted token and regenerate it."""
    b, n = tokens.shape
    if n - n_exec <= 0:
        return tokens
    executed = (torch.arange(n, device=tokens.device) < n_exec)[None, :].expand(b, n)
    tokens = tokens.masked_fill(~executed, mgt.cfg.mask_id)
    return masked_sample(mgt, cond, tokens, executed, iterations, 0.5, temperature, generator)


def count_parameters(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())
