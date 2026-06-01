from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class MGPConfig:
    action_dim: int = 3
    obs_dim: int = 16
    horizon: int = 32
    actions_per_token: int = 4
    code_dim: int = 32
    num_codes: int = 64
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers: int = 4

    @property
    def num_tokens(self) -> int:
        return self.horizon // self.actions_per_token

    @property
    def mask_id(self) -> int:
        return self.num_codes

    @property
    def vocab_size(self) -> int:
        return self.num_codes + 1


class ActionTokenizer(nn.Module):
    """VQ-VAE action tokenizer with strided Conv1D encoder/decoder."""

    def __init__(self, cfg: MGPConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Conv1d(cfg.action_dim, cfg.hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(cfg.hidden_dim, cfg.hidden_dim, cfg.actions_per_token, stride=cfg.actions_per_token),
            nn.ReLU(),
            nn.Conv1d(cfg.hidden_dim, cfg.code_dim, 1),
        )
        self.codebook = nn.Embedding(cfg.num_codes, cfg.code_dim)
        self.codebook.weight.requires_grad_(False)
        self.register_buffer("ema_count", torch.zeros(cfg.num_codes))
        self.register_buffer("ema_weight", self.codebook.weight.detach().clone())
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(cfg.code_dim, cfg.hidden_dim, cfg.actions_per_token, stride=cfg.actions_per_token),
            nn.ReLU(),
            nn.Conv1d(cfg.hidden_dim, cfg.hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(cfg.hidden_dim, cfg.action_dim, 1),
        )

    def encode_latents(self, actions: torch.Tensor) -> torch.Tensor:
        return self.encoder(actions.transpose(1, 2)).transpose(1, 2)

    def quantize(self, z: torch.Tensor):
        distances = (
            z.pow(2).sum(-1, keepdim=True)
            - 2 * z @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(-1)
        )
        idx = distances.argmin(dim=-1)
        q = self.codebook(idx)
        return q, idx

    @torch.no_grad()
    def update_codebook_ema(self, z: torch.Tensor, idx: torch.Tensor, decay: float = 0.99, eps: float = 1e-5) -> None:
        flat_z = z.detach().reshape(-1, self.cfg.code_dim)
        flat_idx = idx.detach().reshape(-1)
        counts = torch.bincount(flat_idx, minlength=self.cfg.num_codes).to(flat_z.dtype)
        sums = torch.zeros_like(self.ema_weight)
        sums.index_add_(0, flat_idx, flat_z)

        self.ema_count.mul_(decay).add_(counts, alpha=1.0 - decay)
        self.ema_weight.mul_(decay).add_(sums, alpha=1.0 - decay)

        used = self.ema_count > eps
        updated = self.codebook.weight.detach().clone()
        updated[used] = self.ema_weight[used] / self.ema_count[used].unsqueeze(1).clamp_min(eps)

        inactive = ~used
        if inactive.any() and flat_z.numel() > 0:
            replacement = flat_z[torch.randint(flat_z.shape[0], (int(inactive.sum().item()),), device=flat_z.device)]
            updated[inactive] = replacement
            self.ema_weight[inactive] = replacement
            self.ema_count[inactive] = 1.0

        self.codebook.weight.copy_(updated)

    def forward(self, actions: torch.Tensor):
        z = self.encode_latents(actions)
        q, idx = self.quantize(z)
        if self.training:
            self.update_codebook_ema(z, idx)
        q_st = z + (q - z).detach()
        recon = self.decoder(q_st.transpose(1, 2)).transpose(1, 2)
        return recon, z, q, idx

    def encode(self, actions: torch.Tensor) -> torch.Tensor:
        z = self.encode_latents(actions)
        _, idx = self.quantize(z)
        return idx

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.clamp(0, self.cfg.num_codes - 1)
        q = self.codebook(tokens)
        return self.decoder(q.transpose(1, 2)).transpose(1, 2)


class MaskedGenerativeTransformer(nn.Module):
    """Conditional masked transformer over action tokens.

    The paper's MGT first lets action-token embeddings attend to observation
    embeddings, then applies self-attention across the action sequence.  This
    keeps the implementation distinct from an autoregressive policy and from a
    generic encoder with a single prepended condition token.
    """

    def __init__(self, cfg: MGPConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, cfg.num_tokens, cfg.hidden_dim) * 0.02)
        self.obs_proj = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim * 2),
        )
        self.cross_layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attn": nn.MultiheadAttention(cfg.hidden_dim, cfg.num_heads, dropout=0.1, batch_first=True),
                        "norm1": nn.LayerNorm(cfg.hidden_dim),
                        "ff": nn.Sequential(
                            nn.Linear(cfg.hidden_dim, cfg.hidden_dim * 4),
                            nn.GELU(),
                            nn.Dropout(0.1),
                            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
                        ),
                        "norm2": nn.LayerNorm(cfg.hidden_dim),
                    }
                )
                for _ in range(2)
            ]
        )
        self_layers = max(1, cfg.num_layers - 2)
        self_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.self_transformer = nn.TransformerEncoder(self_layer, num_layers=self_layers)
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.head = nn.Linear(cfg.hidden_dim, cfg.num_codes)

    def forward(self, tokens: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        x = self.token_embed(tokens) + self.pos_embed
        cond = self.obs_proj(obs).reshape(obs.shape[0], 2, self.cfg.hidden_dim)
        for layer in self.cross_layers:
            attended, _ = layer["attn"](query=x, key=cond, value=cond, need_weights=False)
            x = layer["norm1"](x + attended)
            x = layer["norm2"](x + layer["ff"](x))
        h = self.self_transformer(x)
        return self.head(self.norm(h))


def corrupt_tokens(tokens: torch.Tensor, mask_id: int, num_codes: int, min_mask: float = 0.35):
    bsz, n = tokens.shape
    ratio = min_mask + (1.0 - min_mask) * torch.rand(bsz, 1, device=tokens.device)
    mask = torch.rand(bsz, n, device=tokens.device) < ratio
    noisy = tokens.clone()
    noisy[mask] = mask_id
    perturb = (~mask) & (torch.rand(bsz, n, device=tokens.device) < 0.1)
    noisy[perturb] = torch.randint(0, num_codes, (int(perturb.sum().item()),), device=tokens.device)
    return noisy


@torch.no_grad()
def gumbel_sample(logits: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
    g = -torch.log(-torch.log(u))
    return ((logits / max(temperature, 1e-6)) + g).argmax(dim=-1)


@torch.no_grad()
def greedy_sample(logits: torch.Tensor) -> torch.Tensor:
    return logits.argmax(dim=-1)


@torch.no_grad()
def mgp_short_sample(
    model: MaskedGenerativeTransformer,
    obs: torch.Tensor,
    refine_steps: int = 2,
    stochastic: bool = True,
) -> torch.Tensor:
    cfg = model.cfg
    tokens = torch.full((obs.shape[0], cfg.num_tokens), cfg.mask_id, dtype=torch.long, device=obs.device)
    for step in range(refine_steps):
        logits = model(tokens, obs)
        probs = logits.softmax(-1)
        sampled = gumbel_sample(logits) if stochastic else greedy_sample(logits)
        conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        tokens = sampled
        if step < refine_steps - 1:
            remask_count = max(1, math.ceil(cfg.num_tokens * 0.5))
            low = conf.topk(remask_count, largest=False).indices
            tokens.scatter_(1, low, cfg.mask_id)
    return tokens


@torch.no_grad()
def mgp_long_refine(
    model: MaskedGenerativeTransformer,
    obs: torch.Tensor,
    obs_sequence: torch.Tensor | None = None,
    execute_tokens: int = 1,
    actions_per_stage: int | None = None,
    mask_ratio: float = 0.7,
    refine_steps: int = 1,
    stochastic: bool = True,
) -> torch.Tensor:
    cfg = model.cfg
    tokens = mgp_short_sample(model, obs, refine_steps=2, stochastic=stochastic)
    executed = 0
    while executed < cfg.num_tokens:
        next_executed = min(cfg.num_tokens, executed + execute_tokens)
        if next_executed >= cfg.num_tokens:
            break
        executed = next_executed
        current_obs = obs
        if obs_sequence is not None:
            if actions_per_stage is None:
                actions_per_stage = cfg.actions_per_token
            stage_idx = min(
                obs_sequence.shape[1] - 1,
                (executed * cfg.actions_per_token) // actions_per_stage,
            )
            current_obs = obs_sequence[:, stage_idx]
        for _ in range(refine_steps):
            logits = model(tokens, current_obs)
            probs = logits.softmax(-1)
            token_probs = probs.gather(-1, tokens.clamp(0, cfg.num_codes - 1).unsqueeze(-1)).squeeze(-1)
            remaining = torch.arange(executed, cfg.num_tokens, device=obs.device)
            remask_count = max(1, math.ceil(len(remaining) * mask_ratio))
            local_low = token_probs[:, executed:].topk(remask_count, largest=False).indices + executed
            refined = tokens.clone()
            refined.scatter_(1, local_low, cfg.mask_id)
            new_logits = model(refined, current_obs)
            new_tokens = gumbel_sample(new_logits) if stochastic else greedy_sample(new_logits)
            tokens.scatter_(1, local_low, new_tokens.gather(1, local_low))
    return tokens
