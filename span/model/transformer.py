from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from span.model.attention import CausalSelfAttention
from span.model.rope import rope_cos_sin


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int = 16384
    n_layers: int = 8
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1536
    max_context: int = 1025
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} is not divisible by n_heads={self.n_heads}"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        normed = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = CausalSelfAttention(config.d_model, config.n_heads)
        self.mlp_norm = RMSNorm(config.d_model, config.norm_eps)
        self.mlp = SwiGLU(config.d_model, config.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ):
        x = x + self.attn(self.attn_norm(x), cos, sin, attn_mask)
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        # Init: N(0, 0.02) for every Linear and the embedding (which is also the tied output head); RMSNorm weight = 1.
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return logits [B, P, V] from exactly one of input_ids [B, P] or inputs_embeds [B, P, d_model].

        position_ids: integer [P] or [B, P]; None means arange(P).
        attention_mask: bool [B, P, P] or [B, 1, P, P], True where query i may attend key j; it is
        combined with the causal mask. Precondition: its diagonal is True, so no query row is empty.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            if input_ids.dim() != 2:
                raise ValueError(
                    f"input_ids must be [B, P], got {tuple(input_ids.shape)}"
                )
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.dim() != 3 or inputs_embeds.shape[-1] != self.config.d_model:
            raise ValueError(
                f"inputs_embeds must be [B, P, {self.config.d_model}], got {tuple(inputs_embeds.shape)}"
            )
        batch, length, _ = inputs_embeds.shape
        if length > self.config.max_context:
            raise ValueError(
                f"sequence length {length} exceeds max_context={self.config.max_context}"
            )
        device = inputs_embeds.device

        if position_ids is None:
            position_ids = torch.arange(length, device=device)
        valid_dtype = position_ids.dtype in (torch.int32, torch.int64)
        if not valid_dtype or position_ids.shape not in ((length,), (batch, length)):
            raise ValueError(
                f"position_ids must be integer [P] or [B, P], got {position_ids.dtype} {tuple(position_ids.shape)}"
            )
        cos, sin = rope_cos_sin(
            position_ids, self.config.head_dim, self.config.rope_theta
        )

        mask = None
        if attention_mask is not None:
            if attention_mask.dtype != torch.bool:
                raise ValueError(
                    f"attention_mask must be bool, got {attention_mask.dtype}"
                )
            if attention_mask.dim() == 3:
                attention_mask = attention_mask[:, None]
            if attention_mask.shape != (batch, 1, length, length):
                raise ValueError(
                    f"attention_mask must be [B, P, P] or [B, 1, P, P], got {tuple(attention_mask.shape)}"
                )
            causal = torch.ones(length, length, dtype=torch.bool, device=device).tril()
            mask = attention_mask & causal

        hidden = inputs_embeds
        for block in self.blocks:
            hidden = block(hidden, cos, sin, mask)
        return F.linear(self.norm(hidden), self.embed_tokens.weight)
