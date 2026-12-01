import torch
import torch.nn.functional as F
from torch import nn

from span.model.rope import apply_rope


def document_attention_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Block-diagonal mask [B, P, P]: True where query and key share a document id. Callers add causality."""
    return doc_ids[:, :, None] == doc_ids[:, None, :]


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """attn_mask=None is pure causal; otherwise a bool [B, 1, P, P] mask that already includes causality."""
        batch, length, width = x.shape

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(heads(self.q_proj(x)), cos, sin)
        k = apply_rope(heads(self.k_proj(x)), cos, sin)
        v = heads(self.v_proj(x))
        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, width))
