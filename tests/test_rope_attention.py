import math

import pytest
import torch

from span.model import document_attention_mask
from span.model.attention import CausalSelfAttention
from span.model.rope import apply_rope, rope_cos_sin

HEAD_DIM = 16


def rotate(x, position):
    cos, sin = rope_cos_sin(torch.tensor([position]), HEAD_DIM, 10000.0)
    return apply_rope(x.view(1, 1, 1, HEAD_DIM), cos, sin).view(HEAD_DIM)


def test_rope_unit():
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(HEAD_DIM, generator=generator)
    k = torch.randn(HEAD_DIM, generator=generator)

    for position in [0, 3, 1000]:
        torch.testing.assert_close(rotate(q, position).norm(), q.norm())
    torch.testing.assert_close(rotate(q, 0), q)
    assert not torch.allclose(rotate(q, 3), q, atol=1e-3)

    for offset in [0, 2, 9]:
        dots = [torch.dot(rotate(q, m + offset), rotate(k, m)) for m in [0, 5, 13, 40]]
        for dot in dots[1:]:
            torch.testing.assert_close(dot, dots[0], atol=1e-5, rtol=0)


def test_rope_keeps_input_dtype():
    x = torch.randn(1, 2, 4, HEAD_DIM, dtype=torch.bfloat16)
    cos, sin = rope_cos_sin(torch.arange(4), HEAD_DIM, 10000.0)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    assert apply_rope(x, cos, sin).dtype == torch.bfloat16


def reference_attention(module, x, position_ids, mask):
    batch, length, width = x.shape
    heads = module.n_heads
    head_dim = width // heads

    def split(t):
        return t.view(batch, length, heads, head_dim).transpose(1, 2)

    q = split(x @ module.q_proj.weight.T)
    k = split(x @ module.k_proj.weight.T)
    v = split(x @ module.v_proj.weight.T)
    cos, sin = rope_cos_sin(position_ids, head_dim, 10000.0)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

    allowed = (
        torch.ones(length, length, dtype=torch.bool)
        .tril()
        .expand(batch, length, length)
    )
    if mask is not None:
        allowed = allowed & mask
    scores = q @ k.transpose(-1, -2) / math.sqrt(head_dim)
    scores = scores.masked_fill(~allowed[:, None], float("-inf"))
    out = scores.softmax(dim=-1) @ v
    return out.transpose(1, 2).reshape(batch, length, width) @ module.o_proj.weight.T


@pytest.mark.parametrize("with_doc_mask", [False, True])
def test_attention_matches_reference(with_doc_mask):
    torch.manual_seed(0)
    module = CausalSelfAttention(d_model=32, n_heads=4)
    batch, length = 2, 10
    x = torch.randn(batch, length, 32)
    position_ids = torch.arange(length).expand(batch, length)
    mask = None
    if with_doc_mask:
        doc_ids = torch.tensor([[0] * 4 + [1] * 6, [0] * 7 + [1] * 3])
        mask = document_attention_mask(doc_ids)
        position_ids = torch.tensor(
            [list(range(4)) + list(range(6)), list(range(7)) + list(range(3))]
        )
    cos, sin = rope_cos_sin(position_ids, 8, 10000.0)

    with torch.no_grad():
        attn_mask = None
        if mask is not None:
            causal = torch.ones(length, length, dtype=torch.bool).tril()
            attn_mask = (mask & causal)[:, None]
        actual = module(x, cos, sin, attn_mask)
        expected = reference_attention(module, x, position_ids, mask)
    torch.testing.assert_close(actual, expected)


def test_document_attention_mask_values():
    mask = document_attention_mask(torch.tensor([[0, 0, 1, 1, 1]]))
    expected = torch.tensor(
        [
            [1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask[0], expected)
