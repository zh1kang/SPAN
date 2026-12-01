import pytest
import torch
import torch.nn.functional as F

from span.grouping import group_ids_from_lengths, pool_embeddings

V, D = 16, 8


def masked_concat(ids, mask):
    return [ids[b][mask[b]].tolist() for b in range(ids.shape[0])]


def test_group_ids_from_lengths_coverage():
    tokens = torch.tensor(
        [[10, 11, 12, 13, 14, 15, 16, 17], [20, 21, 22, 23, 24, 25, 26, 27]]
    )
    lengths = torch.tensor([[3, 1, 2, 2], [1, 1, 4, 2]])
    ids, mask = group_ids_from_lengths(tokens, lengths, smax=4, pad_id=7)

    assert ids.shape == mask.shape == (2, 4, 4)
    assert ids.dtype == torch.long and mask.dtype == torch.bool
    assert masked_concat(ids, mask) == tokens.tolist()
    assert torch.equal(mask.sum(-1), lengths)
    assert (ids[~mask] == 7).all()
    assert ids[0, 0].tolist() == [10, 11, 12, 7]
    assert ids[1, 2].tolist() == [22, 23, 24, 25]

    singleton_ids, singleton_mask = group_ids_from_lengths(
        tokens, torch.ones(2, 8, dtype=torch.long), smax=1
    )
    assert torch.equal(singleton_ids[..., 0], tokens) and singleton_mask.all()

    whole_ids, whole_mask = group_ids_from_lengths(
        tokens, torch.full((2, 1), 8), smax=8
    )
    assert torch.equal(whole_ids[:, 0], tokens) and whole_mask.all()


@pytest.mark.parametrize(
    "tokens, lengths, smax, pad_id",
    [
        (torch.arange(4)[None], torch.tensor([[0, 2, 2]]), 4, 0),
        (torch.arange(4)[None], torch.tensor([[3, 1]]), 2, 0),
        (torch.arange(4)[None], torch.tensor([[1, 2]]), 4, 0),
        (torch.arange(4)[None], torch.tensor([[2.0, 2.0]]), 4, 0),
        (torch.arange(4)[None], torch.tensor([[2, 2], [2, 2]]), 4, 0),
        (torch.arange(4).float()[None], torch.tensor([[2, 2]]), 4, 0),
        (torch.arange(4), torch.tensor([[2, 2]]), 4, 0),
        (torch.arange(4)[None], torch.tensor([[2, 2]]), 0, 0),
        (torch.arange(4)[None], torch.tensor([[2, 2]]), 4, -1),
    ],
    ids=[
        "length_zero",
        "length_above_smax",
        "row_sum_not_T",
        "float_lengths",
        "batch_mismatch",
        "float_tokens",
        "tokens_not_2d",
        "smax_zero",
        "negative_pad",
    ],
)
def test_group_ids_from_lengths_validation(tokens, lengths, smax, pad_id):
    with pytest.raises(ValueError):
        group_ids_from_lengths(tokens, lengths, smax=smax, pad_id=pad_id)


def weight_fp32(seed=0):
    return torch.randn(V, D, generator=torch.Generator().manual_seed(seed))


# Group 0 repeats id 3; pad id 0 appears as a real token in group 1 and in masked slots.
GROUP_IDS = torch.tensor([[[3, 3, 5, 0], [0, 9, 0, 0], [12, 0, 0, 0]]])
GROUP_MASK = torch.tensor(
    [
        [
            [True, True, True, False],
            [True, True, False, False],
            [True, False, False, False],
        ]
    ]
)


def explicit_pool(weight, ids, mask, power):
    out = torch.zeros(*ids.shape[:2], weight.shape[1], dtype=torch.float32)
    for b in range(ids.shape[0]):
        for j in range(ids.shape[1]):
            rows = [
                weight[v].float()
                for v, keep in zip(ids[b, j].tolist(), mask[b, j].tolist())
                if keep
            ]
            out[b, j] = sum(rows) / len(rows) ** power
    return out


def test_pool_mean_matches_explicit_average():
    weight = weight_fp32()
    pooled = pool_embeddings(weight, GROUP_IDS, GROUP_MASK, mode="mean")
    assert pooled.shape == (1, 3, D) and pooled.dtype == torch.float32
    torch.testing.assert_close(
        pooled, explicit_pool(weight, GROUP_IDS, GROUP_MASK, 1.0), atol=1e-6, rtol=0
    )
    # The repeated id carries twice the mass of the single id.
    torch.testing.assert_close(
        pooled[0, 0], (2 * weight[3] + weight[5]) / 3, atol=1e-6, rtol=0
    )


def test_pool_sqrt_matches_explicit():
    weight = weight_fp32()
    pooled = pool_embeddings(weight, GROUP_IDS, GROUP_MASK, mode="sqrt")
    torch.testing.assert_close(
        pooled, explicit_pool(weight, GROUP_IDS, GROUP_MASK, 0.5), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("mode", ["mean", "sqrt"])
def test_pool_ignores_padding_values(mode):
    weight = weight_fp32()
    other = GROUP_IDS.masked_fill(~GROUP_MASK, 15)
    assert not torch.equal(other, GROUP_IDS)
    assert torch.equal(
        pool_embeddings(weight, GROUP_IDS, GROUP_MASK, mode=mode),
        pool_embeddings(weight, other, GROUP_MASK, mode=mode),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["mean", "sqrt"])
def test_pool_singleton_equals_lookup(dtype, mode):
    weight = weight_fp32().to(dtype)
    ids = torch.randint(0, V, (2, 5, 1), generator=torch.Generator().manual_seed(1))
    pooled = pool_embeddings(
        weight, ids, torch.ones_like(ids, dtype=torch.bool), mode=mode
    )
    assert pooled.dtype == dtype
    assert torch.equal(pooled, F.embedding(ids[..., 0], weight))


def test_pool_bf16_accumulates_in_fp32():
    # Integer-valued rows: FP32 sums are exact; a BF16 sum rounds 255 + 3 + 3 = 261 to 260.
    generator = torch.Generator().manual_seed(2)
    weight = torch.randint(-8, 8, (V, D), generator=generator).float()
    weight[1], weight[2] = 255.0, 3.0
    weight = weight.to(torch.bfloat16)
    ids = torch.tensor([[[1, 2, 2, 0], [3, 3, 5, 0], [7, 8, 9, 10]]])
    mask = torch.tensor(
        [[[True, True, True, False], [True, True, True, False], [True] * 4]]
    )

    pooled = pool_embeddings(weight, ids, mask, mode="mean")
    expected = explicit_pool(weight.float(), ids, mask, 1.0).to(torch.bfloat16)
    assert pooled.dtype == torch.bfloat16
    assert torch.equal(pooled, expected)
    assert pooled[0, 0, 0].item() == 87.0


@pytest.mark.parametrize("mode, power", [("mean", 1.0), ("sqrt", 0.5)])
def test_pool_gradients_finite_and_exact(mode, power):
    weight = weight_fp32().requires_grad_()
    pool_embeddings(weight, GROUP_IDS, GROUP_MASK, mode=mode).sum().backward()
    assert torch.isfinite(weight.grad).all()

    expected = torch.zeros(V)
    for j in range(GROUP_IDS.shape[1]):
        valid = GROUP_IDS[0, j][GROUP_MASK[0, j]]
        for v in valid.tolist():
            expected[v] += 1.0 / len(valid) ** power
    torch.testing.assert_close(
        weight.grad, expected[:, None].expand(V, D), atol=1e-6, rtol=0
    )

    # Id 15 appears only in masked slots.
    weight.grad = None
    padded = GROUP_IDS.masked_fill(~GROUP_MASK, 15)
    pool_embeddings(weight, padded, GROUP_MASK, mode=mode).sum().backward()
    assert torch.equal(weight.grad[15], torch.zeros(D))


@pytest.mark.parametrize(
    "ids, mask, mode",
    [
        (GROUP_IDS, GROUP_MASK, "max"),
        (
            GROUP_IDS,
            GROUP_MASK.clone().index_fill_(1, torch.tensor([1]), False),
            "mean",
        ),
        (GROUP_IDS, GROUP_MASK.long(), "mean"),
        (GROUP_IDS, GROUP_MASK[..., :3], "mean"),
        (GROUP_IDS[0], GROUP_MASK[0], "mean"),
        (GROUP_IDS.float(), GROUP_MASK, "mean"),
    ],
    ids=[
        "unknown_mode",
        "empty_group",
        "non_bool_mask",
        "shape_mismatch",
        "not_3d",
        "float_ids",
    ],
)
def test_pool_validation(ids, mask, mode):
    with pytest.raises(ValueError):
        pool_embeddings(weight_fp32(), ids, mask, mode=mode)
