import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from span.grouping import group_ids_from_lengths, pool_embeddings
from span.model import Transformer, TransformerConfig
from span.training import (
    GroupBatch,
    build_group_batch,
    group_loss,
    group_loss_equal_weight,
    normalize_loss,
    ntp_batch,
)

V = 64
BOS = 1
POSITION_MODES = ["latent", "end"]


def tiny_model(seed=0):
    torch.manual_seed(seed)
    config = TransformerConfig(
        vocab_size=V, n_layers=2, d_model=32, n_heads=4, d_ff=64, max_context=64
    )
    return Transformer(config).eval()


def random_tokens(shape, seed):
    return torch.randint(2, V, shape, generator=torch.Generator().manual_seed(seed))


def random_lengths(batch, T, K, smax, seed):
    """Each row: K lengths in [1, smax] that sum to T."""
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(batch):
        lengths = torch.ones(K, dtype=torch.long)
        while lengths.sum() < T:
            j = torch.randint(0, K, (1,), generator=generator).item()
            if lengths[j] < smax:
                lengths[j] += 1
        rows.append(lengths)
    return torch.stack(rows)


def grouped_logits(model, batch: GroupBatch):
    embeds = pool_embeddings(
        model.embed_tokens.weight, batch.input_ids, batch.input_mask
    )
    return model(inputs_embeds=embeds, position_ids=batch.position_ids)


def grouped_sum(model, tokens, lengths, smax, position_mode="latent"):
    batch = build_group_batch(tokens, lengths, BOS, smax, position_mode)
    return group_loss(grouped_logits(model, batch), batch.target_ids, batch.target_mask)


def param_grads(model):
    return [p.grad.clone() for p in model.parameters()]


def assert_grads_close(actual, expected, atol=1e-6):
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=atol, rtol=1e-5)


# Alignment and positions


def test_build_group_batch_alignment():
    T, smax, bos = 10, 4, 99
    tokens = torch.arange(T)[None] + 100
    lengths = torch.tensor([[2, 3, 1, 4]])
    batch = build_group_batch(tokens, lengths, bos, smax)
    targets, target_mask = group_ids_from_lengths(tokens, lengths, smax)

    assert torch.equal(batch.target_ids, targets)
    assert torch.equal(batch.target_mask, target_mask)
    assert batch.input_ids[0, 0].tolist() == [bos, 0, 0, 0]
    assert batch.input_mask[0, 0].tolist() == [True, False, False, False]
    assert torch.equal(batch.input_ids[:, 1:], batch.target_ids[:, :-1])
    assert torch.equal(batch.input_mask[:, 1:], batch.target_mask[:, :-1])
    assert int(batch.target_count) == T

    for j in range(lengths.shape[1]):
        source = batch.input_ids[0, j][batch.input_mask[0, j]]
        target = batch.target_ids[0, j][batch.target_mask[0, j]]
        assert not set(source.tolist()) & set(target.tolist())
        if j > 0:
            assert source.max() < target.min()
    last_group = set(batch.target_ids[0, -1][batch.target_mask[0, -1]].tolist())
    assert not last_group & set(batch.input_ids[batch.input_mask].tolist())


def test_position_ids_modes():
    tokens = torch.arange(20).reshape(2, 10)
    lengths = torch.tensor([[2, 3, 1, 4], [1, 4, 4, 1]])
    latent = build_group_batch(tokens, lengths, BOS, 4, position_mode="latent")
    end = build_group_batch(tokens, lengths, BOS, 4, position_mode="end")

    assert latent.position_ids.dtype == end.position_ids.dtype == torch.long
    assert latent.position_ids.tolist() == [[0, 1, 2, 3], [0, 1, 2, 3]]
    assert end.position_ids.tolist() == [[0, 2, 5, 6], [0, 1, 5, 9]]
    # Each input position precedes the 1-indexed start of its target group.
    target_start = torch.cumsum(lengths, -1) - lengths + 1
    assert (end.position_ids < target_start).all()
    with pytest.raises(ValueError):
        build_group_batch(tokens, lengths, BOS, 4, position_mode="start")


@pytest.mark.parametrize("position_mode", POSITION_MODES)
def test_prefix_independent_of_future_groups(position_mode):
    j = 2
    tokens_a = random_tokens((2, 12), seed=3)
    tokens_b = tokens_a.clone()
    lengths_a = torch.tensor([[2, 1, 3, 3, 3], [1, 4, 2, 4, 1]])
    lengths_b = torch.tensor([[2, 1, 1, 4, 4], [1, 4, 4, 2, 1]])
    prefix = lengths_a[:, :j].sum(-1)
    for b in range(2):
        tokens_b[b, prefix[b] :] = random_tokens((12 - prefix[b].item(),), seed=4 + b)
    assert not torch.equal(tokens_a, tokens_b)

    a = build_group_batch(tokens_a, lengths_a, BOS, 4, position_mode)
    b = build_group_batch(tokens_b, lengths_b, BOS, 4, position_mode)
    assert torch.equal(a.input_ids[:, : j + 1], b.input_ids[:, : j + 1])
    assert torch.equal(a.input_mask[:, : j + 1], b.input_mask[:, : j + 1])
    assert torch.equal(a.position_ids[:, : j + 1], b.position_ids[:, : j + 1])


def test_ntp_batch_is_standard_ntp():
    B, T = 2, 7
    tokens = random_tokens((B, T), seed=5)
    batch = ntp_batch(tokens, BOS)
    shifted = torch.cat([torch.full((B, 1), BOS), tokens[:, :-1]], dim=1)

    assert batch.input_ids.shape == batch.target_ids.shape == (B, T, 1)
    assert batch.input_mask.all() and batch.target_mask.all()
    assert torch.equal(batch.input_ids[..., 0], shifted)
    assert torch.equal(batch.target_ids[..., 0], tokens)
    assert torch.equal(batch.position_ids, torch.arange(T).expand(B, T))
    end = build_group_batch(tokens, torch.ones(B, T, dtype=torch.long), BOS, 1, "end")
    assert torch.equal(end.position_ids, batch.position_ids)
    assert int(batch.target_count) == B * T


# Loss value and gradient

# Group (0, 0) repeats id 5; padding slots hold id 0, which is also a real target elsewhere.
TARGET_IDS = torch.tensor(
    [
        [[5, 5, 7, 0], [0, 0, 0, 0], [9, 2, 0, 0], [3, 3, 3, 3]],
        [[1, 0, 0, 0], [4, 6, 4, 0], [8, 8, 0, 0], [0, 11, 0, 0]],
    ]
)
TARGET_LENGTHS = torch.tensor([[3, 1, 2, 4], [1, 3, 2, 2]])
TARGET_MASK = torch.arange(4) < TARGET_LENGTHS[..., None]


def random_logits(seed=6, shape=(2, 4, V)):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def dense_q(target_ids, target_mask, vocab):
    sizes = target_mask.sum(-1, keepdim=True).float()
    q = torch.zeros(*target_ids.shape[:2], vocab)
    return q.scatter_add_(-1, target_ids, target_mask.float() / sizes)


@pytest.mark.parametrize("chunk_size", [None, 1, 3])
def test_group_loss_matches_dense_empirical_ce(chunk_size):
    logits = random_logits()
    nll_sum, count = group_loss(logits, TARGET_IDS, TARGET_MASK, chunk_size=chunk_size)

    q = dense_q(TARGET_IDS, TARGET_MASK, V)
    assert q[0, 0, 5] == pytest.approx(2 / 3)
    per_group = -(q * F.log_softmax(logits, -1)).sum(-1)
    expected = (TARGET_LENGTHS * per_group).sum()
    assert nll_sum.dtype == torch.float32 and nll_sum.dim() == 0
    assert count.dtype == torch.int64 and count.dim() == 0
    torch.testing.assert_close(nll_sum, expected, atol=1e-5, rtol=0)
    assert int(count) == int(TARGET_LENGTHS.sum())


def test_padding_contributes_zero():
    logits = random_logits()
    logits[..., 63] = 20.0
    moved = TARGET_IDS.masked_fill(~TARGET_MASK, 63)

    def loss_and_grad(ids, mask):
        leaf = logits.clone().requires_grad_()
        nll_sum, count = group_loss(leaf, ids, mask)
        nll_sum.backward()
        return nll_sum.detach(), count, leaf.grad

    base = loss_and_grad(TARGET_IDS, TARGET_MASK)
    other = loss_and_grad(moved, TARGET_MASK)
    assert torch.equal(base[0], other[0]) and torch.equal(base[2], other[2])

    wider_ids = torch.cat([TARGET_IDS, torch.full((2, 4, 3), 63)], dim=-1)
    wider_mask = torch.cat(
        [TARGET_MASK, torch.zeros(2, 4, 3, dtype=torch.bool)], dim=-1
    )
    wider = loss_and_grad(wider_ids, wider_mask)
    # A wider tensor changes only the FP32 summation order.
    torch.testing.assert_close(wider[0], base[0], atol=0, rtol=1e-6)
    torch.testing.assert_close(wider[2], base[2], atol=0, rtol=0)
    assert int(wider[1]) == int(base[1])


def test_group_loss_gradient_token_weighting():
    logits = random_logits().requires_grad_()
    nll_sum, count = group_loss(logits, TARGET_IDS, TARGET_MASK)
    T = int(count)
    (nll_sum / T).backward()

    q = dense_q(TARGET_IDS, TARGET_MASK, V)
    sizes = TARGET_LENGTHS[..., None].float()
    expected = (torch.softmax(logits.detach(), -1) - q) * sizes / T
    torch.testing.assert_close(logits.grad, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("chunk_size", [None, 2])
def test_group_loss_bf16_logits(chunk_size):
    logits = random_logits().to(torch.bfloat16)
    nll_sum, _ = group_loss(logits, TARGET_IDS, TARGET_MASK, chunk_size=chunk_size)
    reference, _ = group_loss(logits.float(), TARGET_IDS, TARGET_MASK)
    assert nll_sum.dtype == torch.float32
    torch.testing.assert_close(nll_sum, reference, atol=1e-6, rtol=0)


@pytest.mark.parametrize("chunk_size", [1, 3, 4, 9])
def test_chunked_equals_unchunked(chunk_size):
    base = random_logits().requires_grad_()
    chunked = random_logits().requires_grad_()
    expected, expected_count = group_loss(base, TARGET_IDS, TARGET_MASK)
    actual, actual_count = group_loss(
        chunked, TARGET_IDS, TARGET_MASK, chunk_size=chunk_size
    )
    (expected * 0.3).backward()
    (actual * 0.3).backward()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    assert int(actual_count) == int(expected_count)
    torch.testing.assert_close(chunked.grad, base.grad, atol=1e-6, rtol=0)


class ShapeRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.shapes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for value in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(value, torch.Tensor):
                self.shapes.append(tuple(value.shape))
        return out


@pytest.mark.parametrize("chunk_size", [None, 2])
def test_no_vocab_sized_4d_tensors(chunk_size):
    weight = torch.randn(V, 32).requires_grad_()
    logits = random_logits().requires_grad_()
    recorder = ShapeRecorder()
    with recorder:
        pooled = pool_embeddings(weight, TARGET_IDS, TARGET_MASK)
        nll_sum, _ = group_loss(logits, TARGET_IDS, TARGET_MASK, chunk_size=chunk_size)
        (pooled.sum() + nll_sum).backward()
    assert (2, 4, 4, 32) in recorder.shapes  # the recorder sees the pooling gather
    assert (2, 4, V) in recorder.shapes  # and the loss
    assert not [s for s in recorder.shapes if len(s) == 4 and s[-1] == V]


def test_chunked_loss_saves_no_full_fp32_logits():
    """With chunking, backward recomputes each chunk, so no FP32 [B, K, V] tensor is kept alive."""
    logits = random_logits(shape=(2, 8, V)).to(torch.bfloat16).requires_grad_()
    saved = []

    def pack(tensor):
        saved.append((tensor.dtype, tuple(tensor.shape)))
        return tensor

    ids = torch.randint(0, V, (2, 8, 3), generator=torch.Generator().manual_seed(7))
    mask = torch.ones_like(ids, dtype=torch.bool)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        group_loss(logits, ids, mask)
    assert (torch.float32, (2, 8, V)) in saved

    saved.clear()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        chunked, _ = group_loss(logits, ids, mask, chunk_size=2)
    assert not [s for dtype, s in saved if dtype == torch.float32 and s[-1] == V]
    chunked.backward()
    assert torch.isfinite(logits.grad.float()).all()


# Real transformer: recovery, causality, accumulation


def test_singleton_path_equals_ntp_cross_entropy():
    B, T = 2, 9
    tokens = random_tokens((B, T), seed=8)
    shifted = torch.cat([torch.full((B, 1), BOS), tokens[:, :-1]], dim=1)

    model = tiny_model()
    batch = ntp_batch(tokens, BOS)
    embeds = pool_embeddings(
        model.embed_tokens.weight, batch.input_ids, batch.input_mask
    )
    assert torch.equal(embeds, model.embed_tokens(shifted))
    logits = model(inputs_embeds=embeds, position_ids=batch.position_ids)
    nll_sum, count = group_loss(logits, batch.target_ids, batch.target_mask)
    (nll_sum / count).backward()
    grouped_grads = param_grads(model)

    model.zero_grad()
    reference = F.cross_entropy(
        model(input_ids=shifted).flatten(0, 1), tokens.flatten()
    )
    reference.backward()
    torch.testing.assert_close(nll_sum / count, reference, atol=1e-6, rtol=0)
    assert_grads_close(grouped_grads, param_grads(model))


@pytest.mark.parametrize("position_mode", POSITION_MODES)
def test_grouped_logits_causal_in_future_groups(position_mode):
    T, K, smax = 14, 5, 4
    tokens = random_tokens((2, T), seed=9)
    lengths = random_lengths(2, T, K, smax, seed=10)
    model = tiny_model()

    def logits_for(toks):
        with torch.no_grad():
            return grouped_logits(
                model, build_group_batch(toks, lengths, BOS, smax, position_mode)
            )

    base = logits_for(tokens)
    ends = torch.cumsum(lengths, -1)
    for j in range(1, K):
        future = tokens.clone()
        for b in range(2):
            start = ends[b, j - 1].item()  # first token of G_{j+1}
            future[b, start:] = (future[b, start:] + 7) % (V - 2) + 2
        torch.testing.assert_close(
            logits_for(future)[:, : j + 1], base[:, : j + 1], atol=1e-6, rtol=0
        )

        current = tokens.clone()
        for b in range(2):
            current[b, ends[b, j - 1] - 1] = (current[b, ends[b, j - 1] - 1] + 7) % (
                V - 2
            ) + 2
        changed = logits_for(current)
        for b in range(2):
            assert not torch.allclose(changed[b, j], base[b, j], atol=1e-6)


def test_microbatch_accumulation_unequal_counts():
    model = tiny_model()

    # Case A: one 4-block batch versus microbatches of 1 and 3 blocks (same T and K).
    T, K, smax = 12, 4, 4
    tokens = random_tokens((4, T), seed=11)
    lengths = random_lengths(4, T, K, smax, seed=12)
    full_sum, full_count = grouped_sum(model, tokens, lengths, smax)
    full_loss = full_sum / full_count
    full_loss.backward()
    expected_grads = param_grads(model)

    model.zero_grad()
    splits = [slice(0, 1), slice(1, 4)]
    global_count = sum(
        int(build_group_batch(tokens[s], lengths[s], BOS, smax).target_count)
        for s in splits
    )
    assert global_count == int(full_count)
    losses, means = [], []
    for s in splits:
        local_sum, local_count = grouped_sum(model, tokens[s], lengths[s], smax)
        loss = normalize_loss(local_sum, global_count)
        loss.backward()
        losses.append(loss.detach())
        means.append((local_sum / local_count).detach())
    torch.testing.assert_close(sum(losses), full_loss.detach(), atol=1e-6, rtol=0)
    assert_grads_close(param_grads(model), expected_grads)
    assert not torch.allclose(sum(means) / 2, full_loss.detach(), atol=1e-5)

    # Case B: microbatches with different T and K.
    shapes = [(2, 8, 3), (1, 6, 4)]
    parts = []
    for i, (batch, t, k) in enumerate(shapes):
        parts.append(
            (
                random_tokens((batch, t), seed=20 + i),
                random_lengths(batch, t, k, smax, seed=30 + i),
            )
        )

    model.zero_grad()
    sums, counts = zip(*(grouped_sum(model, toks, lens, smax) for toks, lens in parts))
    joint = (sums[0] + sums[1]) / (counts[0] + counts[1])
    joint.backward()
    expected_grads = param_grads(model)

    model.zero_grad()
    global_count = int(counts[0] + counts[1])
    accumulated = 0.0
    for toks, lens in parts:
        local_sum, _ = grouped_sum(model, toks, lens, smax)
        loss = normalize_loss(local_sum, global_count)
        loss.backward()
        accumulated += loss.detach()
    torch.testing.assert_close(accumulated, joint.detach(), atol=1e-6, rtol=0)
    assert_grads_close(param_grads(model), expected_grads)
    naive = (sums[0] / counts[0] + sums[1] / counts[1]).detach() / 2
    assert not torch.allclose(naive, joint.detach(), atol=1e-5)


def test_simulated_ddp_two_ranks():
    model = tiny_model()
    smax, world_size = 4, 2
    shards = [
        (random_tokens((1, 8), seed=40), random_lengths(1, 8, 3, smax, seed=41)),
        (random_tokens((3, 8), seed=42), random_lengths(3, 8, 3, smax, seed=43)),
    ]
    # The caller all-reduces counts taken from the target masks before the forward pass.
    counts = [
        int(build_group_batch(t, lens, BOS, smax).target_count) for t, lens in shards
    ]
    global_count = sum(counts)
    assert counts[0] != counts[1]

    rank_grads, rank_losses, rank_means = [], [], []
    for toks, lens in shards:
        model.zero_grad()
        local_sum, local_count = grouped_sum(model, toks, lens, smax)
        loss = normalize_loss(local_sum, global_count, world_size=world_size)
        loss.backward()
        rank_grads.append(param_grads(model))
        rank_losses.append(loss.detach())
        rank_means.append((local_sum / local_count).detach())
    ddp_grads = [sum(g) / world_size for g in zip(*rank_grads)]

    model.zero_grad()
    global_sum = sum(grouped_sum(model, toks, lens, smax)[0] for toks, lens in shards)
    global_loss = global_sum / global_count
    global_loss.backward()
    assert_grads_close(ddp_grads, param_grads(model))
    torch.testing.assert_close(
        sum(rank_losses) / world_size, global_loss.detach(), atol=1e-6, rtol=0
    )
    assert not torch.allclose(
        sum(rank_means) / world_size, global_loss.detach(), atol=1e-5
    )

    with pytest.raises(ValueError):
        normalize_loss(global_sum, 0)
    with pytest.raises(ValueError):
        normalize_loss(global_sum, torch.tensor(0))
    with pytest.raises(ValueError):
        normalize_loss(global_sum, 4, world_size=0)


def test_equal_group_weight_hand_computed():
    ln2 = math.log(2)
    logits = torch.tensor([[[0.0, 0.0, ln2], [ln2, 0.0, 0.0]]])
    target_ids = torch.tensor([[[2, 0], [0, 0]]])
    target_mask = torch.tensor([[[True, True], [True, False]]])
    ell_1 = -(math.log(2 / 4) + math.log(1 / 4)) / 2
    ell_2 = -math.log(2 / 4)

    equal_sum, group_count = group_loss_equal_weight(logits, target_ids, target_mask)
    assert equal_sum.dtype == torch.float32 and group_count.dtype == torch.int64
    assert equal_sum.item() == pytest.approx(ell_1 + ell_2, abs=1e-6)
    assert int(group_count) == 2
    token_sum, token_count = group_loss(logits, target_ids, target_mask)
    assert token_sum.item() == pytest.approx(2 * ell_1 + ell_2, abs=1e-6)
    assert int(token_count) == 3

    # An all-padding group is not counted.
    padded_ids = torch.cat([target_ids, torch.zeros(1, 1, 2, dtype=torch.long)], dim=1)
    padded_mask = torch.cat(
        [target_mask, torch.zeros(1, 1, 2, dtype=torch.bool)], dim=1
    )
    padded_logits = torch.cat([logits, torch.zeros(1, 1, 3)], dim=1)
    padded_sum, padded_count = group_loss_equal_weight(
        padded_logits, padded_ids, padded_mask, chunk_size=1
    )
    assert padded_sum.item() == pytest.approx(ell_1 + ell_2, abs=1e-6)
    assert int(padded_count) == 2

    lengths = torch.full((2, 4), 2)
    ids, mask = group_ids_from_lengths(random_tokens((2, 8), seed=50), lengths, smax=2)
    random = random_logits(seed=51)
    equal_sum, group_count = group_loss_equal_weight(random, ids, mask)
    token_sum, token_count = group_loss(random, ids, mask)
    torch.testing.assert_close(
        equal_sum / group_count, token_sum / token_count, atol=1e-6, rtol=0
    )


@pytest.mark.parametrize(
    "case",
    [
        "batch_mismatch",
        "group_mismatch",
        "non_bool_mask",
        "chunk_zero",
        "id_too_large",
        "negative_id",
    ],
)
@pytest.mark.parametrize("loss_fn", [group_loss, group_loss_equal_weight])
def test_objective_validation(case, loss_fn):
    logits, ids, mask, chunk_size = (
        random_logits(),
        TARGET_IDS.clone(),
        TARGET_MASK,
        None,
    )
    if case == "batch_mismatch":
        logits = logits[:1]
    elif case == "group_mismatch":
        logits = logits[:, :3]
    elif case == "non_bool_mask":
        mask = mask.long()
    elif case == "chunk_zero":
        chunk_size = 0
    elif case == "id_too_large":
        ids[0, 0, 0] = V
    elif case == "negative_id":
        ids[1, 1, 3] = -1
    with pytest.raises(ValueError):
        loss_fn(logits, ids, mask, chunk_size=chunk_size)


def test_build_group_batch_validation():
    tokens = torch.arange(4)[None]
    lengths = torch.tensor([[2, 2]])
    with pytest.raises(ValueError):
        build_group_batch(tokens, lengths, -1, 2)
    with pytest.raises(ValueError):
        build_group_batch(tokens, torch.tensor([[3, 1]]), BOS, 2)
    with pytest.raises(ValueError):
        ntp_batch(tokens, -1)
