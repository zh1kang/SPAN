import copy
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
import torch.utils._pytree as pytree
from conftest import (
    ARMS,
    BOS,
    GROUPED_ARMS,
    MAIN_ARMS,
    N_BLOCKS,
    SCORE_ARMS,
    RepeatingStream,
    T,
    V,
    arm_inputs,
    block_tokens,
    hist_pool,
    make_trainer,
    synthetic_scores,
    tiny_config,
    tiny_model,
)
from torch.utils._python_dispatch import TorchDispatchMode

from span.data import ArrayBlockStream, StreamExhaustedError
from span.evaluation import timing
from span.grouping import (
    FEEDBACK_GAIN,
    causal_partition,
    derangement,
    fixed_partition,
    pool_embeddings,
    random_exact_partition,
    random_hist_partition,
    span_shuffled_partition,
)
from span.model import Transformer
from span.training import (
    build_group_batch,
    group_loss,
    group_loss_equal_weight,
    ntp_batch,
)
from span.training.budget import train_flops_per_sequence
from span.training.trainer import (
    BlockScores,
    Trainer,
    accumulate_gradients,
    make_partition_policy,
)


def force_singleton(trainer):
    """Move the shared compute counter past the grouped fraction without taking steps."""
    trainer.budget.compute_flops = math.ceil(0.6 * trainer.total_compute)


def ntp_reference_loss(model, tokens):
    inputs = torch.cat([torch.full((tokens.shape[0], 1), BOS), tokens[:, :-1]], dim=1)
    logits = model(input_ids=inputs)
    return F.cross_entropy(
        logits.float().reshape(-1, V), tokens.reshape(-1), reduction="sum"
    ) / (tokens.shape[0] * tokens.shape[1])


def grads(model):
    return [p.grad.clone() for p in model.parameters()]


def grouped_nll(model, batch, weighting="source_token"):
    embeds = pool_embeddings(
        model.embed_tokens.weight, batch.input_ids, batch.input_mask
    )
    logits = model(inputs_embeds=embeds, position_ids=batch.position_ids)
    loss = group_loss if weighting == "source_token" else group_loss_equal_weight
    return loss(logits, batch.target_ids, batch.target_mask)


@pytest.mark.parametrize("arm", ARMS)
def test_singleton_phase_is_exact_ntp(arm, tmp_path):
    cfg = tiny_config(arm, training={"ntp_blocks_per_microbatch": 2})
    trainer = make_trainer(cfg, tmp_path)
    if arm != "ntp":
        force_singleton(trainer)
    reference = copy.deepcopy(trainer.model)
    tokens = torch.from_numpy(block_tokens()[:2])

    hand = ntp_reference_loss(reference, tokens)
    hand.backward()
    batches = [trainer.build_batch("singleton", np.arange(2), tokens.numpy(), T, 1)]
    loss = accumulate_gradients(
        batches, partial(trainer.microbatch_nll, "singleton"), trainer.microbatch_count
    )
    # The trainer takes FP32 log-softmax in position slices; the sum order differs from
    # F.cross_entropy, so equality is to float rounding.
    torch.testing.assert_close(loss, hand.detach(), rtol=1e-6, atol=0)
    for got, want in zip(grads(trainer.model), grads(reference)):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)

    trainer.model.zero_grad(set_to_none=True)
    metrics = trainer.step()
    assert (metrics.phase, metrics.K) == ("singleton", T)
    assert metrics.loss == pytest.approx(hand.item(), rel=1e-6, abs=0)


@pytest.mark.parametrize("weighting", ["source_token", "equal_group"])
def test_grouped_step_matches_manual(weighting, tmp_path):
    cfg = tiny_config(
        "tst",
        training={"ntp_blocks_per_microbatch": 2},
        span={"loss_weighting": weighting},
    )
    trainer = make_trainer(cfg, tmp_path)
    reference = copy.deepcopy(trainer.model)
    metrics = trainer.step()

    tokens = torch.from_numpy(block_tokens()[:8])
    lengths = torch.from_numpy(fixed_partition(T, 4, 8).lengths)
    batch = build_group_batch(tokens, lengths, BOS, smax=8)
    nll, count = grouped_nll(reference, batch, weighting)
    expected = 8 * T if weighting == "source_token" else 8 * (T // 4)
    assert int(count) == expected
    assert metrics.phase == "grouped" and metrics.K == 4
    assert metrics.loss == pytest.approx((nll / count).item(), rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("weighting", ["source_token", "equal_group"])
@pytest.mark.parametrize("phase", ["grouped", "singleton"])
def test_grad_accumulation_equals_big_batch(phase, weighting, tmp_path):
    cfg = tiny_config("random_exact", span={"loss_weighting": weighting})
    trainer = make_trainer(cfg, tmp_path)
    K, smax = (4, 8) if phase == "grouped" else (T, 1)
    indices = np.arange(10, 18)
    tokens = block_tokens()[indices]
    nll = partial(trainer.microbatch_nll, phase)

    results = []
    for size in (8, 4, 2, 1):
        trainer.model.zero_grad(set_to_none=True)
        batches = [
            trainer.build_batch(
                phase,
                indices[start : start + size],
                tokens[start : start + size],
                K,
                smax,
            )
            for start in range(0, 8, size)
        ]
        assert len(batches) == 8 // size
        loss = accumulate_gradients(batches, nll, trainer.microbatch_count)
        results.append((loss, grads(trainer.model)))
    for loss, got in results[1:]:
        torch.testing.assert_close(loss, results[0][0], atol=1e-6, rtol=0)
        for a, b in zip(got, results[0][1]):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


def test_grad_accumulation_unequal_counts(tmp_path):
    model = tiny_model(tiny_config("tst"))
    rng = np.random.default_rng(5)
    batches = []
    for B, length, K, smax in [(3, 16, 4, 8), (2, 8, 3, 4), (1, 12, 12, 1)]:
        tokens = torch.from_numpy(rng.integers(2, V, size=(B, length)))
        lengths = torch.from_numpy(
            random_exact_partition(length, K, smax, 0, np.arange(B)).lengths
        )
        batches.append(build_group_batch(tokens, lengths, BOS, smax))
    counts = [int(b.target_count) for b in batches]
    assert len(set(counts)) == 3

    big = copy.deepcopy(model)
    total = sum(grouped_nll(big, b)[0] for b in batches) / sum(counts)
    total.backward()

    loss = accumulate_gradients(
        batches, lambda b: grouped_nll(model, b)[0], lambda b: b.target_count
    )
    torch.testing.assert_close(loss, total.detach(), atol=1e-6, rtol=0)
    for a, b in zip(grads(model), grads(big)):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    "arm, update, microbatches",
    [("ntp", 8, (8, 4, 2, 1)), ("random_exact", 2, (2, 1))],
)
def test_params_after_one_step_independent_of_microbatching(
    arm, update, microbatches, tmp_path
):
    params = []
    for size in microbatches:
        cfg = tiny_config(
            arm,
            training={
                "ntp_blocks_per_update": update,
                "ntp_blocks_per_microbatch": size,
            },
        )
        trainer = make_trainer(cfg, tmp_path / str(size))
        trainer.step()
        params.append([p.detach().clone() for p in trainer.model.parameters()])
    # Gradients match to 1e-6 (test above). The first AdamW update is lr * g / (|g| + eps), so a
    # rounding difference of ~1e-10 on a gradient near eps = 1e-8 moves that weight by ~1e-6.
    for other in params[1:]:
        for a, b in zip(other, params[0]):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=0)


class ThreadAllReduce:
    """Sum over simulated ranks that run in threads; the same summation order on every rank."""

    def __init__(self, world_size):
        self.slots = [None] * world_size
        # A failing rank breaks the barrier for the others after the timeout.
        self.barrier = threading.Barrier(world_size, timeout=60)

    def for_rank(self, rank):
        def all_reduce(tensor):
            self.slots[rank] = tensor.detach().clone()
            self.barrier.wait()
            total = self.slots[0].clone()
            for other in self.slots[1:]:
                total = total + other
            self.barrier.wait()
            return total

        return all_reduce


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_ddp_math_without_process_group(world_size):
    base = tiny_model(tiny_config("tst"))
    rng = np.random.default_rng(world_size)
    rank_batches = []
    for rank in range(world_size):
        batches = []
        for micro in range(2):
            B = 1 + (rank + micro) % 3
            length = (8, 12, 16)[(rank + 2 * micro) % 3]
            K = length // 4
            tokens = torch.from_numpy(rng.integers(2, V, size=(B, length)))
            lengths = torch.from_numpy(
                random_exact_partition(length, K, 8, rank, np.arange(B)).lengths
            )
            batches.append(build_group_batch(tokens, lengths, BOS, 8))
        rank_batches.append(batches)
    rank_counts = [sum(int(b.target_count) for b in bs) for bs in rank_batches]
    if world_size > 1:
        assert len(set(rank_counts)) > 1
    all_batches = [b for bs in rank_batches for b in bs]

    single = copy.deepcopy(base)
    global_sum = sum(grouped_nll(single, b)[0] for b in all_batches)
    global_count = sum(rank_counts)
    (global_sum / global_count).backward()

    reducer = ThreadAllReduce(world_size)
    models = [copy.deepcopy(base) for _ in range(world_size)]

    def run(rank):
        model = models[rank]
        return accumulate_gradients(
            rank_batches[rank],
            lambda b: grouped_nll(model, b)[0],
            lambda b: b.target_count,
            world_size=world_size,
            all_reduce=reducer.for_rank(rank),
        )

    with ThreadPoolExecutor(world_size) as pool:
        losses = list(pool.map(run, range(world_size)))

    # DDP averages gradients over ranks.
    averaged = [
        torch.stack(rank_grads).mean(0)
        for rank_grads in zip(*(grads(m) for m in models))
    ]
    for a, b in zip(averaged, grads(single)):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    for loss in losses:
        torch.testing.assert_close(
            loss, (global_sum / global_count).detach(), atol=1e-6, rtol=0
        )


@pytest.mark.parametrize("arm", ARMS)
def test_targets_per_block_is_T(arm, tmp_path):
    trainer = make_trainer(tiny_config(arm), tmp_path)
    indices = np.arange(3, 9)
    tokens = block_tokens()[indices]
    phases = [("singleton", T, 1)]
    if arm != "ntp":
        phases.append(("grouped", 4, 8))
    for phase, K, smax in phases:
        batch = trainer.build_batch(phase, indices, tokens, K, smax)
        assert int(batch.target_count) == T * len(indices)
        assert int(trainer.microbatch_count(batch)) == T * len(indices)
        assert batch.input_ids.shape[:2] == (len(indices), K)


def test_positions_per_update_constant(tmp_path):
    cfg = tiny_config("tst")
    trainer = make_trainer(cfg, tmp_path)
    grouped = trainer.step()
    counters = trainer.budget
    assert grouped.phase == "grouped"
    assert (grouped.update_executed_positions, grouped.update_source_tokens) == (
        8 * 4,
        8 * T,
    )
    # Hand-checked counters after one grouped update: 8 blocks of T=16 at K=4, 2 microbatches.
    assert counters.blocks == 8
    assert counters.source_tokens == counters.unique_source_tokens == 8 * T
    assert counters.executed_positions == counters.valid_positions == 32
    assert counters.padding_positions == 0
    assert counters.target_tokens == 8 * T
    assert counters.microbatches == 2
    assert counters.optimizer_steps == counters.grouped_optimizer_steps == 1
    assert counters.compute_flops == 8 * train_flops_per_sequence(cfg.model, 4)

    force_singleton(trainer)
    singleton = trainer.step()
    assert singleton.phase == "singleton"
    assert (singleton.update_executed_positions, singleton.update_source_tokens) == (
        2 * T,
        2 * T,
    )
    assert singleton.update_executed_positions == grouped.update_executed_positions
    assert grouped.update_source_tokens == 4 * singleton.update_source_tokens
    assert counters.singleton_source_tokens == 2 * T
    assert counters.grouped_source_tokens == 8 * T
    assert counters.padding_positions == 0


@pytest.mark.parametrize("arm", ARMS)
def test_partition_policy_by_arm(arm):
    cfg = tiny_config(arm)
    inputs = arm_inputs(arm)
    policy = make_partition_policy(arm, cfg, 7, **inputs)
    if arm == "ntp":
        assert policy is None
        return
    indices = np.array([3, 40, 41, 300, 2, 9])
    tokens = block_tokens()[indices]
    partition = policy(indices, tokens, 4, 8)
    lengths = partition.lengths
    assert lengths.shape == (6, 4)
    assert (lengths.sum(1) == T).all()
    assert lengths.min() >= 1 and lengths.max() <= 8

    scores = inputs["scores"]
    if arm == "tst":
        expected = fixed_partition(T, 4, 6).lengths
    elif arm == "random_exact":
        expected = random_exact_partition(T, 4, 8, 7, indices).lengths
    elif arm == "random_hist":
        expected = random_hist_partition(inputs["hist_pool"], indices, 7, 8).lengths
    elif arm == "span_shuffled":
        donors = derangement(len(scores.array), 7)
        expected = span_shuffled_partition(
            scores.array, indices, donors, 4, 8, scores.table, "feedback", FEEDBACK_GAIN
        ).lengths
    else:
        expected = causal_partition(
            scores.array[indices], 4, 8, scores.table, "feedback", FEEDBACK_GAIN
        ).lengths
    np.testing.assert_array_equal(lengths, expected)


@pytest.mark.parametrize("arm", ["span_entropy", "span_shuffled"])
def test_partition_policy_passes_rule_and_gain(arm):
    """Both span arms partition with cfg.span.threshold and cfg.span.feedback_gain."""
    scores = arm_inputs(arm)["scores"]
    indices = np.arange(N_BLOCKS)
    tokens = block_tokens()[indices]
    rows = indices if arm == "span_entropy" else derangement(N_BLOCKS, 7)[indices]
    lengths = {}
    for rule, gain in [("feedback", 0.5), ("feedback", FEEDBACK_GAIN), ("budget", 0.5)]:
        cfg = tiny_config(arm, span={"threshold": rule, "feedback_gain": gain})
        policy = make_partition_policy(arm, cfg, 7, scores=scores)
        lengths[rule, gain] = policy(indices, tokens, 4, 8).lengths
        expected = causal_partition(scores.array[rows], 4, 8, scores.table, rule, gain)
        np.testing.assert_array_equal(lengths[rule, gain], expected.lengths)
    # Positive control: the gain reaches the partitioner.
    assert not np.array_equal(
        lengths["feedback", 0.5], lengths["feedback", FEEDBACK_GAIN]
    )


def test_partition_policy_errors(tmp_path):
    cfg = tiny_config("tst")
    with pytest.raises(ValueError, match="arm"):
        make_partition_policy("bpe", cfg, 0)
    for arm in SCORE_ARMS:
        with pytest.raises(ValueError, match="scores"):
            make_partition_policy(arm, tiny_config(arm), 0)
    with pytest.raises(ValueError, match="hist_pool"):
        make_partition_policy("random_hist", tiny_config("random_hist"), 0)
    policy = make_partition_policy(
        "random_hist", tiny_config("random_hist"), 0, hist_pool=hist_pool()
    )
    with pytest.raises(ValueError, match="K"):
        policy(np.arange(2), block_tokens()[:2], 2, 8)
    scores = synthetic_scores()
    wrong_t = BlockScores(scores.array[:, :8], scores.table, scores.identity)
    with pytest.raises(ValueError, match="T"):
        make_trainer(tiny_config("span_entropy"), tmp_path, scores=wrong_t)


class RecordingScores:
    """Score array stand-in that records which rows are read."""

    def __init__(self, array):
        self.array = array
        self.rows = []

    @property
    def shape(self):
        return self.array.shape

    @property
    def ndim(self):
        return self.array.ndim

    def __len__(self):
        return len(self.array)

    def __getitem__(self, index):
        self.rows.extend(np.atleast_1d(np.arange(len(self.array))[index]).tolist())
        return self.array[index]


def test_span_shuffled_never_reads_own_scores(tmp_path):
    scores = synthetic_scores()
    recording = RecordingScores(scores.array)
    wrapped = BlockScores(recording, scores.table, scores.identity)
    cfg = tiny_config("span_shuffled")
    policy = make_partition_policy("span_shuffled", cfg, 3, scores=wrapped)
    indices = np.array([0, 5, 17, 18, 400])
    policy(indices, block_tokens()[indices], 4, 8)
    donors = derangement(N_BLOCKS, 3)
    assert recording.rows == donors[indices].tolist()
    assert not set(recording.rows) & set(indices.tolist())

    recording.rows.clear()
    trainer = make_trainer(cfg, tmp_path, scores=wrapped)
    for _ in range(3):
        assert trainer.step().phase == "grouped"
    consumed = np.arange(trainer.stream.state_dict()["cursor"])
    donors = derangement(N_BLOCKS, cfg.seed)
    assert recording.rows == donors[consumed].tolist()
    assert (donors[consumed] != consumed).all()


class SpyTransformer(Transformer):
    def __init__(self, config):
        super().__init__(config)
        self.calls = []

    def forward(self, **kwargs):
        logits = super().forward(**kwargs)
        record = {key: value.detach().clone() for key, value in kwargs.items()}
        record["logits_dtype"] = logits.dtype
        self.calls.append(record)
        return logits


@pytest.mark.parametrize("arm", GROUPED_ARMS)
def test_model_gets_no_target_metadata(arm, tmp_path):
    cfg = tiny_config(arm)
    model = tiny_model(cfg, cls=SpyTransformer)
    trainer = make_trainer(cfg, tmp_path, model=model)
    bos_row = model.embed_tokens.weight[BOS].detach().clone()
    assert trainer.step().phase == "grouped"
    grouped_calls = list(model.calls)
    model.calls.clear()
    force_singleton(trainer)
    assert trainer.step().phase == "singleton"
    singleton_calls = list(model.calls)

    allowed = {"input_ids", "inputs_embeds", "position_ids", "logits_dtype"}
    for call in grouped_calls:
        assert set(call) == {"inputs_embeds", "position_ids", "logits_dtype"}
        B, K, _ = call["inputs_embeds"].shape
        assert K == 4
        assert torch.equal(call["position_ids"], torch.arange(K).expand(B, K)), (
            "latent positions are 0..K-1"
        )
        for row in call["inputs_embeds"][:, 0]:
            assert torch.equal(row, bos_row)
    for call in singleton_calls:
        assert set(call) <= allowed and set(call) == {"input_ids", "logits_dtype"}
        assert (call["input_ids"][:, 0] == BOS).all()
        assert call["input_ids"].shape[1] == T


def test_optimizer_survives_transition(tmp_path):
    trainer = make_trainer(tiny_config("tst"), tmp_path)
    optimizer = trainer.optimizer
    seen = []

    def snapshot():
        return [
            {key: value.clone() for key, value in optimizer.state[p].items()}
            for group in optimizer.param_groups
            for p in group["params"]
        ]

    def pre_hook(opt, args, kwargs):
        seen.append((id(opt), snapshot()))

    optimizer.register_step_pre_hook(pre_hook)
    after = []
    phases = []
    while trainer.budget.compute_fraction(trainer.total_compute) < 1.0:
        phases.append(trainer.step().phase)
        after.append(snapshot())
    switch = phases.index("singleton")
    assert switch > 0
    assert trainer.optimizer is optimizer
    assert {opt_id for opt_id, _ in seen} == {id(optimizer)}
    before_first_singleton = seen[switch][1]
    for got, want in zip(before_first_singleton, after[switch - 1]):
        assert got.keys() == want.keys()
        for key in want:
            assert torch.equal(got[key], want[key])
        assert int(got["step"]) == switch
    assert int(after[-1][0]["step"]) == len(phases)


def test_partition_reproducible(tmp_path):
    def run(seed, out):
        cfg = tiny_config("random_exact", seed=seed)
        trainer = make_trainer(cfg, out)
        seen = {}
        policy = trainer.partition_policy

        def recording(indices, tokens, K, smax):
            partition = policy(indices, tokens, K, smax)
            for i, row in zip(indices.tolist(), partition.lengths):
                seen[i] = row.copy()
            return partition

        trainer.partition_policy = recording
        losses = [m.loss for m in trainer.train()]
        return seen, losses, [p.detach().clone() for p in trainer.model.parameters()]

    seen_a, losses_a, params_a = run(0, tmp_path / "a")
    seen_b, losses_b, params_b = run(0, tmp_path / "b")
    assert seen_a.keys() == seen_b.keys() and seen_a
    for block in seen_a:
        np.testing.assert_array_equal(seen_a[block], seen_b[block])
    assert losses_a == losses_b
    for a, b in zip(params_a, params_b):
        assert torch.equal(a, b)

    seen_c, _, _ = run(1, tmp_path / "c")
    assert any(not np.array_equal(seen_a[i], seen_c[i]) for i in seen_a)


@pytest.mark.parametrize(
    "arm", ["random_exact", "random_hist", "span_entropy", "span_shuffled"]
)
def test_partition_independent_of_layout(arm):
    cfg = tiny_config(arm)
    policy = make_partition_policy(arm, cfg, 11, **arm_inputs(arm))
    indices = np.array([5, 6, 7, 8, 120, 121])
    tokens = block_tokens()[indices]
    whole = policy(indices, tokens, 4, 8).lengths
    reversed_ = policy(indices[::-1], tokens[::-1], 4, 8).lengths[::-1]
    one_by_one = np.concatenate(
        [policy(indices[i : i + 1], tokens[i : i + 1], 4, 8).lengths for i in range(6)]
    )
    # Simulated ranks: rank r takes a contiguous slice of the step's blocks.
    ranks = np.concatenate(
        [
            policy(indices[s], tokens[s], 4, 8).lengths
            for s in (slice(0, 3), slice(3, 6))
        ]
    )
    for other in (reversed_, one_by_one, ranks):
        np.testing.assert_array_equal(other, whole)


@pytest.mark.parametrize("arm", MAIN_ARMS)
def test_end_to_end_each_arm(arm, tmp_path):
    cfg = tiny_config(
        arm,
        training={"reference_source_tokens": 40 * 2 * T, "peak_lr": 1e-2},
    )
    stream = RepeatingStream(block_tokens(8, seed=4))
    trainer = make_trainer(cfg, tmp_path, stream=stream)
    metrics = trainer.train()
    assert all(math.isfinite(m.loss) for m in metrics)
    grouped = [m.loss for m in metrics if m.phase == "grouped"]
    singleton = [m.loss for m in metrics if m.phase == "singleton"]
    if arm == "ntp":
        assert not grouped
    else:
        assert len(grouped) >= 5
        assert grouped[-1] < grouped[0]
    assert len(singleton) >= 5
    assert singleton[-1] < singleton[0]
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == len(metrics)
    assert (tmp_path / "checkpoint.pt").exists()


def test_cpu_fp32_no_autocast(tmp_path):
    cfg = tiny_config("tst", training={"precision": "bf16"})
    model = tiny_model(cfg, cls=SpyTransformer)
    trainer = make_trainer(cfg, tmp_path, model=model)
    trainer.step()
    force_singleton(trainer)
    trainer.step()
    assert model.calls
    assert all(call["logits_dtype"] == torch.float32 for call in model.calls)
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_stream_exhaustion_raises(tmp_path):
    cfg = tiny_config("tst")
    stream = ArrayBlockStream(block_tokens(20))
    trainer = make_trainer(cfg, tmp_path, stream=stream)
    with pytest.raises(StreamExhaustedError, match="exhausted"):
        trainer.train()
    assert stream.state_dict()["cursor"] <= 20


def test_weight_decay_groups(tmp_path):
    cfg = tiny_config("tst", training={"betas": [0.8, 0.9], "weight_decay": 0.05})
    trainer = make_trainer(cfg, tmp_path)
    decay, no_decay = trainer.optimizer.param_groups
    assert isinstance(trainer.optimizer, torch.optim.AdamW)
    assert decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    assert decay["betas"] == no_decay["betas"] == (0.8, 0.9)
    names = {id(p): n for n, p in trainer.model.named_parameters()}
    decay_names = {names[id(p)] for p in decay["params"]}
    no_decay_names = {names[id(p)] for p in no_decay["params"]}
    assert decay_names == {
        n for n, p in trainer.model.named_parameters() if p.dim() >= 2
    }
    assert "embed_tokens.weight" in decay_names
    assert no_decay_names and all("norm" in n for n in no_decay_names)
    assert len(decay_names) + len(no_decay_names) == len(names)


def test_eval_hook_called_at_fractions(tmp_path):
    cfg = tiny_config("tst", training={"eval_compute_fractions": [0.25, 0.5, 1.0]})
    calls = []
    trainer = make_trainer(
        cfg,
        tmp_path,
        eval_hook=lambda t: calls.append(t.budget.compute_fraction(t.total_compute)),
    )
    trainer.train()
    assert len(calls) == 3
    for fraction, got in zip([0.25, 0.5, 1.0], calls):
        assert got >= fraction


def test_eval_peak_memory_excluded_from_training_counters(tmp_path, monkeypatch):
    # Training peaks are read at the end of each step; after the eval hook the allocator's
    # cache and peak stats are reset, so eval allocations never reach the budget counters.
    calls = []
    trainer = make_trainer(
        tiny_config("tst"), tmp_path, eval_hook=lambda t: calls.append("hook")
    )
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device=None: calls.append("synchronize")
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda device=None: calls.append(("reset", device)),
    )
    trainer._evaluate()
    assert calls == ["hook"]
    calls.clear()
    trainer.device = torch.device("cuda", 0)
    trainer._evaluate()
    assert calls == [
        "hook",
        "synchronize",
        "empty_cache",
        ("reset", torch.device("cuda", 0)),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_eval_peak_memory_excluded_cuda(tmp_path):
    big = 1 << 30

    def hook(trainer):
        x = torch.ones(big, dtype=torch.uint8, device=trainer.device)
        del x

    cfg = tiny_config("tst", training={"eval_compute_fractions": [0.25, 0.5]})
    model = tiny_model(cfg, 0).cuda()
    trainer = make_trainer(cfg, tmp_path, model=model, eval_hook=hook)
    trainer.train()
    assert 0 < trainer.budget.peak_memory_allocated < big
    assert 0 < trainer.budget.peak_memory_reserved < big


def _ddp_worker(rank, world_size, init_file, out_dir, result_path):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        cfg = _ddp_config()
        trainer = make_trainer(cfg, out_dir)
        losses = [m.loss for m in trainer.train()]
        if rank == 0:
            torch.save(
                {
                    "losses": losses,
                    "params": [p.detach() for p in trainer.model.parameters()],
                    "budget": trainer.budget.state_dict(),
                    "cursor": trainer.stream.state_dict()["cursor"],
                },
                result_path,
            )
    finally:
        dist.destroy_process_group()


def _ddp_config():
    return tiny_config(
        "random_exact",
        training={"ntp_blocks_per_update": 4, "ntp_blocks_per_microbatch": 1},
    )


def test_ddp_gloo_two_ranks_match_single_process(tmp_path):
    result_path = tmp_path / "ddp.pt"
    mp.spawn(
        _ddp_worker,
        args=(2, str(tmp_path / "init"), str(tmp_path / "ddp"), str(result_path)),
        nprocs=2,
        join=True,
    )
    ddp = torch.load(result_path, weights_only=True)

    trainer = make_trainer(_ddp_config(), tmp_path / "single")
    losses = [m.loss for m in trainer.train()]
    assert len(ddp["losses"]) == len(losses)
    np.testing.assert_allclose(ddp["losses"], losses, rtol=0, atol=1e-5)
    for a, b in zip(ddp["params"], trainer.model.parameters()):
        torch.testing.assert_close(a, b.detach(), atol=1e-5, rtol=0)
    assert ddp["cursor"] == trainer.stream.state_dict()["cursor"]
    single_budget = trainer.budget.state_dict()
    for key in ("wall_time_s", "input_time_s"):
        ddp["budget"].pop(key)
        single_budget.pop(key)
    assert ddp["budget"] == single_budget
    assert (tmp_path / "ddp" / "checkpoint.pt").exists()


def test_chunked_singleton_equals_unchunked(tmp_path):
    tokens = torch.from_numpy(block_tokens(3))
    batch = ntp_batch(tokens, BOS)
    results = []
    for chunk in (3, None):
        cfg = tiny_config("ntp", training={"loss_chunk_size": chunk})
        trainer = make_trainer(cfg, tmp_path / str(chunk))
        nll = trainer.microbatch_nll("singleton", batch)
        nll.backward()
        results.append((nll.detach(), grads(trainer.model)))
    (chunked, chunked_grads), (whole, whole_grads) = results
    torch.testing.assert_close(chunked, whole, rtol=1e-6, atol=0)
    for a, b in zip(chunked_grads, whole_grads):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)

    # Singleton equals ordinary CE over [BOS, x1..x(T-1)] -> x1..xT (T targets per block).
    reference = tiny_model(tiny_config("ntp"))
    inputs = torch.cat([torch.full((3, 1), BOS), tokens[:, :-1]], dim=1)
    logits = reference(input_ids=inputs)
    ce = F.cross_entropy(logits.reshape(-1, V), tokens.reshape(-1), reduction="sum")
    torch.testing.assert_close(chunked, ce.detach(), rtol=1e-6, atol=0)
    assert int(batch.target_count) == 3 * T


class _Float32Recorder(TorchDispatchMode):
    """Record the element count of every float32 tensor an op returns."""

    def __init__(self):
        super().__init__()
        self.numels = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for tensor in pytree.tree_leaves(out):
            if isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32:
                self.numels.append(tensor.numel())
        return out


def test_singleton_loss_no_full_fp32_logits(tmp_path):
    B, chunk = 3, 4
    cfg = tiny_config("ntp", training={"loss_chunk_size": chunk})
    trainer = make_trainer(cfg, tmp_path)
    batch = ntp_batch(torch.from_numpy(block_tokens(B)), BOS)
    logits = torch.randn(B, T, V, dtype=torch.bfloat16, requires_grad=True)
    trainer.forward_model = lambda **kwargs: logits
    full = B * T * V
    saved = []

    def pack(tensor):
        if tensor.dtype == torch.float32:
            saved.append(tensor.numel())
        return tensor

    recorder = _Float32Recorder()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), recorder:
        nll = trainer.microbatch_nll("singleton", batch)
        nll.backward()
    assert recorder.numels, "the recorder saw no float32 tensor"
    assert B * chunk * V in recorder.numels
    assert full not in recorder.numels
    assert full not in saved
    assert logits.grad is not None and logits.grad.dtype == torch.bfloat16


def test_step_synchronizes_before_end_time(tmp_path, monkeypatch):
    trainer = make_trainer(tiny_config("tst"), tmp_path)
    calls = []
    monkeypatch.setattr(timing, "synchronize", lambda device: calls.append(device))
    trainer.step()
    assert calls == [trainer.device]


def test_train_max_steps_then_continue(tmp_path):
    cfg = tiny_config("tst")
    uninterrupted = make_trainer(cfg, tmp_path / "a")
    expected = [m.loss for m in uninterrupted.train()]

    first = make_trainer(cfg, tmp_path / "b")
    head = first.train(max_steps=3)
    assert len(head) == 3
    state = torch.load(tmp_path / "b" / "checkpoint.pt", weights_only=True)
    assert state["step"] == 3
    resumed = Trainer.resume(
        cfg,
        tiny_model(cfg, 99),
        ArrayBlockStream(block_tokens()),
        tmp_path / "b",
        **arm_inputs("tst"),
    )
    tail = resumed.train()
    assert [m.loss for m in head + tail] == expected
    with pytest.raises(ValueError, match="max_steps"):
        resumed.train(max_steps=0)


def test_resume_rejects_other_data_identity(tmp_path):
    cfg = tiny_config("tst")
    identity = {"train_stream_sha256": "a" * 64, "tokenizer_hash": "b" * 64}
    trainer = make_trainer(cfg, tmp_path, data_identity=identity)
    trainer.step()
    trainer.save_checkpoint()
    resume = partial(
        Trainer.resume,
        cfg,
        tiny_model(cfg),
        ArrayBlockStream(block_tokens()),
        tmp_path,
        **arm_inputs("tst"),
    )
    with pytest.raises(ValueError, match="config hash"):
        resume(data_identity={**identity, "tokenizer_hash": "c" * 64})
    with pytest.raises(ValueError, match="config hash"):
        resume()
    assert resume(data_identity=dict(identity)).budget.optimizer_steps == 1
