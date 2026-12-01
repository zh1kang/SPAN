"""One training loop for every arm (SPAN.md sections 4.4, 6, 8, 10)."""

import contextlib
import json
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from span.data.blocks import BlockStream
from span.evaluation import timing
from span.grouping import (
    Partition,
    QuantileTable,
    causal_partition,
    derangement,
    fixed_partition,
    pool_embeddings,
    random_exact_partition,
    random_hist_partition,
    span_shuffled_partition,
)
from span.model import Transformer
from span.training.budget import (
    BudgetCounters,
    ScorerCost,
    total_compute,
    train_flops_per_sequence,
)
from span.training.config import ARMS, SCORE_ARMS, RunConfig, config_hash
from span.training.objectives import (
    GroupBatch,
    build_group_batch,
    group_loss,
    group_loss_equal_weight,
    normalize_loss,
    ntp_batch,
)
from span.training.resolution import ResolutionSchedule, cosine_lr

CHECKPOINT_NAME = "checkpoint.pt"
METRICS_NAME = "metrics.jsonl"
# 2: budget scorer counters are measured seconds and tokens; data identity in config_hash.
CHECKPOINT_FORMAT = 2
PAD_ID = 0

# (global block indices [B], tokens [B, T], K, smax) -> Partition with exactly K groups per row.
PartitionPolicy = Callable[[np.ndarray, np.ndarray, int, int], Partition]


@dataclass(frozen=True)
class BlockScores:
    """Boundary scores for the score-based arms.

    array [N, T] float (ndarray or memmap): row i belongs to global block i. table is the frozen
    calibration quantile table; identity names the scorer and score cache (checked on resume).
    """

    array: np.ndarray
    table: QuantileTable
    identity: str


def make_partition_policy(
    arm: str,
    cfg: RunConfig,
    seed: int,
    scores: BlockScores | None = None,
    hist_pool: np.ndarray | None = None,
) -> PartitionPolicy | None:
    """Partition function of an arm; None for ntp, which never groups.

    Every policy depends only on (arm, seed, global block index, scores, K, smax), never on
    batch layout, rank, or resume point.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    rule, gain = cfg.span.threshold, cfg.span.feedback_gain
    if arm == "ntp":
        return None
    if arm == "tst":
        mean = cfg.span.mean_group_size

        def tst(indices, tokens, K, smax):
            partition = fixed_partition(tokens.shape[1], mean, len(indices))
            if partition.lengths.shape[1] != K:
                raise ValueError(
                    f"tst gives K={tokens.shape[1] // mean}, requested K={K}"
                )
            return partition

        return tst
    if arm == "random_exact":
        return lambda indices, tokens, K, smax: random_exact_partition(
            tokens.shape[1], K, smax, seed, indices
        )
    if arm == "random_hist":
        if hist_pool is None:
            raise ValueError("arm random_hist needs hist_pool [M, K]")
        pool = np.asarray(hist_pool)

        def random_hist(indices, tokens, K, smax):
            if pool.ndim != 2 or pool.shape[1] != K:
                raise ValueError(
                    f"hist_pool rows have shape {pool.shape[1:]}, need K={K}"
                )
            return random_hist_partition(pool, indices, seed, smax)

        return random_hist
    if scores is None:
        raise ValueError(f"arm {arm} needs scores (BlockScores)")
    if not isinstance(scores, BlockScores):
        raise TypeError(f"scores must be BlockScores, got {type(scores)}")
    if arm == "span_shuffled":
        donors = derangement(scores.array.shape[0], seed)
        return lambda indices, tokens, K, smax: span_shuffled_partition(
            scores.array, indices, donors, K, smax, scores.table, rule, gain
        )
    return lambda indices, tokens, K, smax: causal_partition(
        np.asarray(scores.array[indices]), K, smax, scores.table, rule, gain
    )


def accumulate_gradients(
    batches: Sequence,
    nll_sum: Callable[[object], torch.Tensor],
    target_count: Callable[[object], torch.Tensor | int],
    *,
    world_size: int = 1,
    all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
    no_sync: Callable[[], contextlib.AbstractContextManager] | None = None,
) -> torch.Tensor:
    """Backpropagate one optimizer step of microbatches with global token normalization.

    The step's target count is summed over microbatches and ranks (all_reduce returns the sum
    over ranks) before the first backward. Each microbatch backpropagates
    normalize_loss(local_sum, global_count, world_size), so after DDP's rank average the gradient
    equals grad(global_sum / global_count). Returns all_reduce(sum of local sums) / global_count.
    no_sync (DDP) wraps every microbatch except the last.
    """
    if not batches:
        raise ValueError("need at least one microbatch")
    reduce = all_reduce if all_reduce is not None else (lambda tensor: tensor)
    local_count = torch.stack([torch.as_tensor(target_count(b)) for b in batches]).sum()
    global_count = reduce(local_count)
    local_total = torch.zeros((), dtype=torch.float32, device=local_count.device)
    last = len(batches) - 1
    for i, batch in enumerate(batches):
        sync = (
            no_sync() if no_sync is not None and i < last else contextlib.nullcontext()
        )
        with sync:
            nll = nll_sum(batch)
            normalize_loss(nll, global_count, world_size).backward()
        local_total = local_total + nll.detach()
    return reduce(local_total) / global_count


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay on 2-D weights (linears and the tied embedding); none on RMSNorm weights."""
    params = list(model.parameters())
    return [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]


def _dist_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
    out = tensor.clone()
    dist.all_reduce(out)
    return out


def _rng_state() -> dict:
    _, key, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "key": torch.from_numpy(key.astype(np.int64)),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
    }


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state(
        (
            "MT19937",
            numpy["key"].numpy().astype(np.uint32),
            numpy["pos"],
            numpy["has_gauss"],
            numpy["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _write_atomic(path: Path, write: Callable) -> None:
    """write(file) into a temp file, fsync, then os.replace onto path; a failure leaves path."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class StepMetrics:
    step: int  # optimizer steps completed, including this one
    phase: str
    K: int
    smax: int
    lr: float
    loss: float  # global_sum / global_count over the whole update
    grad_norm: float  # before clipping
    progress: float  # resolution progress at the step start
    update_blocks: int
    update_source_tokens: int
    update_executed_positions: int
    update_target_tokens: int


class Trainer:
    """Shared loop: resolution schedule, partition, pool, forward, loss, accounting, checkpoint.

    Under torchrun (process group initialized) the model is wrapped in DDP; rank r takes the
    r-th contiguous slice of each update's global blocks and only rank 0 writes files.

    data_identity (span.data.pipeline.data_identity) enters the config hash, so a resume needs
    the same verified data; it is required for file-backed streams and is None only for
    in-memory streams. scorer_cost (score arms) charges the measured scorer cost to the budget.
    checkpoint_hook runs on rank 0 after each checkpoint is written (the run manifest).
    """

    def __init__(
        self,
        cfg: RunConfig,
        model: Transformer,
        stream: BlockStream,
        out_dir,
        scores: BlockScores | None = None,
        hist_pool: np.ndarray | None = None,
        all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
        eval_hook: Callable[["Trainer"], None] | None = None,
        *,
        data_identity: Mapping[str, str] | None = None,
        scorer_cost: ScorerCost | None = None,
        checkpoint_hook: Callable[["Trainer"], None] | None = None,
    ):
        training = cfg.training
        self.T = training.source_block_size
        if model.config != cfg.model:
            raise ValueError(
                f"model config {model.config} differs from cfg.model {cfg.model}"
            )
        if stream.T != self.T:
            raise ValueError(
                f"stream T={stream.T} differs from source_block_size={self.T}"
            )
        if (scores is not None) != (cfg.arm in SCORE_ARMS):
            raise ValueError(
                f"scores are required for {sorted(SCORE_ARMS)} and only for them"
            )
        if scores is not None and scores.array.shape[1] != self.T:
            raise ValueError(
                f"score array has T={scores.array.shape[1]} per block, "
                f"but source_block_size is {self.T}"
            )
        if (hist_pool is not None) != (cfg.arm == "random_hist"):
            raise ValueError("hist_pool is required for random_hist and only for it")
        if scorer_cost is not None:
            if scores is None:
                raise ValueError("scorer_cost is only for arms with scores")
            if scorer_cost.T != self.T:
                raise ValueError(
                    f"scorer_cost T={scorer_cost.T} differs from source_block_size={self.T}"
                )
        file_hash = stream.state_dict().get("file_hash")
        if file_hash is not None:
            if data_identity is None:
                raise ValueError("a file-backed stream needs data_identity")
            if data_identity.get("train_stream_sha256") != file_hash:
                raise ValueError(
                    "data_identity train_stream_sha256 does not match the stream's file hash"
                )

        distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if distributed else 0
        self.world_size = dist.get_world_size() if distributed else 1
        per_rank = training.ntp_blocks_per_microbatch * self.world_size
        if training.ntp_blocks_per_update % per_rank:
            raise ValueError(
                f"ntp_blocks_per_update={training.ntp_blocks_per_update} must be a multiple "
                f"of ntp_blocks_per_microbatch * world_size = {per_rank}"
            )

        self.cfg = cfg
        self.model = model
        self.stream = stream
        self.out_dir = Path(out_dir)
        self.eval_hook = eval_hook
        self.checkpoint_hook = checkpoint_hook
        self.device = next(model.parameters()).device
        if self.world_size > 1:
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            self.forward_model = DistributedDataParallel(model, device_ids=device_ids)
            self.all_reduce = all_reduce if all_reduce is not None else _dist_all_reduce
        else:
            self.forward_model = model
            self.all_reduce = all_reduce
        # One optimizer for the whole run; the resolution switch never rebuilds it.
        self.optimizer = torch.optim.AdamW(
            param_groups(model, training.weight_decay),
            lr=training.peak_lr,
            betas=training.betas,
        )
        self.schedule = ResolutionSchedule(
            cfg.span.grouped_compute_fraction,
            cfg.span.mean_group_size,
            cfg.span.max_group_size,
        )
        self.total_compute = total_compute(
            cfg.model, training.reference_source_tokens, self.T
        )
        self.budget = BudgetCounters()
        self.partition_policy = make_partition_policy(
            cfg.arm, cfg, cfg.seed, scores, hist_pool
        )
        self.data_identity = None if data_identity is None else dict(data_identity)
        self.config_hash = config_hash(cfg, self.data_identity)
        self.scorer_identity = scores.identity if scores is not None else None
        self.scorer_cost = scorer_cost
        if scorer_cost is not None:
            # Once per run: resume replaces the budget with the checkpoint's, which holds it.
            self.budget.record_scorer_cost(
                scorer_cost.one_time_seconds, scorer_cost.one_time_tokens, 0.0, 0
            )

    @classmethod
    def resume(
        cls,
        cfg: RunConfig,
        model: Transformer,
        stream: BlockStream,
        out_dir,
        scores: BlockScores | None = None,
        hist_pool: np.ndarray | None = None,
        all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
        eval_hook: Callable[["Trainer"], None] | None = None,
        *,
        data_identity: Mapping[str, str] | None = None,
        scorer_cost: ScorerCost | None = None,
        checkpoint_hook: Callable[["Trainer"], None] | None = None,
    ) -> "Trainer":
        trainer = cls(
            cfg,
            model,
            stream,
            out_dir,
            scores,
            hist_pool,
            all_reduce,
            eval_hook,
            data_identity=data_identity,
            scorer_cost=scorer_cost,
            checkpoint_hook=checkpoint_hook,
        )
        trainer.load_checkpoint()
        return trainer

    def _autocast(self):
        if self.device.type == "cuda" and self.cfg.training.precision == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def build_batch(
        self,
        phase: str,
        block_indices: np.ndarray,
        tokens: np.ndarray,
        K: int,
        smax: int,
    ) -> GroupBatch:
        """One microbatch: ntp_batch in the singleton phase, else the arm's exact-K partition."""
        tokens_t = torch.from_numpy(np.ascontiguousarray(tokens)).to(self.device)
        bos = self.cfg.data.bos_id
        if phase == "singleton":
            return ntp_batch(tokens_t, bos, PAD_ID)
        if self.partition_policy is None:
            raise ValueError(f"arm {self.cfg.arm} has no grouped phase")
        partition = self.partition_policy(block_indices, tokens, K, smax)
        lengths = torch.from_numpy(partition.lengths).to(self.device)
        return build_group_batch(
            tokens_t, lengths, bos, smax, self.cfg.span.position_mode, PAD_ID
        )

    def microbatch_count(self, batch: GroupBatch) -> torch.Tensor:
        """Normalizer of one microbatch: target tokens, or groups with a target (equal_group)."""
        if self.cfg.span.loss_weighting == "equal_group":
            return (batch.target_mask.sum(-1) > 0).sum()
        return batch.target_count

    def microbatch_nll(self, phase: str, batch: GroupBatch) -> torch.Tensor:
        """FP32 summed nll of one microbatch. The model sees only ids/embeddings and positions.

        The loss takes FP32 log-softmax in slices of loss_chunk_size positions, so no FP32 copy
        of the full [B, P, V] logits exists.
        """
        if phase == "singleton":
            # Exact NTP: input_ids [BOS, x1..x(T-1)], default positions 0..T-1, targets
            # x1..xT as one-token groups, so the source-token loss is plain CE.
            with self._autocast():
                logits = self.forward_model(input_ids=batch.input_ids[..., 0])
            nll, _ = group_loss(
                logits,
                batch.target_ids,
                batch.target_mask,
                self.cfg.training.loss_chunk_size,
            )
            return nll
        embeds = pool_embeddings(
            self.model.embed_tokens.weight,
            batch.input_ids,
            batch.input_mask,
            self.cfg.span.pooling,
        )
        with self._autocast():
            logits = self.forward_model(
                inputs_embeds=embeds, position_ids=batch.position_ids
            )
        loss = (
            group_loss_equal_weight
            if self.cfg.span.loss_weighting == "equal_group"
            else group_loss
        )
        nll, _ = loss(
            logits,
            batch.target_ids,
            batch.target_mask,
            self.cfg.training.loss_chunk_size,
        )
        return nll

    def step(self) -> StepMetrics:
        """One optimizer update. Phase and K come from progress at the step start."""
        started = time.perf_counter()
        training = self.cfg.training
        T = self.T
        fraction = self.budget.compute_fraction(self.total_compute)
        if fraction >= 1.0:
            raise RuntimeError(f"compute budget spent (fraction {fraction:.6f})")
        progress = self.schedule.progress(fraction, self.budget.optimizer_steps)
        phase = self.schedule.phase(progress)
        K, smax = self.schedule.group_count(progress, T)
        # Equal executed positions per update in both phases: T / K times more blocks of K.
        scale = T // K
        n_update = training.ntp_blocks_per_update * scale
        n_micro = training.ntp_blocks_per_microbatch * scale
        step_flops = n_update * train_flops_per_sequence(self.cfg.model, K)
        lr = cosine_lr(
            (self.budget.compute_flops + step_flops) / self.total_compute,
            training.peak_lr,
            training.warmup_compute_fraction,
            training.min_lr_ratio,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        indices, tokens = self.stream.next_blocks(n_update)
        per_rank = n_update // self.world_size
        first = self.rank * per_rank
        batches = [
            self.build_batch(
                phase, indices[s : s + n_micro], tokens[s : s + n_micro], K, smax
            )
            for s in range(first, first + per_rank, n_micro)
        ]
        input_time = time.perf_counter() - started

        no_sync = (
            self.forward_model.no_sync
            if isinstance(self.forward_model, DistributedDataParallel)
            else None
        )
        loss = accumulate_gradients(
            batches,
            partial(self.microbatch_nll, phase),
            self.microbatch_count,
            world_size=self.world_size,
            all_reduce=self.all_reduce,
            no_sync=no_sync,
        )
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), training.grad_clip
        )
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(
                f"non-finite gradient norm at step {self.budget.optimizer_steps}"
            )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        # Counters are global: every rank records the whole update in the same layout.
        for s in range(0, n_update, n_micro):
            self.budget.record_microbatch(
                self.cfg.model,
                batch_size=n_micro,
                positions=K,
                valid_positions=n_micro * K,
                target_tokens=n_micro * T,
                source_tokens=n_micro * T,
                block_indices=indices[s : s + n_micro],
                phase=phase,
            )
        self.budget.record_step(phase)
        if self.scorer_cost is not None and phase == "grouped":
            # Only grouped steps read scores: charge cache scoring of the blocks partitioned.
            self.budget.record_scorer_cost(
                0.0, 0, n_update * self.scorer_cost.seconds_per_block, n_update * T
            )
        metrics = StepMetrics(
            step=self.budget.optimizer_steps,
            phase=phase,
            K=K,
            smax=smax,
            lr=lr,
            loss=loss.item(),
            grad_norm=grad_norm.item(),
            progress=progress,
            update_blocks=n_update,
            update_source_tokens=n_update * T,
            update_executed_positions=n_update * K,
            update_target_tokens=n_update * T,
        )
        if self.device.type == "cuda":
            self.budget.peak_memory_allocated = max(
                self.budget.peak_memory_allocated,
                torch.cuda.max_memory_allocated(self.device),
            )
            self.budget.peak_memory_reserved = max(
                self.budget.peak_memory_reserved,
                torch.cuda.max_memory_reserved(self.device),
            )
        self.budget.input_time_s += input_time
        timing.synchronize(self.device)  # wall time includes queued accelerator work
        self.budget.wall_time_s += time.perf_counter() - started
        if self.rank == 0:
            self._log(metrics)
        return metrics

    def _log(self, metrics: StepMetrics) -> None:
        self.log_record(
            {
                "kind": "train",
                **asdict(metrics),
                "compute_fraction": self.budget.compute_fraction(self.total_compute),
                **self.budget.metrics(),
            }
        )

    def log_record(self, record: dict) -> None:
        """Append one JSON line to out_dir/metrics.jsonl (rank 0 only).

        Every record has "kind" and "step"; resume drops records of steps after the checkpoint.
        """
        if self.rank != 0:
            return
        if "kind" not in record or "step" not in record:
            raise ValueError("a metrics record needs 'kind' and 'step'")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / METRICS_NAME, "a") as handle:
            handle.write(json.dumps(record) + "\n")

    def _evaluate(self) -> None:
        """Run the eval hook without changing the training peak-memory counters."""
        self.eval_hook(self)
        if self.device.type == "cuda":
            # step() reads the peaks into the budget before this; dropping eval's cached blocks
            # and resetting the peaks keeps eval memory out of the next step's values.
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

    @property
    def complete(self) -> bool:
        """True once the start-of-step compute fraction has reached 1."""
        return self.budget.compute_fraction(self.total_compute) >= 1.0

    def train(self, max_steps: int | None = None) -> list[StepMetrics]:
        """Step until the start-of-step compute fraction reaches 1 (overshoot < one step).

        max_steps stops after that many steps of this call. The last step is checkpointed.
        """
        if max_steps is not None and max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        training = self.cfg.training
        results = []
        saved = True
        fraction = self.budget.compute_fraction(self.total_compute)
        while fraction < 1.0 and (max_steps is None or len(results) < max_steps):
            results.append(self.step())
            before, fraction = (
                fraction,
                self.budget.compute_fraction(self.total_compute),
            )
            if self.eval_hook is not None:
                for target in training.eval_compute_fractions:
                    if before < target <= fraction:
                        self._evaluate()
            saved = (
                self.budget.optimizer_steps % training.checkpoint_interval_steps == 0
            )
            if saved:
                self.save_checkpoint()
        if not saved:
            self.save_checkpoint()
        return results

    def _state(self) -> dict:
        return {
            "format_version": CHECKPOINT_FORMAT,
            "step": self.budget.optimizer_steps,
            "config_hash": self.config_hash,
            "scorer_identity": self.scorer_identity,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "budget": self.budget.state_dict(),
            "stream": self.stream.state_dict(),
            "rng": _rng_state(),
        }

    def save_checkpoint(self) -> None:
        """Atomically write out_dir/checkpoint.pt (rank 0), then run checkpoint_hook there;
        other ranks wait for both."""
        if self.rank == 0:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            state = self._state()
            _write_atomic(
                self.out_dir / CHECKPOINT_NAME, lambda handle: torch.save(state, handle)
            )
            if self.checkpoint_hook is not None:
                self.checkpoint_hook(self)
        if self.world_size > 1:
            dist.barrier()

    def load_checkpoint(self) -> None:
        path = self.out_dir / CHECKPOINT_NAME
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format_version") != CHECKPOINT_FORMAT:
            raise ValueError(
                f"{path}: format_version {state.get('format_version')} != {CHECKPOINT_FORMAT}"
            )
        if state["config_hash"] != self.config_hash:
            raise ValueError(
                f"{path}: config hash {state['config_hash']} differs from the current "
                f"config hash {self.config_hash}; resume needs the same resolved config"
            )
        if state["scorer_identity"] != self.scorer_identity:
            raise ValueError(
                f"{path}: scorer identity {state['scorer_identity']!r} differs from "
                f"{self.scorer_identity!r}"
            )
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.budget.load_state_dict(state["budget"])
        self.stream.load_state_dict(state["stream"])
        _set_rng_state(state["rng"])
        if state["step"] != self.budget.optimizer_steps:
            raise ValueError(f"{path}: step and budget counters disagree")
        if self.rank == 0:
            self._truncate_metrics(state["step"])

    def _truncate_metrics(self, step: int) -> None:
        """Drop metric lines (train and eval) of steps after the checkpoint; they run again."""
        path = self.out_dir / METRICS_NAME
        if not path.exists():
            return
        lines = [
            line
            for line in path.read_text().splitlines()
            if line and json.loads(line)["step"] <= step
        ]
        text = "".join(line + "\n" for line in lines).encode()
        _write_atomic(path, lambda handle: handle.write(text))
