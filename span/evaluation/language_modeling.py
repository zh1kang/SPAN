"""Ordinary autoregressive evaluation for every arm (SPAN.md 11.1 and 11.4).

A window (doc, start, L) of a split's token store is scored as next-token prediction: input
[BOS, x0..x(L-2)] at positions 0..L-1, targets x0..x(L-1). BOS is input only and has 0 bytes.
Two streams of windows over the same documents:
- filtered: the full T-token blocks of the training filter (full_block_index), primary;
- unfiltered: every document in consecutive windows of up to T tokens (eval_windows), with
  short documents and tails.
Every full window of the unfiltered stream is a filtered window, so one scoring pass serves both.
The grouping policy of the trained arm is never used.
"""

import contextlib
import math
import os
from collections.abc import Callable

import numpy as np
import torch
import torch.distributed as dist

from span.data.blocks import SplitTokens, eval_windows, full_block_index, window_bytes
from span.evaluation.timing import Timer

# A valid id; padded targets are masked and padded inputs follow every valid one.
PAD_ID = 0
LOSS_CHUNK = 128  # positions per FP32 log-softmax slice


def filtered_windows(offsets: np.ndarray, T: int) -> np.ndarray:
    """(doc, start, T) of every full T-token block inside one document, in document order."""
    index, _ = full_block_index(offsets, T)
    return np.concatenate([index, np.full((len(index), 1), T, dtype=np.int64)], axis=1)


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def window_nll(
    model: torch.nn.Module,
    tokens: SplitTokens,
    windows: np.ndarray,
    bos_id: int,
    batch_size: int,
    precision: str,
) -> tuple[np.ndarray, np.ndarray]:
    """(summed nll float64 [W], target count int64 [W]) of each window.

    Windows are right padded within a batch; causal attention keeps padding out of every valid
    position, and padded targets contribute exactly 0. Log-softmax runs in FP32 slices. The
    model runs in eval mode without gradients; its training mode is restored.
    """
    windows = np.asarray(windows, dtype=np.int64)
    if windows.ndim != 2 or windows.shape[1] != 3 or (windows[:, 2] < 1).any():
        raise ValueError("windows must be int [W, 3] rows (doc, start, length >= 1)")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    device = next(model.parameters()).device
    nll = np.zeros(len(windows), dtype=np.float64)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for s in range(0, len(windows), batch_size):
                batch = windows[s : s + batch_size]
                L = int(batch[:, 2].max())
                ids = np.full((len(batch), L), PAD_ID, dtype=np.int64)
                mask = np.zeros((len(batch), L), dtype=bool)
                for r, (doc, start, length) in enumerate(batch):
                    first = tokens.offsets[doc] + start
                    ids[r, :length] = tokens.tokens[first : first + length]
                    mask[r, :length] = True
                targets = torch.from_numpy(ids).to(device)
                valid = torch.from_numpy(mask).to(device)
                bos = torch.full(
                    (len(batch), 1), bos_id, dtype=torch.long, device=device
                )
                with _autocast(device, precision):
                    logits = model(input_ids=torch.cat([bos, targets[:, :-1]], dim=1))
                total = torch.zeros(len(batch), dtype=torch.float64, device=device)
                for c in range(0, L, LOSS_CHUNK):
                    part = slice(c, c + LOSS_CHUNK)
                    log_probs = torch.log_softmax(logits[:, part].float(), dim=-1)
                    picked = log_probs.gather(-1, targets[:, part, None])[..., 0]
                    total += (
                        (-picked).masked_fill(~valid[:, part], 0.0).double().sum(-1)
                    )
                nll[s : s + len(batch)] = total.cpu().numpy()
    finally:
        model.train(was_training)
    return nll, windows[:, 2].copy()


def summarize(
    nll: np.ndarray, targets: np.ndarray, window_bytes: np.ndarray, doc_ids: np.ndarray
) -> dict:
    """Token-weighted NLL (nats), perplexity exp(NLL), and bits per UTF-8 byte."""
    nll_sum, n_targets = float(np.sum(nll)), int(np.sum(targets))
    n_bytes = int(np.sum(window_bytes))
    if n_targets == 0 or n_bytes == 0:
        raise ValueError("no target tokens or bytes to evaluate")
    mean = nll_sum / n_targets
    return {
        "nll": mean,
        "perplexity": math.exp(mean),
        "bits_per_byte": nll_sum / (math.log(2) * n_bytes),
        "nll_sum": nll_sum,
        "windows": len(nll),
        "docs": len(np.unique(doc_ids)),
        "target_tokens": n_targets,
        "utf8_bytes": n_bytes,
    }


def bootstrap_ci(
    nll: np.ndarray,
    targets: np.ndarray,
    doc_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
    weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Percentile interval of sum(nll) / sum(weights) under resampling documents.

    Documents, not windows or tokens, are the independent unit: each resample draws documents
    with replacement and keeps all their windows. weights defaults to targets (NLL per token);
    byte counts give nats per byte.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    weights = targets if weights is None else weights
    _, doc = np.unique(np.asarray(doc_ids), return_inverse=True)
    doc_nll = np.bincount(doc, weights=np.asarray(nll, dtype=np.float64))
    doc_weight = np.bincount(doc, weights=np.asarray(weights, dtype=np.float64))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_resamples)
    for i in range(n_resamples):
        pick = rng.integers(0, len(doc_nll), size=len(doc_nll))
        stats[i] = doc_nll[pick].sum() / doc_weight[pick].sum()
    tail = 100.0 * (1.0 - level) / 2.0
    low, high = np.percentile(stats, [tail, 100.0 - tail])
    return float(low), float(high)


def split_windows(tokens: SplitTokens, T: int) -> tuple[np.ndarray, np.ndarray]:
    """(unfiltered windows [W, 3], bool [W] mask of the filtered ones) of a split."""
    windows = eval_windows(tokens.offsets, T)
    full = windows[:, 2] == T
    if not np.array_equal(windows[full], filtered_windows(tokens.offsets, T)):
        raise AssertionError("full unfiltered windows differ from the filtered blocks")
    return windows, full


def stream_stats(
    windows: np.ndarray,
    full: np.ndarray,
    nll: np.ndarray,
    nbytes: np.ndarray,
    ci: bool,
    n_resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """{"filtered": stats, "unfiltered": stats} from per-window NLL sums and byte counts."""
    targets = windows[:, 2]
    out = {}
    for stream, rows in (("filtered", full), ("unfiltered", slice(None))):
        args = (nll[rows], targets[rows], windows[rows, 0])
        stats = summarize(nll[rows], targets[rows], nbytes[rows], windows[rows, 0])
        if ci:
            settings = {"n_resamples": n_resamples, "seed": seed, "level": level}
            low, high = bootstrap_ci(*args, **settings)
            byte_low, byte_high = bootstrap_ci(*args, **settings, weights=nbytes[rows])
            stats |= {
                "nll_ci": [low, high],
                "perplexity_ci": [math.exp(low), math.exp(high)],
                "bits_per_byte_ci": [byte_low / math.log(2), byte_high / math.log(2)],
                "bootstrap": {"unit": "document", **settings},
            }
        out[stream] = stats
    return out


def evaluate_tokens(
    model: torch.nn.Module,
    tokens: SplitTokens,
    byte_lengths: np.ndarray,
    T: int,
    bos_id: int,
    batch_size: int,
    precision: str,
    ci: bool,
    n_resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """{"filtered": stats, "unfiltered": stats} of one split; ci adds document-bootstrap CIs."""
    windows, full = split_windows(tokens, T)
    nll, _ = window_nll(model, tokens, windows, bos_id, batch_size, precision)
    nbytes = window_bytes(tokens, windows, byte_lengths)
    return stream_stats(windows, full, nll, nbytes, ci, n_resamples, seed, level)


def evaluate_split(
    model: torch.nn.Module,
    root: str | os.PathLike,
    split: str,
    T: int,
    bos_id: int,
    batch_size: int,
    precision: str,
    ci: bool,
) -> dict:
    """evaluate_tokens on the verified dev or test split of a prepared root."""
    from span.data.pipeline import open_eval_split  # imports pyarrow and tokenizers

    tokens, byte_lengths = open_eval_split(root, split)
    return evaluate_tokens(
        model, tokens, byte_lengths, T, bos_id, batch_size, precision, ci
    )


def make_eval_hook(
    tokens: SplitTokens, byte_lengths: np.ndarray, split: str, batch_size: int
) -> Callable:
    """Trainer eval_hook: evaluate both streams (no CI); rank 0 logs an eval record.

    Under DDP rank r scores windows r, r + world_size, ...; an all_reduce of the zero-filled
    per-window sums joins them, so every rank works and none waits for a whole evaluation.
    Evaluation uses no random numbers and leaves parameters, optimizer, and stream untouched,
    so training is unchanged.
    """

    def hook(trainer) -> None:
        cfg = trainer.cfg
        T = cfg.training.source_block_size
        with Timer(trainer.device) as timer:
            windows, full = split_windows(tokens, T)
            nll = np.zeros(len(windows), dtype=np.float64)
            mine = slice(trainer.rank, None, trainer.world_size)
            nll[mine], _ = window_nll(
                trainer.model,
                tokens,
                windows[mine],
                cfg.data.bos_id,
                batch_size,
                cfg.training.precision,
            )
            if trainer.world_size > 1:
                joined = torch.from_numpy(nll).to(trainer.device)
                dist.all_reduce(joined)
                nll = joined.cpu().numpy()
        if trainer.rank != 0:
            return
        nbytes = window_bytes(tokens, windows, byte_lengths)
        result = stream_stats(windows, full, nll, nbytes, ci=False)
        budget = trainer.budget
        trainer.log_record(
            {
                "kind": "eval",
                "step": budget.optimizer_steps,
                "split": split,
                "compute_fraction": budget.compute_fraction(trainer.total_compute),
                "compute_flops": budget.compute_flops,
                "source_tokens": budget.source_tokens,
                "wall_time_s": budget.wall_time_s,
                "eval_seconds": timer.seconds,
                **result,
            }
        )

    return hook


def greedy_generate(
    model: torch.nn.Module, prompt_ids: torch.Tensor, max_new_tokens: int
) -> torch.Tensor:
    """Prompt plus max_new_tokens argmax tokens, each from a full forward on the prefix."""
    ids = torch.as_tensor(prompt_ids, dtype=torch.long)
    if ids.dim() != 1 or len(ids) < 1 or max_new_tokens < 0:
        raise ValueError("prompt_ids must be a non-empty 1-D id tensor")
    longest = len(ids) + max_new_tokens - 1
    if longest > model.config.max_context:
        raise ValueError(
            f"prefix of {longest} tokens exceeds max_context={model.config.max_context}"
        )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(input_ids=ids[None])
                ids = torch.cat([ids, logits[0, -1].argmax().reshape(1)])
    finally:
        model.train(was_training)
    return ids
