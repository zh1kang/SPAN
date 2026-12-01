from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from span.grouping.pooling import _is_integer, group_ids_from_lengths

POSITION_MODES = ("latent", "end")


@dataclass(frozen=True)
class GroupBatch:
    """Next-group inputs [BOS, G1..G(K-1)] and targets [G1..GK] for blocks of equal T and K."""

    input_ids: torch.Tensor  # [B, K, Smax] long
    input_mask: torch.Tensor  # [B, K, Smax] bool
    target_ids: torch.Tensor  # [B, K, Smax] long
    target_mask: torch.Tensor  # [B, K, Smax] bool
    position_ids: torch.Tensor  # [B, K] long
    target_count: torch.Tensor  # 0-dim int64, target_mask.sum()


def build_group_batch(
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    bos_id: int,
    smax: int,
    position_mode: str = "latent",
    pad_id: int = 0,
) -> GroupBatch:
    """Shift by one group: input j is G_j (G_0 = singleton BOS) and target j is G_{j+1}.

    position_mode 'latent' gives positions 0..K-1. 'end' gives BOS position 0 and input group G_j
    the 1-indexed source position of its last token, so every input position precedes its target.
    """
    if position_mode not in POSITION_MODES:
        raise ValueError(
            f"position_mode must be one of {POSITION_MODES}, got {position_mode!r}"
        )
    if bos_id < 0:
        raise ValueError(f"bos_id must be a valid id >= 0, got {bos_id}")
    target_ids, target_mask = group_ids_from_lengths(tokens, lengths, smax, pad_id)
    batch, groups, _ = target_ids.shape
    device = target_ids.device

    bos_ids = torch.full((batch, 1, smax), pad_id, dtype=torch.long, device=device)
    bos_ids[..., 0] = bos_id
    bos_mask = torch.zeros(batch, 1, smax, dtype=torch.bool, device=device)
    bos_mask[..., 0] = True
    input_ids = torch.cat([bos_ids, target_ids[:, :-1]], dim=1)
    input_mask = torch.cat([bos_mask, target_mask[:, :-1]], dim=1)

    if position_mode == "latent":
        position_ids = torch.arange(groups, device=device).expand(batch, groups)
    else:
        ends = torch.cumsum(lengths.long(), -1)
        position_ids = torch.cat([torch.zeros_like(ends[:, :1]), ends[:, :-1]], dim=1)
    return GroupBatch(
        input_ids=input_ids,
        input_mask=input_mask,
        target_ids=target_ids,
        target_mask=target_mask,
        position_ids=position_ids,
        target_count=target_mask.sum(),
    )


def ntp_batch(tokens: torch.Tensor, bos_id: int, pad_id: int = 0) -> GroupBatch:
    """Singleton groups: inputs [BOS, x1..x(T-1)], targets x1..xT, positions 0..T-1."""
    lengths = torch.ones(tokens.shape, dtype=torch.long, device=tokens.device)
    return build_group_batch(
        tokens, lengths, bos_id, smax=1, position_mode="latent", pad_id=pad_id
    )


def _validate_loss_inputs(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    target_mask: torch.Tensor,
    chunk_size: int | None,
) -> None:
    if logits.dim() != 3:
        raise ValueError(f"logits must be [B, K, V], got {tuple(logits.shape)}")
    if target_ids.dim() != 3 or not _is_integer(target_ids):
        raise ValueError(
            f"target_ids must be integer [B, K, Smax], got {target_ids.dtype} {tuple(target_ids.shape)}"
        )
    if target_mask.dtype != torch.bool:
        raise ValueError(f"target_mask must be bool, got {target_mask.dtype}")
    if target_mask.shape != target_ids.shape:
        raise ValueError(
            f"target_mask {tuple(target_mask.shape)} must match target_ids {tuple(target_ids.shape)}"
        )
    if target_ids.shape[:2] != logits.shape[:2]:
        raise ValueError(
            f"logits {tuple(logits.shape)} and target_ids {tuple(target_ids.shape)} differ in B or K"
        )
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if target_ids.numel() and (
        target_ids.min() < 0 or target_ids.max() >= logits.shape[-1]
    ):
        raise ValueError(
            f"target_ids must be in [0, {logits.shape[-1]}), including padding"
        )


def _slot_nll(
    logits: torch.Tensor, target_ids: torch.Tensor, target_mask: torch.Tensor
) -> torch.Tensor:
    """FP32 -log softmax(logits)[target] per slot [B, k, Smax]; exactly 0 at padding."""
    z = logits.float()
    log_z = torch.logsumexp(z, dim=-1, keepdim=True)
    selected = z.gather(-1, target_ids.long())
    return (log_z - selected).masked_fill(~target_mask, 0.0)


def _chunked_slot_nll(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    target_mask: torch.Tensor,
    chunk_size: int | None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield (slot nll, mask) per K slice.

    Without chunk_size this is one slice. With chunk_size, each slice is recomputed in backward,
    so at most one FP32 [B, chunk_size, V] copy of the logits exists at a time.
    """
    if chunk_size is None:
        yield _slot_nll(logits, target_ids, target_mask), target_mask
        return
    for start in range(0, logits.shape[1], chunk_size):
        part = slice(start, start + chunk_size)
        nll = checkpoint(
            _slot_nll,
            logits[:, part],
            target_ids[:, part],
            target_mask[:, part],
            use_reentrant=False,
        )
        yield nll, target_mask[:, part]


def group_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    target_mask: torch.Tensor,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Source-token-weighted next-group loss numerator and denominator.

    logits [B, K, V]; target_ids [B, K, Smax], padded with a valid id; target_mask [B, K, Smax].
    Returns (nll_sum, target_count): nll_sum = sum over valid slots of -log p_j(x) in FP32, which
    equals sum_j s_j * CE(q_j, p_j) for the empirical target distribution q_j. Repeated ids count
    once per occurrence; padding contributes 0. Divide with normalize_loss.
    """
    _validate_loss_inputs(logits, target_ids, target_mask, chunk_size)
    nll_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
    for nll, _ in _chunked_slot_nll(logits, target_ids, target_mask, chunk_size):
        nll_sum = nll_sum + nll.sum()
    return nll_sum, target_mask.sum()


def group_loss_equal_weight(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    target_mask: torch.Tensor,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Equal-group weighting ablation: (sum_j ell_j in FP32, number of groups with a valid target).

    ell_j is the mean nll over the valid slots of group j. Dividing the summed numerators by the
    summed group counts gives K^-1 sum_j ell_j, which weights tokens in small groups more heavily.
    """
    _validate_loss_inputs(logits, target_ids, target_mask, chunk_size)
    total = torch.zeros((), dtype=torch.float32, device=logits.device)
    for nll, mask in _chunked_slot_nll(logits, target_ids, target_mask, chunk_size):
        sizes = mask.sum(-1)
        total = total + (nll.sum(-1) / sizes.clamp(min=1)).sum()
    return total, (target_mask.sum(-1) > 0).sum()


def normalize_loss(
    nll_sum: torch.Tensor, global_count: int | torch.Tensor, world_size: int = 1
) -> torch.Tensor:
    """Return nll_sum * world_size / global_count.

    The global loss is the nll summed over all microbatches and ranks of one optimizer step,
    divided by the global target count. Each microbatch backpropagates its own local nll_sum
    divided by that step-wide count, so accumulated gradients equal grad(global_sum / global_count)
    even when microbatches hold different target counts. DDP averages gradients over ranks, so
    multiplying by world_size makes that average equal grad(global_sum / global_count).
    global_count comes from the target masks before the forward pass; under DDP the caller sums
    it over ranks with all_reduce.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if global_count <= 0:
        raise ValueError(f"global_count must be > 0, got {global_count}")
    return nll_sum * world_size / global_count
