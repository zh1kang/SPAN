import torch
import torch.nn.functional as F

POOLING_MODES = ("mean", "sqrt")


def _is_integer(tensor: torch.Tensor) -> bool:
    return not (
        tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool
    )


def group_ids_from_lengths(
    tokens: torch.Tensor, lengths: torch.Tensor, smax: int, pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split each row of tokens [B, T] into contiguous groups given by lengths [B, K].

    Returns left-aligned ids [B, K, smax] (long) and mask [B, K, smax] (bool): group j of row b is
    tokens[b, c[j-1]:c[j]] with c = cumsum(lengths). Padding slots hold pad_id, which must be a
    valid vocabulary id, and are False in the mask.
    """
    if tokens.dim() != 2 or not _is_integer(tokens):
        raise ValueError(
            f"tokens must be integer [B, T], got {tokens.dtype} {tuple(tokens.shape)}"
        )
    if lengths.dim() != 2 or not _is_integer(lengths):
        raise ValueError(
            f"lengths must be integer [B, K], got {lengths.dtype} {tuple(lengths.shape)}"
        )
    if lengths.shape[0] != tokens.shape[0]:
        raise ValueError(
            f"batch mismatch: tokens {tuple(tokens.shape)}, lengths {tuple(lengths.shape)}"
        )
    if smax < 1:
        raise ValueError(f"smax must be >= 1, got {smax}")
    if pad_id < 0:
        raise ValueError(f"pad_id must be a valid id >= 0, got {pad_id}")
    length = tokens.shape[1]
    if length < 1:
        raise ValueError("tokens must have T >= 1")
    if lengths.min() < 1 or lengths.max() > smax:
        raise ValueError(f"group lengths must be in [1, {smax}]")
    if (lengths.sum(-1) != length).any():
        raise ValueError(f"every row of lengths must sum to T={length}")

    lengths = lengths.long()
    starts = torch.cumsum(lengths, -1) - lengths
    slots = torch.arange(smax, device=tokens.device)
    mask = slots < lengths[..., None]
    index = (starts[..., None] + slots).clamp(max=length - 1)
    ids = tokens.long().gather(1, index.flatten(1)).view_as(index)
    return ids.masked_fill(~mask, pad_id), mask


def pool_embeddings(
    embedding_weight: torch.Tensor,
    group_ids: torch.Tensor,
    mask: torch.Tensor,
    mode: str = "mean",
) -> torch.Tensor:
    """Pool embedding rows per group: s^-1 sum E[x] ('mean') or s^-1/2 sum E[x] ('sqrt').

    embedding_weight [V, D]; group_ids and mask [B, K, Smax]. Masked slots contribute nothing.
    The sum and scale run in FP32; the result [B, K, D] is cast back to embedding_weight.dtype,
    so a singleton group equals the plain embedding lookup.
    """
    if mode not in POOLING_MODES:
        raise ValueError(f"mode must be one of {POOLING_MODES}, got {mode!r}")
    if embedding_weight.dim() != 2:
        raise ValueError(
            f"embedding_weight must be [V, D], got {tuple(embedding_weight.shape)}"
        )
    if group_ids.dim() != 3 or not _is_integer(group_ids):
        raise ValueError(
            f"group_ids must be integer [B, K, Smax], got {group_ids.dtype} {tuple(group_ids.shape)}"
        )
    if mask.dtype != torch.bool:
        raise ValueError(f"mask must be bool, got {mask.dtype}")
    if mask.shape != group_ids.shape:
        raise ValueError(
            f"mask {tuple(mask.shape)} must match group_ids {tuple(group_ids.shape)}"
        )
    sizes = mask.sum(-1, keepdim=True)
    if (sizes == 0).any():
        raise ValueError("every group needs at least one valid slot")

    rows = F.embedding(group_ids, embedding_weight).float()
    summed = rows.masked_fill(~mask[..., None], 0.0).sum(-2)
    scale = sizes.float() if mode == "mean" else sizes.float().sqrt()
    return (summed / scale).to(embedding_weight.dtype)
