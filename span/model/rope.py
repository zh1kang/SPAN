import torch


def rope_cos_sin(
    position_ids: torch.Tensor, head_dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return float32 (cos, sin) of shape [*position_ids.shape, head_dim] for arbitrary integer positions."""
    exponents = (
        torch.arange(0, head_dim, 2, dtype=torch.float32, device=position_ids.device)
        / head_dim
    )
    inv_freq = 1.0 / theta**exponents
    angles = position_ids.to(torch.float32)[..., None] * inv_freq
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x [B, H, P, D] by cos/sin of shape [P, D] or [B, P, D]; math in float32, output in x.dtype."""
    cos, sin = cos.unsqueeze(-3), sin.unsqueeze(-3)
    x32 = x.to(torch.float32)
    return (x32 * cos + rotate_half(x32) * sin).to(x.dtype)
