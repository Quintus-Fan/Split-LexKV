"""Layer-specific read masks for the v1 decoder path."""
import torch


def low_layer_attention_mask(
    base_allowed: torch.Tensor,
    history_allowed: torch.Tensor,
    *,
    history_start: int,
    low_layers: int,
    total_layers: int,
) -> torch.Tensor:
    """Add a low-layer-only mask to an existing attention graph.

    Parameters
    ----------
    base_allowed
        Boolean tensor ``[batch, query, key]``. It already contains causal and
        padding rules for the host model.
    history_allowed
        Boolean tensor ``[batch, history_tokens]``. False entries are hidden
        from the low layers. Upper layers retain all keys in ``base_allowed``.
    history_start
        First history-key column in the full key axis.
    low_layers, total_layers
        Number of directly readable low layers and backbone depth.
    """

    if base_allowed.ndim != 3 or history_allowed.ndim != 2:
        raise ValueError("base_allowed must be [batch, query, key]")
    if base_allowed.shape[0] != history_allowed.shape[0]:
        raise ValueError("batch dimensions differ")
    end = history_start + history_allowed.shape[1]
    if history_start < 0 or end > base_allowed.shape[2]:
        raise ValueError("history slice is outside the key axis")
    if not 0 < low_layers <= total_layers:
        raise ValueError("invalid layer counts")
    allowed = base_allowed[:, None].expand(-1, total_layers, -1, -1).clone()
    allowed[:, :low_layers, :, history_start:end] &= history_allowed[:, None, None, :]
    return allowed


def to_additive_mask(allowed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert a boolean layer mask to an additive attention bias."""

    if allowed.ndim != 4:
        raise ValueError("allowed must be [batch, layer, query, key]")
    return torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, float("-inf"))
