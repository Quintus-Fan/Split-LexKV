"""Explicit, inspectable defaults for the v1 layout."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SplitLexKVConfig:
    """Static v1 memory settings.

    ``low_layers`` is the number of transformer layers that read persisted
    low-layer KV directly. ``hidden_layers`` is the full backbone depth.
    ``recent_items`` is kept as a prompt and older items are placed in fixed
    blocks. The reference code does not choose these values from evaluation
    results.
    """

    hidden_layers: int = 28
    low_layers: int = 8
    recent_items: int = 5
    older_block_size: int = 16
    kv_group_size: int = 32
    key_bits: int = 4
    value_bits: int = 4
    state_bits: int = 8

    def __post_init__(self) -> None:
        if not 0 < self.low_layers <= self.hidden_layers:
            raise ValueError("low_layers must be within the backbone depth")
        if self.recent_items < 0 or self.older_block_size <= 0:
            raise ValueError("history sizes must be positive")
        if self.kv_group_size <= 0 or self.key_bits not in (4, 8):
            raise ValueError("unsupported key quantization settings")
        if self.value_bits not in (4, 8) or self.state_bits not in (8, 16):
            raise ValueError("unsupported value/state quantization settings")
