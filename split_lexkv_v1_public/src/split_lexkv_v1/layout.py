"""History partitioning with stable logical position anchors."""
from dataclasses import dataclass
from typing import Iterable, Sequence

from .config import SplitLexKVConfig


@dataclass(frozen=True)
class HistoryBlock:
    """One contiguous older-history block.

    ``item_ids`` stay in chronological order. ``position_anchor`` is the
    first logical token position assigned by the host tokenizer. Keeping this
    anchor is important when a block is removed or replaced because positions
    must not be silently compacted.
    """

    block_id: int
    item_ids: tuple[int, ...]
    position_anchor: int
    token_count: int

    def __post_init__(self) -> None:
        if self.block_id < 0 or self.position_anchor < 0:
            raise ValueError("block_id and position_anchor must be non-negative")
        if any(int(item) <= 0 for item in self.item_ids):
            raise ValueError("item IDs must be positive")
        if self.token_count < 0:
            raise ValueError("token_count must be non-negative")


def split_history(
    item_ids: Sequence[int],
    token_lengths: Sequence[int],
    *,
    config: SplitLexKVConfig | None = None,
    first_position: int = 0,
) -> tuple[tuple[int, ...], tuple[HistoryBlock, ...]]:
    """Return the recent items and fixed older blocks.

    The input is chronological, oldest first. Empty or non-positive item IDs
    are ignored together with their token lengths. The returned blocks preserve
    the original order and token-position anchors.
    """

    config = config or SplitLexKVConfig()
    if len(item_ids) != len(token_lengths):
        raise ValueError("item_ids and token_lengths must have equal length")
    clean = [(int(item), int(length)) for item, length in zip(item_ids, token_lengths)
             if int(item) > 0]
    if any(length <= 0 for _, length in clean):
        raise ValueError("token lengths must be positive")
    recent_pairs = clean[-config.recent_items:] if config.recent_items else []
    older = clean[:-len(recent_pairs)] if recent_pairs else clean
    recent = tuple(item for item, _ in recent_pairs)
    blocks = []
    cursor = int(first_position)
    for block_id, start in enumerate(range(0, len(older), config.older_block_size)):
        part = older[start:start + config.older_block_size]
        blocks.append(HistoryBlock(
            block_id=block_id,
            item_ids=tuple(item for item, _ in part),
            position_anchor=cursor,
            token_count=sum(length for _, length in part),
        ))
        cursor += sum(length for _, length in part)
    return recent, tuple(blocks)
