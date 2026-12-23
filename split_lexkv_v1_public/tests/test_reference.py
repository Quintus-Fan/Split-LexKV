import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from split_lexkv_v1 import (SplitLexKVConfig, low_layer_attention_mask,
                            pack_block, split_history, unpack_block)


def test_history_partition_keeps_recent_suffix_and_anchors():
    recent, blocks = split_history([1, 2, 3, 4, 5, 6], [2, 2, 3, 2, 1, 4],
                                   config=SplitLexKVConfig(recent_items=2, older_block_size=2))
    assert recent == (5, 6)
    assert [b.item_ids for b in blocks] == [(1, 2), (3, 4)]
    assert [b.position_anchor for b in blocks] == [0, 4]


def test_pack_round_trip_is_finite_and_position_stable():
    key = torch.randn(2, 7, 2, 8)
    value = torch.randn_like(key)
    state = torch.randn(7, 16)
    positions = np.array([3, 4, 7, 8, 9, 12, 13])
    record = pack_block(key, value, positions=positions, raw_token_count=20, state=state)
    restored = unpack_block(record.to_bytes())
    np.testing.assert_array_equal(restored["positions"], positions)
    assert restored["raw_token_count"] == 20
    assert restored["state"].shape == state.shape
    assert torch.isfinite(restored["key"]).all()
    assert torch.isfinite(restored["value"]).all()


def test_only_low_layers_receive_history_mask():
    base = torch.ones(1, 2, 6, dtype=torch.bool)
    history = torch.tensor([[True, False, True]])
    mask = low_layer_attention_mask(base, history, history_start=1,
                                    low_layers=2, total_layers=4)
    assert mask.shape == (1, 4, 2, 6)
    assert mask[0, :2, :, 1].all() and not mask[0, :2, :, 2].any()
    assert mask[0, 2:, :, 2].all()
