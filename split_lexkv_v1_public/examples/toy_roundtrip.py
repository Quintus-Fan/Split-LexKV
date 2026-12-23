"""Run a format-only Split-LexKV v1 round trip with random tensors."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from split_lexkv_v1 import (SplitLexKVConfig, low_layer_attention_mask,
                            pack_block, split_history, unpack_block)


def main() -> None:
    cfg = SplitLexKVConfig()
    recent, blocks = split_history(
        list(range(1, 31)), [3 + (i % 4) for i in range(30)], config=cfg,
    )
    block = blocks[-1]
    key = torch.randn(cfg.low_layers, block.token_count, 2, 128)
    value = torch.randn_like(key)
    record = pack_block(key, value, positions=np.arange(
        block.position_anchor, block.position_anchor + block.token_count,
    ), raw_token_count=block.position_anchor + block.token_count)
    payload = record.to_bytes()
    restored = unpack_block(payload)
    print({"recent_items": len(recent), "blocks": len(blocks),
           "packed_bytes": len(payload), "record_bytes": record.nbytes,
           "key_max_abs_error": float((restored["key"] - key).abs().max())})

    base = torch.ones(2, 4, 20, dtype=torch.bool)
    allowed = torch.tensor([[1] * 5 + [0] * 5, [1] * 10], dtype=torch.bool)
    layer_mask = low_layer_attention_mask(
        base, allowed, history_start=5, low_layers=cfg.low_layers,
        total_layers=cfg.hidden_layers,
    )
    assert layer_mask.shape == (2, cfg.hidden_layers, 4, 20)
    assert not layer_mask[0, 0, :, 10:15].any()
    assert layer_mask[0, cfg.low_layers, :, 10:15].all()


if __name__ == "__main__":
    main()
