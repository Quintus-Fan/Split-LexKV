"""Inspectable packed block records for Split-LexKV v1."""
from __future__ import annotations
from dataclasses import dataclass
import io
import json
import numpy as np
import torch

from .quantization import QuantizedTensor, quantize_affine


@dataclass
class PackedBlock:
    """A serialized older-history block.

    Tensor layout is ``[layer, token, kv_head, head_dim]`` for both K and V.
    ``positions`` are the original logical token positions. ``state`` is the
    compact upper-layer representation, if the backbone exposes one.
    """

    raw_token_count: int
    positions: np.ndarray
    key: QuantizedTensor
    value: QuantizedTensor
    state: torch.Tensor | None

    @property
    def token_count(self) -> int:
        return int(len(self.positions))

    @property
    def nbytes(self) -> int:
        total = self.positions.nbytes
        for q in (self.key, self.value):
            total += q.codes.numel() * q.codes.element_size()
            total += q.minimum.numel() * q.minimum.element_size()
            total += q.scale.numel() * q.scale.element_size()
        if self.state is not None:
            total += self.state.numel() * self.state.element_size()
        return int(total)

    def to_bytes(self) -> bytes:
        """Write a portable NumPy container with explicit metadata."""

        meta = dict(version=1, raw_token_count=int(self.raw_token_count),
                    positions_dtype=str(self.positions.dtype),
                    key_bits=int(self.key.bits), value_bits=int(self.value.bits),
                    has_state=self.state is not None)
        arrays = {
            "metadata": np.asarray(json.dumps(meta, sort_keys=True)),
            "positions": self.positions.astype(np.int64, copy=False),
            "key_codes": self.key.codes.detach().cpu().numpy(),
            "key_min": self.key.minimum.detach().cpu().numpy(),
            "key_scale": self.key.scale.detach().cpu().numpy(),
            "value_codes": self.value.codes.detach().cpu().numpy(),
            "value_min": self.value.minimum.detach().cpu().numpy(),
            "value_scale": self.value.scale.detach().cpu().numpy(),
        }
        if self.state is not None:
            arrays["state"] = self.state.detach().cpu().numpy()
        output = io.BytesIO()
        np.savez(output, **arrays)
        return output.getvalue()


def pack_block(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    positions: np.ndarray | list[int],
    raw_token_count: int | None = None,
    state: torch.Tensor | None = None,
    key_bits: int = 4,
    value_bits: int = 4,
) -> PackedBlock:
    """Quantize and package one lexical block.

    K and V must have shape ``[layers, tokens, kv_heads, head_dim]``. K is
    retained before RoPE so serving can apply the original position anchors.
    """

    if key.ndim != 4 or value.shape != key.shape:
        raise ValueError("key and value must share [layer, token, head, dim] shape")
    pos = np.asarray(positions, dtype=np.int64)
    if len(pos) != key.shape[1] or len(np.unique(pos)) != len(pos):
        raise ValueError("positions must contain one unique anchor per token")
    if len(pos) and np.any(np.diff(pos) < 0):
        raise ValueError("positions must be monotone")
    if raw_token_count is None:
        raw_token_count = int(pos[-1] + 1) if len(pos) else 0
    if raw_token_count < (int(pos[-1]) + 1 if len(pos) else 0):
        raise ValueError("raw_token_count cannot be below the last position")
    if state is not None and (state.ndim != 2 or state.shape[0] != key.shape[1]):
        raise ValueError("state must have shape [token, hidden]")
    return PackedBlock(
        raw_token_count=int(raw_token_count), positions=pos,
        key=quantize_affine(key, key_bits, dim=-1),
        value=quantize_affine(value, value_bits, dim=-1),
        state=state.detach().cpu() if state is not None else None,
    )


def unpack_block(record: PackedBlock | bytes) -> dict[str, torch.Tensor | np.ndarray | int | None]:
    """Dequantize a record and return tensors suitable for the host decoder."""

    if isinstance(record, bytes):
        with np.load(io.BytesIO(record), allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            state = torch.from_numpy(z["state"].copy()) if meta["has_state"] else None
            key = QuantizedTensor(torch.from_numpy(z["key_codes"].copy()),
                                  torch.from_numpy(z["key_min"].copy()),
                                  torch.from_numpy(z["key_scale"].copy()), meta["key_bits"])
            value = QuantizedTensor(torch.from_numpy(z["value_codes"].copy()),
                                    torch.from_numpy(z["value_min"].copy()),
                                    torch.from_numpy(z["value_scale"].copy()), meta["value_bits"])
            return {"raw_token_count": int(meta["raw_token_count"]),
                    "positions": z["positions"].copy(), "key": key.dequantize(),
                    "value": value.dequantize(), "state": state}
    return {"raw_token_count": record.raw_token_count, "positions": record.positions.copy(),
            "key": record.key.dequantize(), "value": record.value.dequantize(),
            "state": record.state.clone() if record.state is not None else None}
