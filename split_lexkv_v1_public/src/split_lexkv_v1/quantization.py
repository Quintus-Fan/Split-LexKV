"""Small tensor quantizers used by the public cache format."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class QuantizedTensor:
    codes: torch.Tensor
    minimum: torch.Tensor
    scale: torch.Tensor
    bits: int

    def dequantize(self) -> torch.Tensor:
        return self.minimum + self.codes.to(torch.float32) * self.scale


def quantize_affine(x: torch.Tensor, bits: int = 4, dim: int = -1) -> QuantizedTensor:
    """Per-slice unsigned affine quantization.

    The reference format keeps the minimum and scale in BF16-compatible tensor
    form. A production codec may bit-pack ``codes`` after this step.
    """

    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    levels = float((1 << bits) - 1)
    lo = x.float().amin(dim=dim, keepdim=True)
    hi = x.float().amax(dim=dim, keepdim=True)
    scale = (hi - lo) / levels
    safe = scale.masked_fill(scale == 0, 1.0)
    codes = ((x.float() - lo) / safe).round().clamp_(0, levels).to(torch.uint8)
    return QuantizedTensor(codes=codes, minimum=lo, scale=safe, bits=bits)
