"""The comparators and roundings the tests share: relative errors (each tolerance is calibrated against one of
them, so each is a separate function), KL divergences of logits, bf16 rounding and bf16 bits, llama.cpp's CPU
roundings of a matmul's activations (``ggml_act``), bfp16 activation panels (``to_panels``), the GELUs of the CPU
references, and the elementwise tolerance check of the stream operators.

Arguments are numpy arrays (``ml_dtypes.bfloat16`` too) or torch tensors, in any mix."""

import math
from collections.abc import Callable

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

from artlite.operators.bfp16 import block_bytes, values

from .common import as_torch, to_torch


def _tensor(x: object) -> torch.Tensor:
    """``x`` as a CPU tensor (numpy arrays as ``to_torch``: read-only ones copied, bf16 kept)."""
    if isinstance(x, torch.Tensor):
        return x
    a = np.asarray(x)
    return to_torch(a if a.flags.writeable else a.copy())


def rel(a: object, b: object) -> float:
    """``|a - b| / |b|`` (Frobenius norms) in float64."""
    a, b = _tensor(a).double(), _tensor(b).double()
    return float((a - b).norm() / b.norm())


def row_errors(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """``rel`` per position (axis -2), over the other axes."""
    g, w = np.moveaxis(got, -2, 0), np.moveaxis(want, -2, 0)
    return np.array([rel(a, b) for a, b in zip(g, w, strict=True)])


def rel_native(a: object, b: object) -> float:
    """``|a - b| / |b|`` in the tensors' own dtype (float32: the torch norm's rounding is part of the value the
    tolerances were calibrated on)."""
    a, b = as_torch(a), as_torch(b)
    return float((a - b).norm() / b.norm())


def rel_finite(a: object, b: object) -> float:
    """``|a - b| / |b|`` in float32 (the rms ratio), inf when ``a`` is not finite (a NaN would compare as no error)."""
    a, b = _tensor(a).float(), _tensor(b).float()
    if not torch.isfinite(a).all():
        return float("inf")
    return float((a - b).pow(2).sum().sqrt() / b.pow(2).sum().sqrt())


def rel_rows(got: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per row of two matrices: ``|got - ref| / |ref|`` (float64 norms of the rows)."""
    return np.linalg.norm(got - ref, axis=1) / np.linalg.norm(ref, axis=1)


def rel_max(a: object, b: object) -> float:
    """``max |a - b| / max |b|`` in float64."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def kl_rows(want: object, got: object) -> torch.Tensor | np.ndarray:
    """``KL(softmax(want) || softmax(got))`` per row (float64); a numpy array for two numpy arrays, else a tensor."""
    arrays = isinstance(want, np.ndarray) and isinstance(got, np.ndarray)
    lw = torch.log_softmax(_tensor(np.array(want, np.float64) if arrays else want).double(), -1)
    lg = torch.log_softmax(_tensor(np.array(got, np.float64) if arrays else got).double(), -1)
    out = (lw.exp() * (lw - lg)).sum(-1)
    return out.numpy() if arrays else out


def kl_agree(want: object, got: object) -> tuple[float, float]:
    """The mean KL of the rows and the fraction whose argmax agrees."""
    want, got = _tensor(want), _tensor(got)
    return float(kl_rows(want, got).mean()), float((want.argmax(-1) == got.argmax(-1)).float().mean())


def kl_report(name: str, want: object, got: object, *, where: str = "") -> tuple[float, float]:
    """``kl_agree`` printed as llama.cpp's comparison (``where``: which rows); returns (mean KL, agreement)."""
    want, got = _tensor(want), _tensor(got)
    k = kl_rows(want, got)
    agree = float((want.argmax(-1) == got.argmax(-1)).float().mean())
    print(f"{name}: KL vs llama.cpp{where} {float(k.mean()):.4f} (max {float(k.max()):.4f}), argmax agreement {agree:.3f} "
          f"over {len(k)} tokens")
    return float(k.mean()), agree


def bf16_round(x: object) -> np.ndarray | torch.Tensor:
    """The values of ``x`` rounded to bf16, as float32: a tensor for a tensor, else a numpy array."""
    if isinstance(x, torch.Tensor):
        return x.bfloat16().float()
    return torch.from_numpy(np.ascontiguousarray(x, np.float32)).bfloat16().float().numpy()


def bf16_like(x: torch.Tensor) -> torch.Tensor:
    """The values of a tensor rounded to bf16, in the tensor's dtype."""
    return x.to(torch.bfloat16).to(x.dtype)


def from_bf16_bits(u: np.ndarray) -> np.ndarray:
    """Raw bf16 bits (uint16) -> float32 values."""
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32)



def to_panels(x: np.ndarray) -> np.ndarray:
    """(rows, cols) -> bfp16 activation panels [rows / 8][cols / 8][8 x 9 B] (round to nearest even) as a bf16-typed
    byte buffer: the numpy mirror of ``bfp16.pack_panels``."""
    r, c = x.shape
    b = block_bytes(np.asarray(x, np.float32).reshape(r // 8, 8, c // 8, 8).transpose(0, 2, 1, 3))
    return np.ascontiguousarray(b).reshape(-1).view(bfloat16)


def bfp16_round(x: torch.Tensor) -> torch.Tensor:
    """x rounded to bfp16ebs8 blocks of 8 along the last axis (RNE), in x's dtype."""
    n = x.shape[-1]
    xp = torch.nn.functional.pad(x, (0, -n % 8)) if n % 8 else x
    return torch.from_numpy(values(xp.to(torch.float32).numpy())).to(x.dtype)[..., :n]


def _as_input(x: object, f: Callable[[torch.Tensor], torch.Tensor]) -> np.ndarray | torch.Tensor:
    """f of x's values as fp32: a tensor for a tensor, else a numpy array."""
    if isinstance(x, torch.Tensor):
        return f(x.float())
    return f(torch.from_numpy(np.ascontiguousarray(x, np.float32))).numpy()


def _div(a: float, x: torch.Tensor) -> torch.Tensor:
    """a / x rounded once, 0 where x is 0 (torch's ``a / x`` multiplies by x's reciprocal: an ulp off now and then)."""
    return torch.where(x != 0, torch.full_like(x, a) / x, torch.zeros_like(x))


def _q8_0(x: torch.Tensor) -> torch.Tensor:
    xb = x.reshape(*x.shape[:-1], -1, 32)
    amax = xb.abs().amax(-1, keepdim=True)
    q = torch.round(xb * _div(127.0, amax))
    return (q * (amax / 127.0).half().float()).reshape(x.shape)


def q8_0(x: object) -> np.ndarray | torch.Tensor:
    """llama.cpp's Q8_0 rounding of x (..., K) on the CPU (quantize_row_q8_0): per block of 32 d = max|x| / 127 (fp16),
    codes rint(x 127 / max|x|); returns d q (a tensor for a tensor, else a numpy array)."""
    return _as_input(x, _q8_0)


def _q8_k(x: torch.Tensor) -> torch.Tensor:
    xb = x.reshape(*x.shape[:-1], -1, 256)
    m = torch.gather(xb, -1, xb.abs().argmax(-1, keepdim=True))
    iscale = _div(-127.0, m)
    q = torch.round(xb * iscale).clamp(max=127)
    return (q * _div(1.0, iscale)).reshape(x.shape)


def q8_k(x: object) -> np.ndarray | torch.Tensor:
    """llama.cpp's Q8_K rounding of x (..., K) on the CPU (quantize_row_q8_K, the activations of K-quant weights): per
    block of 256 m = the value of the largest |x|, codes min(127, rint(-127 x / m)), d = -m / 127 (fp32); returns d q
    (a tensor for a tensor, else a numpy array)."""
    return _as_input(x, _q8_k)


def ggml_act(x: object, qtype: str) -> np.ndarray | torch.Tensor:
    """x as llama.cpp's CPU matmul of a ``qtype`` weight reads it (the weight type's ``vec_dot_type``): Q8_0 blocks for
    Q8_0, Q4_0, Q5_0, Q4_1, Q5_1 (Q8_1: their values with sums), IQ4_NL, Q2_0, MXFP4 and NVFP4, Q8_K for the K-quants and IQ4_XS, bf16 for BF16, fp16 for F16, x
    for F32."""
    if qtype == "F32":
        return x
    if qtype in ("Q8_0", "NVFP4", "MXFP4", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "IQ4_NL", "Q2_0"):
        return q8_0(x)
    if qtype in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS"):
        return q8_k(x)
    if qtype == "BF16":
        return bf16_round(x)
    if qtype == "F16":
        return _as_input(x, lambda t: t.half().float())
    raise NotImplementedError(f"llama.cpp's activations of a {qtype} weight")


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def verify_close(output, reference, *, rel_tol, abs_tol, label="output"):
    """Assert elements are within tolerance.

    Uses IRON's verify_buffer formula:
      pass if abs_err < max(abs_tol, rel_tol * (|out| + |ref|))

    Handles reference in float64 (high-precision) by converting to float32.
    """
    output, reference = (to_torch(x) if isinstance(x, np.ndarray) else x for x in (output, reference))
    assert output.shape == reference.shape, f"{label}: shape mismatch {output.shape} vs {reference.shape}"
    out_f = output.float().reshape(-1)
    ref_f = reference.float().reshape(-1)  # Converts float64 -> float32 if needed
    abs_err = (out_f - ref_f).abs()
    norm = (out_f.abs() + ref_f.abs()).clamp(max=3.4e38)
    threshold = torch.maximum(
        torch.tensor(abs_tol),
        torch.tensor(rel_tol) * norm,
    )
    ok = abs_err < threshold
    n_bad = (~ok).sum().item()
    total = output.numel()
    error_rate = n_bad / total if total > 0 else 0.0

    if n_bad == 0:
        return

    bad_idx = (~ok).nonzero(as_tuple=True)[0]
    worst_abs = abs_err[bad_idx].max().item()
    rel_err = abs_err / ref_f.abs().clamp(min=1e-30)
    worst_rel = rel_err[bad_idx].max().item()
    samples = bad_idx[:5]
    details = [
        f"  [{i.item()}] out={out_f[i].item():.6f} ref={ref_f[i].item():.6f} "
        f"abs={abs_err[i].item():.6f} rel={rel_err[i].item():.6f}"
        for i in samples
    ]
    pytest.fail(
        f"{label}: {n_bad}/{total} ({error_rate:.2%}) elements exceed tolerance "
        f"(rel_tol={rel_tol}, abs_tol={abs_tol})\n"
        f"  worst abs_err={worst_abs:.6f}, worst rel_err={worst_rel:.6f}\n" + "\n".join(details)
    )

