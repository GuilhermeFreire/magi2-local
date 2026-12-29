"""Coalesced Triton NVFP4 (IEEE E2M1 + block-16 FP8 E4M3FN) unpack & quantization utilities."""

from __future__ import annotations

import os

os.environ.setdefault(
    "TRITON_CACHE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".triton"),
)

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack_nvfp4_linear_kernel(
    W_q_ptr,  # [num_blocks, 8] uint8 (low nibble = even k, high nibble = odd k)
    W_s_ptr,  # [num_blocks] float8_e4m3fn
    Out_ptr,  # [num_blocks, 16] bfloat16
    num_blocks,
    inv_global_gain,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    b_mask = b < num_blocks

    s = tl.load(W_s_ptr + b, mask=b_mask, other=0.0).to(tl.float32) * inv_global_gain

    j = tl.arange(0, 8)
    packed = tl.load(W_q_ptr + b[:, None] * 8 + j[None, :], mask=b_mask[:, None], other=0)

    lo = packed & 0xF
    hi = (packed >> 4) & 0xF

    # Exact IEEE E2M1 magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    lo_e = (lo >> 1) & 3
    lo_m = lo & 1
    lo_mag = tl.where(
        lo_e == 0,
        lo_m.to(tl.float32) * 0.5,
        ((1 << lo_e) * (2 + lo_m)).to(tl.float32) * 0.25,
    )
    lo_val = tl.where((lo & 8) != 0, -lo_mag, lo_mag) * s[:, None]

    hi_e = (hi >> 1) & 3
    hi_m = hi & 1
    hi_mag = tl.where(
        hi_e == 0,
        hi_m.to(tl.float32) * 0.5,
        ((1 << hi_e) * (2 + hi_m)).to(tl.float32) * 0.25,
    )
    hi_val = tl.where((hi & 8) != 0, -hi_mag, hi_mag) * s[:, None]

    interleaved = tl.interleave(lo_val.to(tl.bfloat16), hi_val.to(tl.bfloat16))
    k16 = tl.arange(0, 16)
    tl.store(Out_ptr + b[:, None] * 16 + k16[None, :], interleaved, mask=b_mask[:, None])


def unpack_nvfp4_linear(
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    out: torch.Tensor | None = None,
    inv_global_gain: float = 1.0 / 1024.0,
) -> torch.Tensor:
    """Unpack NVFP4 weight tensor [..., N, K//2] + linear block-16 scales [..., N, K//16] into BF16 [..., N, K]."""
    assert w_q.is_contiguous() and w_s.is_contiguous()
    out_shape = (*w_q.shape[:-1], w_q.shape[-1] * 2)
    if out is None:
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=w_q.device)
    else:
        assert out.shape == out_shape and out.dtype == torch.bfloat16 and out.is_contiguous()

    num_blocks = w_s.numel()
    BLOCK_B = 128
    grid = (triton.cdiv(num_blocks, BLOCK_B),)
    _unpack_nvfp4_linear_kernel[grid](
        w_q.view(-1),
        w_s.view(torch.float8_e4m3fn).view(-1),
        out.view(-1),
        num_blocks,
        inv_global_gain,
        BLOCK_B=BLOCK_B,
        num_warps=4,
    )
    return out


def unswizzle_cute_scales(scales_swizzled: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """Unswizzle DAGroup-PKU/RBA-MAGI-2-NVFP4 32x4x4 CuTe scales [E, N*K//16] uint8 -> [E, N, K//16] fp8."""
    E = scales_swizzled.shape[0]
    return (
        scales_swizzled.view(torch.float8_e4m3fn)
        .reshape(E, N // 128, (K // 16) // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(E, N, K // 16)
        .contiguous()
    )


@torch.no_grad()
def quantize_bf16_to_nvfp4(
    w_bf16: torch.Tensor, global_gain: float = 1024.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference block-16 IEEE E2M1 + FP8 E4M3FN quantizer matching DAGroup-PKU/RBA-MAGI-2-NVFP4."""
    orig_shape = w_bf16.shape
    K = orig_shape[-1]
    assert K % 16 == 0
    wf = w_bf16.float().reshape(-1, K // 16, 16)
    amax = wf.abs().amax(dim=-1)  # [..., K//16]
    # Max E2M1 magnitude is 6.0; scale_fp8 = clamp(amax / 6.0 * global_gain, max=448.0)
    s_fp8 = (amax * (global_gain / 6.0)).clamp(max=448.0).to(torch.float8_e4m3fn)
    s_eff = (s_fp8.float() / global_gain).clamp_min(1e-12)
    q_norm = wf / s_eff.unsqueeze(-1)

    # Nearest IEEE E2M1 code (positive levels: 0, 0.5, 1, 1.5, 2, 3, 4, 6)
    sign = (q_norm < 0).to(torch.uint8)
    mag = q_norm.abs()
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w_bf16.device)
    code = (mag.unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8)
    nibble = (sign << 3) | code  # [..., K//16, 16]
    nibble = nibble.reshape(*orig_shape[:-1], K // 2, 2)
    packed = (nibble[..., 0] | (nibble[..., 1] << 4)).contiguous()
    scales = s_fp8.reshape(*orig_shape[:-1], K // 16).contiguous()
    return packed, scales
