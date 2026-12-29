#!/usr/bin/env python3
"""Benchmark fast Triton NVFP4 E2M1->BF16 unpack + cuBLAS / torch._grouped_mm on RTX 4090."""

from __future__ import annotations

import os
import time

os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".triton"))

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def sync_time(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


@triton.jit
def _unpack_nvfp4_linear_kernel(
    W_q_ptr,    # [num_blocks, 8] uint8  (16 E2M1 values per block)
    W_s_ptr,    # [num_blocks] float8_e4m3fn (1 scale per 16 values)
    Out_ptr,    # [num_blocks, 16] bfloat16
    num_blocks,
    inv_global_gain,
    BLOCK_B: tl.constexpr,  # number of 16-elem blocks per program
):
    pid = tl.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    b_mask = b < num_blocks

    # Load 1 FP8 scale per 16-element block: [BLOCK_B]
    s = tl.load(W_s_ptr + b, mask=b_mask, other=0.0).to(tl.float32) * inv_global_gain

    # Load 8 bytes per block: [BLOCK_B, 8]
    j = tl.arange(0, 8)
    packed = tl.load(W_q_ptr + b[:, None] * 8 + j[None, :], mask=b_mask[:, None], other=0)

    # Decode E2M1 via pure integer bit ops -> FP32 (no exp2! Exact IEEE E2M1 -> FP32):
    # Wait: even simpler, 8 magnitudes [0, 0.5, 1, 1.5, 2, 3, 4, 6]:
    # mag_bits = nibble & 7:
    # e = mag_bits >> 1 (0,1,2,3), m = mag_bits & 1 (0,1)
    # Using exact shift: (1 << e) * (2 + m) * 0.25 for e>=1, and m * 0.5 for e==0!
    lo = packed & 0xF
    hi = (packed >> 4) & 0xF

    lo_e = (lo >> 1) & 3
    lo_m = lo & 1
    lo_mag = tl.where(lo_e == 0, lo_m.to(tl.float32) * 0.5, ((1 << lo_e) * (2 + lo_m)).to(tl.float32) * 0.25)
    lo_val = tl.where((lo & 8) != 0, -lo_mag, lo_mag) * s[:, None]

    hi_e = (hi >> 1) & 3
    hi_m = hi & 1
    hi_mag = tl.where(hi_e == 0, hi_m.to(tl.float32) * 0.5, ((1 << hi_e) * (2 + hi_m)).to(tl.float32) * 0.25)
    hi_val = tl.where((hi & 8) != 0, -hi_mag, hi_mag) * s[:, None]

    # Store coalesced interleaved [BLOCK_B, 16] bf16 via tl.interleave!
    interleaved = tl.interleave(lo_val.to(tl.bfloat16), hi_val.to(tl.bfloat16))  # [BLOCK_B, 16]
    k16 = tl.arange(0, 16)
    tl.store(Out_ptr + b[:, None] * 16 + k16[None, :], interleaved, mask=b_mask[:, None])


def unpack_nvfp4(w_q: torch.Tensor, w_s: torch.Tensor, out: torch.Tensor, inv_global_gain: float = 1.0 / 1024.0):
    num_blocks = w_s.numel()
    BLOCK_B = 128
    grid = (triton.cdiv(num_blocks, BLOCK_B),)
    _unpack_nvfp4_linear_kernel[grid](
        w_q.view(-1),
        w_s.view(-1),
        out.view(-1),
        num_blocks,
        inv_global_gain,
        BLOCK_B=BLOCK_B,
        num_warps=4,
    )
    return out


def main():
    # Simulate 1 full MoE head (256 experts):
    # W_gate_up: [256, 4096, 512] -> packed [256, 4096, 256] uint8 + scales [256, 4096, 32] fp8
    # W_down:    [256, 512, 2048] -> packed [256, 512, 1024] uint8 + scales [256, 512, 128] fp8
    E_batch = 32  # unpack 32 experts at a time into a tiny ~200 MB BF16 scratchpad!
    N_gu, K_gu = 4096, 512
    w_q = torch.randint(0, 256, (E_batch, N_gu, K_gu // 2), dtype=torch.uint8, device="cuda")
    w_s = torch.ones((E_batch, N_gu, K_gu // 16), dtype=torch.float8_e4m3fn, device="cuda")
    out_bf16 = torch.empty((E_batch, N_gu, K_gu), dtype=torch.bfloat16, device="cuda")

    # Verify bit-exactness vs LUT reference
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device="cuda", dtype=torch.float32)
    lo = lut[(w_q[0] & 0xF).to(torch.int64)]
    hi = lut[((w_q[0] >> 4) & 0xF).to(torch.int64)]
    ref0 = (torch.stack([lo, hi], dim=-1).reshape(N_gu, K_gu) * (w_s[0].float().repeat_interleave(16, dim=-1) / 1024.0)).to(torch.bfloat16)
    unpack_nvfp4(w_q, w_s, out_bf16)
    max_diff = (out_bf16[0].float() - ref0.float()).abs().max().item()
    print(f"Unpack bit-exact check (max_diff): {max_diff}")

    dt_unpack = sync_time(lambda: unpack_nvfp4(w_q, w_s, out_bf16))
    bytes_rw = w_q.numel() + w_s.numel() + out_bf16.numel() * 2
    bw_gbs = (bytes_rw / 1e9) / dt_unpack
    print(f"Triton unpack 32 experts W_gate_up ({out_bf16.numel()*2/1e6:.1f} MB BF16): {dt_unpack*1000:.3f} ms -> {bw_gbs:.1f} GB/s HBM BW")
    # Extrapolate to full head (256 experts, W_gate_up + W_down = 1.5x W_gate_up):
    full_head_unpack_ms = dt_unpack * 1000 * (256 / E_batch) * 1.5
    print(f"  -> Full head (256 experts, gate_up+down) unpack: {full_head_unpack_ms:.2f} ms | Full layer (16 heads): {full_head_unpack_ms*16:.1f} ms")

    # Test torch._grouped_mm availability on PyTorch 2.11 + SM89!
    has_gmm = hasattr(torch, "_grouped_mm")
    print(f"\ntorch._grouped_mm available: {has_gmm}")
    if has_gmm:
        for label, M_per_exp in [("540p 5s@12.5 (M=967)", 967), ("540p 10s@12.5 (M=1814)", 1814)]:
            M_tot = E_batch * M_per_exp
            A = torch.randn(M_tot, K_gu, dtype=torch.bfloat16, device="cuda")
            offs = torch.arange(1, E_batch + 1, device="cuda", dtype=torch.int32) * M_per_exp
            # _grouped_mm expects mat_a [M_tot, K], mat_b [G, K, N] (column-major or transposed!)
            B_t = out_bf16.transpose(1, 2)  # [E_batch, K_gu, N_gu] (row-major on N -> col-major on K, ideal for cublas!)
            try:
                y = torch._grouped_mm(A, B_t, offs=offs)
                dt_gmm = sync_time(lambda: torch._grouped_mm(A, B_t, offs=offs))
                dt_both = sync_time(lambda: (unpack_nvfp4(w_q, w_s, out_bf16), torch._grouped_mm(A, B_t, offs=offs)))
                flops = 2 * M_tot * N_gu * K_gu
                print(f"  {label}: _grouped_mm={dt_gmm*1000:.2f}ms ({flops/dt_gmm/1e12:.1f} TF) | unpack+gmm={dt_both*1000:.2f}ms ({flops/dt_both/1e12:.1f} TF)")
                # Extrapolate full MoE layer (gate_up + down = 1.5x flops, 16 heads * 8 batches of 32):
                layer_moe_ms = dt_both * 1000 * 1.5 * (256 / E_batch) * 16
                print(f"    -> Projected full MoE layer (4096 experts, unpack+grouped_mm): {layer_moe_ms:.1f} ms")
            except Exception as e:
                print(f"  _grouped_mm failed: {e}")


if __name__ == "__main__":
    main()
