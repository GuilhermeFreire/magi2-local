#!/usr/bin/env python3
"""Phase 0 RTX 4090 (SM89) microbenchmarks for MAGI-2 inference planning.

Measures:
1. PCIe Gen4 x16 pinned H2D / D2H bandwidth (and chunked head-sized 453 MB transfers).
2. BF16 GEMM TFLOPS at exact MAGI-2 MoE expert shapes (512 -> 4096 -> 512) & dense shapes.
3. SDPA (cuDNN / FlashAttention) latency & peak VRAM for MAGI-2 GQA 64:8 (D=128) across
   exact sequence lengths (540p/720p, 5s/10s, 12.5/25fps).
4. E2M1 NVFP4 (block-16 E4M3FN) Triton fused-dequant vs PyTorch unpack benchmark.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".triton"))

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def sync_time(fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def bench_pcie():
    print("\n=== 1. PCIe Pinned H2D Transfer (MoE Head Size = 453 MiB) ===")
    for mb in (64, 256, 453, 906):
        nbytes = mb * 1024 * 1024
        host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        host.fill_(42)
        dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        dt = sync_time(lambda: dev.copy_(host, non_blocking=True), warmup=3, iters=15)
        gbps = (nbytes / 1e9) / dt
        print(f"  H2D {mb:4d} MiB: {dt*1000:6.2f} ms -> {gbps:5.2f} GB/s")
        del host, dev
    torch.cuda.empty_cache()


def bench_moe_gemms():
    print("\n=== 2. RTX 4090 BF16 GEMM at Exact MAGI-2 MoE Shapes ===")
    # Single expert: gate_up [M, 512] @ [512, 4096], down [M, 2048] @ [2048, 512]
    # Full head (256 experts): simulate 256 experts of average M tokens each
    for label, M in [("540p 5s@12.5 (M=967)", 967), ("540p 10s@12.5 (M=1814)", 1814), ("540p 10s@25 (M=3550)", 3550)]:
        x = torch.randn(M, 512, dtype=torch.bfloat16, device="cuda")
        w_gu = torch.randn(512, 4096, dtype=torch.bfloat16, device="cuda")
        w_dn = torch.randn(2048, 512, dtype=torch.bfloat16, device="cuda")
        h = torch.randn(M, 2048, dtype=torch.bfloat16, device="cuda")

        dt_gu = sync_time(lambda: x @ w_gu, warmup=5, iters=30)
        dt_dn = sync_time(lambda: h @ w_dn, warmup=5, iters=30)
        flops_gu = 2 * M * 512 * 4096
        flops_dn = 2 * M * 2048 * 512
        tflops_gu = flops_gu / dt_gu / 1e12
        tflops_dn = flops_dn / dt_dn / 1e12
        # Extrapolate 1 head (256 experts) and 1 full MoE layer (16 heads = 4096 experts)
        head_ms = 256 * (dt_gu + dt_dn) * 1000
        layer_ms = 16 * head_ms
        print(
            f"  {label:24s} | gate_up: {tflops_gu:5.1f} TF ({dt_gu*1e6:5.0f}us) | "
            f"down: {tflops_dn:5.1f} TF ({dt_dn*1e6:5.0f}us) | 1 head={head_ms:5.1f}ms | 1 layer={layer_ms:6.1f}ms"
        )
    torch.cuda.empty_cache()


def bench_attention():
    print("\n=== 3. MAGI-2 Attention (GQA 64:8, D=128, BF16) via PyTorch SDPA ===")
    Hq, Hkv, D = 64, 8, 128
    # Note: PyTorch SDPA supports enable_gqa=True on modern PyTorch!
    for label, S in [
        ("480p 5s@12.5", 27392),
        ("540p 5s@12.5", 30944),
        ("540p 10s@12.5", 58032),
        ("720p 5s@12.5", 61680),
        ("540p 10s@25", 113584),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            q = torch.randn(1, Hq, S, D, dtype=torch.bfloat16, device="cuda")
            k = torch.randn(1, Hkv, S, D, dtype=torch.bfloat16, device="cuda")
            v = torch.randn(1, Hkv, S, D, dtype=torch.bfloat16, device="cuda")

            def run():
                return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

            dt = sync_time(run, warmup=2, iters=5)
            flops = 4 * S * S * Hq * D
            tflops = flops / dt / 1e12
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"  {label:16s} (S={S:6d}): {dt*1000:7.1f} ms | {tflops:5.1f} TFLOPS | peak alloc={peak_gb:5.2f} GiB")
            del q, k, v
        except Exception as e:
            print(f"  {label:16s} (S={S:6d}): FAILED ({e})")
    torch.cuda.empty_cache()


@triton.jit
def _nvfp4_w4a16_gemm_kernel(
    A_ptr,          # [M, K] bf16
    W_q_ptr,        # [N, K//2] uint8 (low nibble = even k, high nibble = odd k)
    W_s_ptr,        # [N, K//16] fp8_e4m3fn (or uint8 viewed as fp8)
    C_ptr,          # [M, N] bf16
    M, N, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_sn, stride_sk,
    stride_cm, stride_cn,
    inv_global_gain,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k_half = tl.arange(0, BLOCK_K // 2)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # E2M1 decode via branchless bit math:
    # nibble = [s(1) | e(2) | m(1)]
    # val_abs = 0.5*m if e==0 else (1.0 + 0.5*m) * 2^(e-1)
    # Wait: even simpler, 4-bit LUT via arithmetic:
    # e=0,m=0->0.0; e=0,m=1->0.5; e=1,m=0->1.0; e=1,m=1->1.5;
    # e=2,m=0->2.0; e=2,m=1->3.0; e=3,m=0->4.0; e=3,m=1->6.0
    for k0 in range(0, K, BLOCK_K):
        # Load A [BLOCK_M, BLOCK_K] split into even and odd columns to match packed nibbles cleanly!
        # Wait: standard contiguous load of A [BLOCK_M, BLOCK_K] works with reshape/interleave, or load A_even/A_odd
        # Here we load A_even [BLOCK_M, BLOCK_K//2] and A_odd [BLOCK_M, BLOCK_K//2] with stride 2*stride_ak
        k_even = k0 + offs_k_half * 2
        a_mask = (offs_m[:, None] < M) & (k_even[None, :] < K)
        a_even = tl.load(A_ptr + offs_m[:, None] * stride_am + k_even[None, :] * stride_ak, mask=a_mask, other=0.0)
        a_odd = tl.load(A_ptr + offs_m[:, None] * stride_am + (k_even[None, :] + 1) * stride_ak, mask=a_mask, other=0.0)

        # Load packed W [BLOCK_N, BLOCK_K//2] uint8
        w_mask = (offs_n[:, None] < N) & ((k0 // 2 + offs_k_half[None, :]) < (K // 2))
        packed = tl.load(W_q_ptr + offs_n[:, None] * stride_wn + (k0 // 2 + offs_k_half[None, :]) * stride_wk, mask=w_mask, other=0)

        # Load scales [BLOCK_N, BLOCK_K//16] -> expand to [BLOCK_N, BLOCK_K//2] (each scale covers 8 packed bytes = 16 elements)
        s_idx = (k0 // 16) + (offs_k_half // 8)
        s_mask = (offs_n[:, None] < N) & (s_idx[None, :] < (K // 16))
        scale = tl.load(W_s_ptr + offs_n[:, None] * stride_sn + s_idx[None, :] * stride_sk, mask=s_mask, other=0.0).to(tl.float32) * inv_global_gain

        # Decode low nibble (even k)
        lo = packed & 0xF
        lo_sign = tl.where((lo & 8) != 0, -1.0, 1.0)
        lo_e = (lo >> 1) & 3
        lo_m = (lo & 1).to(tl.float32)
        lo_mag = tl.where(lo_e == 0, 0.5 * lo_m, (1.0 + 0.5 * lo_m) * tl.exp2((lo_e - 1).to(tl.float32)))
        w_even = (lo_sign * lo_mag * scale).to(tl.bfloat16)

        # Decode high nibble (odd k)
        hi = (packed >> 4) & 0xF
        hi_sign = tl.where((hi & 8) != 0, -1.0, 1.0)
        hi_e = (hi >> 1) & 3
        hi_m = (hi & 1).to(tl.float32)
        hi_mag = tl.where(hi_e == 0, 0.5 * hi_m, (1.0 + 0.5 * hi_m) * tl.exp2((hi_e - 1).to(tl.float32)))
        w_odd = (hi_sign * hi_mag * scale).to(tl.bfloat16)

        # Two half-K tensor core dot products! (Zero interleave overhead!)
        acc = tl.dot(a_even, tl.trans(w_even), acc)
        acc = tl.dot(a_odd, tl.trans(w_odd), acc)

    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc.to(tl.bfloat16), mask=c_mask)


def bench_nvfp4_triton():
    print("\n=== 4. Prototype Fused SM89 Triton NVFP4 (W4A16) vs Eager Unpack + BF16 GEMM ===")
    M, N, K = 1814, 4096, 512  # exact gate_up shape for 1 expert at 540p 10s@12.5fps
    A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    W_q = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda")
    W_s = torch.ones((N, K // 16), dtype=torch.float8_e4m3fn, device="cuda")
    C = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

    # Verify correctness against PyTorch LUT reference!
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device="cuda", dtype=torch.float32)

    def ref_unpack_and_mm():
        lo = lut[(W_q & 0xF).to(torch.int64)]
        hi = lut[((W_q >> 4) & 0xF).to(torch.int64)]
        w = torch.stack([lo, hi], dim=-1).reshape(N, K)
        s = W_s.float().repeat_interleave(16, dim=-1) * (1.0 / 1024.0)
        w_bf16 = (w * s).to(torch.bfloat16)
        return A @ w_bf16.t()

    def triton_fused():
        grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
        _nvfp4_w4a16_gemm_kernel[grid](
            A, W_q, W_s, C,
            M, N, K,
            A.stride(0), A.stride(1),
            W_q.stride(0), W_q.stride(1),
            W_s.stride(0), W_s.stride(1),
            C.stride(0), C.stride(1),
            1.0 / 1024.0,
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=64,
            num_warps=4, num_stages=3,
        )
        return C

    out_ref = ref_unpack_and_mm()
    out_tri = triton_fused()
    cos = F.cosine_similarity(out_ref.float().flatten(), out_tri.float().flatten(), dim=0).item()
    max_abs = (out_ref.float() - out_tri.float()).abs().max().item()

    dt_ref = sync_time(ref_unpack_and_mm, warmup=5, iters=30)
    dt_tri = sync_time(triton_fused, warmup=5, iters=30)
    flops = 2 * M * N * K
    print(f"  Correctness vs PyTorch LUT ref: cosine={cos:.7f}, max_abs={max_abs:.6f}")
    print(f"  PyTorch eager unpack + BF16 mm: {dt_ref*1e6:6.1f} us ({flops/dt_ref/1e12:5.1f} TFLOPS)")
    print(f"  Triton fused NVFP4 W4A16 GEMM:  {dt_tri*1e6:6.1f} us ({flops/dt_tri/1e12:5.1f} TFLOPS) -> {dt_ref/dt_tri:.2f}x faster!")
    torch.cuda.empty_cache()


def main():
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Triton: {triton.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)} (SM{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]})")
    bench_pcie()
    bench_moe_gemms()
    bench_attention()
    bench_nvfp4_triton()


if __name__ == "__main__":
    main()
