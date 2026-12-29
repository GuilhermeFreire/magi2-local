#!/usr/bin/env python3
"""Measure simultaneous Dual-NVMe O_DIRECT + PCIe H2D + RTX 4090 Compute contention."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import torch


def main():
    path_a = sys.argv[1] if len(sys.argv) > 1 else "./tmp_magi2_ov_a.bin"
    path_b = sys.argv[2] if len(sys.argv) > 2 else "./tmp_magi2_ov_b.bin"

    # Pre-allocate pinned host buffer (453 MiB = 1 MoE head in NVFP4) and GPU buffers
    nbytes = 453 * 1024 * 1024
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    host.fill_(7)
    dev_ring = [torch.empty(nbytes, dtype=torch.uint8, device="cuda") for _ in range(2)]

    # Compute tensors (simulate MoE head GEMM)
    A = torch.randn(4096, 512, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(512, 4096, dtype=torch.bfloat16, device="cuda")

    copy_stream = torch.cuda.Stream()
    comp_stream = torch.cuda.Stream()

    # Warmup
    for _ in range(3):
        with torch.cuda.stream(copy_stream):
            dev_ring[0].copy_(host, non_blocking=True)
        with torch.cuda.stream(comp_stream):
            _ = A @ B
    torch.cuda.synchronize()

    # 1. Baseline: H2D + Compute (no NVMe)
    t0 = time.perf_counter()
    iters = 40
    for i in range(iters):
        with torch.cuda.stream(copy_stream):
            dev_ring[i & 1].copy_(host, non_blocking=True)
        with torch.cuda.stream(comp_stream):
            for _ in range(6):
                _ = A @ B
    torch.cuda.synchronize()
    dt_base = time.perf_counter() - t0
    h2d_base_gbs = (iters * nbytes / 1e9) / dt_base
    print(f"[Baseline H2D + Compute, no NVMe] {iters} heads in {dt_base:.3f}s -> eff H2D={h2d_base_gbs:.2f} GB/s")

    # 2. Simultaneous: Dual-NVMe io_uring O_DIRECT + H2D + Compute!
    stop = threading.Event()
    gpu_stats = {"iters": 0, "dt": 0.0}

    def gpu_loop():
        t_start = time.perf_counter()
        n = 0
        while not stop.is_set():
            with torch.cuda.stream(copy_stream):
                dev_ring[n & 1].copy_(host, non_blocking=True)
            with torch.cuda.stream(comp_stream):
                for _ in range(6):
                    _ = A @ B
            n += 1
            if n % 8 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        gpu_stats["iters"] = n
        gpu_stats["dt"] = time.perf_counter() - t_start

    # Run bench_io (just 4 GiB x 3 repeats = 24 GiB total dual read) while GPU hammers H2D + GEMMs
    t_gpu = threading.Thread(target=gpu_loop)
    t_gpu.start()
    proc = subprocess.run(
        ["./benchmarks/bench_io", path_a, path_b, "4", "2"],
        capture_output=True,
        text=True,
        check=True,
    )
    stop.set()
    t_gpu.join()

    print("\n--- Dual-NVMe output UNDER simultaneous GPU H2D + Compute ---")
    for line in proc.stdout.splitlines():
        if "DUAL" in line or "Page Cache" in line:
            print(" ", line)
    eff_h2d = (gpu_stats["iters"] * nbytes / 1e9) / gpu_stats["dt"]
    print(f"\n[GPU H2D + Compute UNDER Dual-NVMe] {gpu_stats['iters']} heads in {gpu_stats['dt']:.3f}s -> eff H2D={eff_h2d:.2f} GB/s (vs {h2d_base_gbs:.2f} GB/s baseline)")


if __name__ == "__main__":
    main()
