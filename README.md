# MAGI-2 Local RTX 4090 Inference Engine

A custom, high-throughput single-GPU inference engine for **Sand AI's MAGI-2** (482B total / 27B active Multi-Head Latent MoE joint audio-video diffusion transformer) designed to run on a single **NVIDIA RTX 4090 (24 GB VRAM)** with **64 GB system RAM** and **dual PCIe Gen4 NVMe SSDs**.

## Target Machine

| Resource | Spec | Notes |
| --- | --- | --- |
| **GPU** | NVIDIA GeForce RTX 4090 (24 GiB, SM89) | PCIe Gen4 x16 (~24–26 GB/s pinned H2D), ~165 TFLOPS BF16 / 330 TFLOPS FP8 (FP32 accum) |
| **CPU** | AMD Ryzen 9 7900 (12C / 24T, Zen 4) | AVX-512, AVX-512 BF16/VNNI |
| **System RAM** | 61 GiB usable (~64 GB DDR5) | ~48–52 GiB available when dedicated |
| **NVMe #1** | Samsung SSD 990 PRO 4TB (Drive A) | PCIe Gen4 x4 (~7.4 GB/s seq read) |
| **NVMe #2** | SK hynix Platinum P41 2TB (Drive B) | PCIe Gen4 x4 (~7.0 GB/s seq read) |
| **CUDA** | 12.6 / 13.1 installed (`gds` tools present) | Linux kernel `6.8.0-163-generic`, Python 3.12.3, `uv` installed |

## Core Idea

Instead of naive buffered `safetensors` loading (which thrashes the 64 GB Linux page cache and limits single-GPU 4090 streaming to ~2.7–4.2 GB/s, taking 15–21 minutes for a 5s 480p clip), this engine combines:

1. **4-bit Pre-Quantized MoE Weights (~243–278 GiB)** with exact BF16/FP32 non-expert weights (`DAGroup-PKU/MAGI-2-NVFP4` or `RadixArk/MAGI-2-INT4` / `mesmertech/MAGI-2-NVFP4`).
2. **Dual-NVMe Striped `O_DIRECT` + `io_uring` Weight Streamer** (inspired by MiniMax M4's `MFlashKV`): 4 KiB-aligned, head-granular flat shards striped across **both** the Samsung 990 PRO and SK hynix P41 (~12+ GB/s aggregate read), streaming directly into CUDA pinned host ring buffers with zero OS page-cache pollution.
3. **3-Stage Asynchronous Hardware Pipeline**:
   `[Dual NVMe (io_uring O_DIRECT) -> Pinned RAM Ring] || [PCIe DMA (H2D Stream) -> VRAM Ring] || [GPU Compute Stream]`
4. **Fused SM89 W4A16 Grouped MoE GEMM + Clamped SwiGLU**: eliminates both the 4,096-iteration Python expert loop in upstream `magi2.py` and intermediate BF16 dequantization HBM traffic.
5. **SM89 Sol-Attn + TeaCache** (adapted from NVIDIA `NVlabs/Sana` `sol-engine/models/minimax_h3/RTX4090`): cuts quadratic attention cost by 3–4× on 540p/720p workloads while preserving MAGI-2's 64:8 GQA and attention sinks.
6. **Strict Stage-Isolated Component Lifecycle**: Encode (`Qwen3.5-27B` + `Wan2.2_VAE` + `EAR_VAE`) → free all encoders → Denoise (full 24 GB VRAM + 50 GB RAM for DiT) → free DiT → Decode (`MAGI-2-TurboVAED` + `EAR_VAE`).

## Performance Targets (RTX 4090, 16 Steps — Updated with Phase 0 Measurements)

| Workload | Tokens (`S`) | Community Baseline (`ComfyUI-MAGI2Wrapper`) | Target (Exact 16-Step, 2×NVMe) | Target (Exact 16-Step, 1×NVMe) | Target (Sol-Attn + TeaCache, 2×NVMe) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 540p 5s @ 12.5 fps | ~30.9K | ~15–21 min (at 480p) | **~4.8 min** | **~8.8 min** | **~3.0–3.5 min** |
| 540p 10s @ 12.5 fps | ~58.0K | — | **~11.5 min** | **~11.5 min** | **~4.5–6.5 min** |
| 720p 5s @ 12.5 fps | ~61.7K | — | **~12.4 min** | **~12.4 min** | **~5.0–7.1 min** |

## Documentation

- [Research Notes & Roofline Analysis](docs/01_research_notes.md)
- [Engine Architecture & Phased Development Plan](docs/02_architecture_and_plan.md)
- [Phase 0 Hardware Microbenchmarks](docs/03_phase0_benchmarks.md)
- [Phase 1 Engine Implementation, Parity & 40-Layer Benchmarks](docs/04_phase1_results.md)
- [Phase 2 GPU Kernel & Overlap Optimization Results](docs/05_phase2_results.md)

## License Note

MAGI-2 weights and derivatives are subject to Sand AI's **MAGI Model Community License Agreement v1.0** (non-commercial use only without a separate commercial license).
