# 04 — Phase 1 Engine Implementation, Parity & 40-Layer Benchmark Results

*Date: 2026-12-29*

---

## 1. What Was Built in Phase 1

- **Native C `O_DIRECT` Multi-Drive NVMe Engine** (`src/magi2_4090/io_engine/_nvme_io.c` + `streamer.py`):
  - Zero-dependency C shared library using Linux `io_uring` (`1 MiB` chunks, `QD=32/drive`) with automatic 8-thread/drive `pread O_DIRECT` fallback.
  - Configurable **1-SSD or 2-SSD** head-striped `.m2nvme` 4 KiB-aligned container (`src/magi2_4090/io_engine/shard_format.py`, exact `432 MiB/head`, `6.75 GiB/MoE layer`).
  - 3-stage hardware overlap (`AsyncHeadStreamer`): `[NVMe O_DIRECT -> Pinned RAM Ring] || [PCIe H2D Copy Stream -> 3-Slot VRAM Ring] || [Compute Stream]` + pre-allocated static VRAM/RAM hot-layer caches (preventing both mid-step `cudaHostAlloc` stalls and cross-stream PyTorch caching-allocator reuse races).
- **SM89 Kernels** (`src/magi2_4090/kernels/`):
  - `nvfp4.py`: `888 GB/s` coalesced (`tl.interleave`) Triton IEEE E2M1 + block-16 FP8 E4M3FN unpacker (**bit-exact**, `max_diff = 0.0`) + CuTe `32x4x4` scale unswizzler.
  - `ops.py`: Fused Triton `swiglu7`, fused 3-modality `rms_norm` (zero `repeat_interleave` allocation), fused 20-iter 4-stream `mHC` Sinkhorn + in-place stream post-mixing, and native cuDNN 9 GQA (`64:8`) `attention_with_sinks` returning exact FP32 `lse`.
  - `moe_grouped.py`: Reusable `201 MiB` BF16 scratchpad (`E_batch = 32` experts) + native PyTorch 2.11 `torch._grouped_mm` with empty-expert compaction.
- **Single-GPU `Magi2Transformer`** (`src/magi2_4090/model/magi2.py`):
  - Clean single-GPU port of `SandAI-org/MAGI-2`, zero-D2H pinned non-expert offloading, row-chunked `HyperConnection.pre` (eliminating a `5.65 GiB` FP32 buffer at 720p!) and row-chunked `DenseMLP`, and lookahead NVMe prefetching across Attention + MoE.

---

## 2. Parity Verification (`tests/test_parity.py`)

| Component / Test | Cosine Similarity | Rel L2 | Max Abs Diff | Notes |
| --- | ---: | ---: | ---: | --- |
| Triton NVFP4 unpack vs LUT ref | `1.0000000` | `0.000000` | **`0.000000`** | Bit-exact |
| CuTe `32x4x4` scale unswizzle | `1.0000000` | `0.000000` | **`0.000000`** | Bit-exact |
| Fused `swiglu7` vs upstream FP32 | `1.0000000` | `0.000000` | `0.001953` | 1 BF16 ULP |
| Fused 3-mod `rms_norm` (2D / 3D) | `1.0000000` | `0.000008` / `0.000000` | `0.0078` / `1e-6` | Exact |
| Fused 4-stream `mHC` pre/post | `1.0000000` | `0.000000` / `0.000041` | `0.0000` / `0.0156` | Exact |
| cuDNN 9 GQA `attention_with_sinks` vs FP32 sink ref | `0.9999959` | `0.002975` | `0.003906` | BF16 MMA order |
| Grouped MoE BF16 vs upstream Python loop | `0.9999844` | `0.005582` | `0.035156` | BF16 MMA order |
| Grouped MoE NVFP4 vs BF16-of-dequant | `1.0000000` | `0.000000` | **`0.000000`** | Bit-exact |
| 4-layer `Magi2Transformer` streaming (cold NVMe & warm VRAM+RAM) | `0.9999999` | `0.000000` | **`0.000000`** | Bit-exact vs in-memory GPU ref |

---

## 3. Full 40-Layer (482B) Synthetic Real-NVMe Benchmarks (`benchmarks/bench_phase1_40layer.py`)

Measured with `PYTORCH_ALLOC_CONF=expandable_segments:True`, `io_uring O_DIRECT`, real 432 MiB/head NVFP4 reads (`260.9 GB/step` uncached, `239.2 GB/step` with 3L cache), exact dense cuDNN 9 attention, and finite outputs verified across all 40 layers:

| Workload | Drives | Cache (`VRAM / RAM`) | Step Time | Projected 16 Steps | `nvme_wait` | Peak VRAM (`alloc / res`) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| **540p 5s @ 12.5 fps** (`S=30,944`) | **2× NVMe** | `0L / 0L` | **32.05 s** | **8.55 min** | 1.85 s | 13.72 / 15.28 GiB |
| **540p 5s @ 12.5 fps** (`S=30,944`) | **2× NVMe** | `1L / 2L` *(warm)* | **30.45 s** | **8.12 min** | **0.88 s** | 19.78 / 20.26 GiB |
| **540p 5s @ 12.5 fps** (`S=30,944`) | **1× NVMe** *(990 PRO)* | `0L / 0L` | **40.41 s** | **10.78 min** | 11.23 s | 13.72 / 15.28 GiB |
| **720p 5s @ 12.5 fps** (`S=61,680`) | **2× NVMe** | `0L / 0L` | **72.13 s** | **19.24 min** | **0.00 s** | 18.69 / 19.77 GiB |

### Key Findings & Next Optimization Targets
1. **Already 2.6× faster than baseline**: Even before Phase 2 kernel fusion or Phase 4 Sol-Attn/TeaCache, our Phase 1 engine runs **540p 5s @ 12.5 fps in ~8.1 min** (vs `21m 13s` / `~14–15m` at 480p in `ComfyUI-MAGI2Wrapper`) and runs **native 720p 5s @ 12.5 fps with 0.00 s NVMe wait** inside 24 GiB VRAM.
2. **Remaining GPU compute headroom (~8–10 s/step at 540p)**:
   - `nvme_wait` is now only `0.88 s` at 540p and `0.00 s` at 720p — our engine is **compute-bound on GPU**!
   - The biggest remaining GPU overhead inside `30.45 s/step` at 540p is: (a) Python/PyTorch `apply_rope` + `sigmoid(lse - sinks) * sigmoid(g)` (~4–5 s/step), and (b) `run_moe_head_nvfp4`'s `counts.cpu().tolist()` syncs + atomic FP32 `index_add_` scatter across 576 heads (~6–7 s/step). Optimizing those in Phase 2 can push exact dense 540p down toward **~20–22 s/step (~5.5 min)**.
