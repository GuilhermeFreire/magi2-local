# 02 — Custom MAGI-2 RTX 4090 Engine: Architecture & Phased Plan

---

## 1. System Architecture

### 1.1 Stage-Isolated Pipeline Lifecycle
Every generation runs in three strictly separated memory phases so the RTX 4090's 24 GiB VRAM and 61 GiB system RAM are never split between idle components:

```
┌────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: CONDITION ENCODING (runs once per request)                        │
│  - Qwen3.5-27B (Q4_K_M ~16.7 GB on GPU, OR BF16 layerwise from SSD/RAM)   │
│  - Wan2.2 VAE (2.8 GB, I2V/R2V only) + EAR-VAE (0.6 GB, R2V audio only)   │
│  -> Save prompt embeddings [L, 5120] + ref latents to RAM/tmp -> FREE ALL  │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: 16-STEP DiT DENOISING (100% of 24 GB VRAM + ~50 GB RAM)           │
│                                                                            │
│  ┌──────────────────────┐   ┌───────────────────────┐   ┌───────────────┐  │
│  │ DUAL NVMe STORAGE    │   │ SYSTEM RAM (~50 GB)   │   │ RTX 4090 24GB │  │
│  │ (O_DIRECT + io_uring)│   │                       │   │               │  │
│  │                      │   │ • Non-expert weights  │   │ • Activations │  │
│  │ Drive A (990 PRO)    │──▶│   (all 40 layers)     │──▶│   (1.5–6 GB)  │  │
│  │   even heads / odd L │   │ • Pinned Hot Cache    │   │ • VRAM Cache  │  │
│  │ Drive B (P41 2TB)    │──▶│   (Layers 2..5 = ~28G)│   │   (dense L0,1,│  │
│  │   odd heads / even L │   │ • Pinned I/O Ring     │──▶│   38,39 + hot)│  │
│  │                      │   │   (4–6 GB cudaHost)   │   │ • 2-Head Ring │  │
│  │ Aggregate: ~12+ GB/s │   │                       │   │   (0.9–1.8 GB)│  │
│  └──────────────────────┘   └───────────────────────┘   └───────────────┘  │
│                                                                            │
│  3-Stage Hardware Overlap per MoE Layer L, Head h = 0..15:                 │
│    NVMe Thread (io_uring):  Read Head h+2 -> Pinned RAM Ring Slot          │
│    CUDA Copy Stream (H2D):  DMA  Head h+1 -> VRAM Ring Slot                │
│    CUDA Compute Stream:     Fused W4A16 Grouped GEMM + SwiGLU on Head h    │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: AUDIO-VIDEO DECODING & MUXING (runs once after step 16)           │
│  - Free DiT caches & rings                                                 │
│  - Load MAGI-2-TurboVAED (0.4 GB) + EAR-VAE (0.6 GB) -> Decode -> ffmpeg   │
└────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Custom 4 KiB-Aligned Dual-NVMe Shard Format (`.m2nvme`)
Instead of reading 41 giant `.safetensors` files through Linux buffered I/O:
- **One-time repacker** (`tools/repack_nvme.py`) converts the downloaded 4-bit checkpoint (`DAGroup-PKU/MAGI-2-NVFP4` or `RadixArk/MAGI-2-INT4`) into:
  1. `non_experts/` (~10–35 GB, kept on Drive A, loaded once into RAM/VRAM).
  2. **Per-layer, head-ordered, 4 KiB-aligned flat files** striped across BOTH drives:
     - Drive A (`/mnt/ssd0/magi2_nvme/` on Samsung 990 PRO): MoE heads `0, 2, 4, 6, 8, 10, 12, 14` (or even layers)
     - Drive B (`/mnt/ssd1/magi2_nvme/` on SK hynix P41): MoE heads `1, 3, 5, 7, 9, 11, 13, 15` (or odd layers)
     - *Stripe-by-head within every layer* means **every single layer** pulls concurrently from BOTH NVMe drives at `~12–13 GB/s`, splitting storage ~50/50 (~125 GB per drive)!
  3. **Unswizzled, kernel-ready tensor layout**: Any scale unswizzling or Marlin/Triton weight repacking happens **once offline** during repacking — zero runtime layout reshuffling!

### 1.3 Memory Budget Plan (61 GiB RAM + 24 GiB VRAM)

Two supported RAM profiles depending on non-expert precision:

| Tier | Profile A: Exact BF16 Non-Experts (`DAGroup-PKU` / `RadixArk`) | Profile B: Quantized Non-Experts (`mesmertech`) |
| --- | --- | --- |
| **VRAM (24 GiB)** | Activations (`1.5–4.5 GiB`) + Dense/Active Attn (`1.5 GiB`) + 2-Head Ring (`1.0 GiB`) + **1–2 Pinned MoE Layers (`7–14 GiB`)** | Activations (`1.5–4.5 GiB`) + **All 40-layer Non-Experts (`10.8 GiB`)** + 2-Head Ring (`1.0 GiB`) + **1 Pinned MoE Layer (`6.7 GiB`)** |
| **System RAM (~50 GiB usable)** | Non-experts (`34.8 GiB` in BF16, minus VRAM-pinned) + Pinned I/O Ring (`4 GiB`) + **1–2 Pinned MoE Layers (`~13 GiB`)** | Pinned I/O Ring (`4 GiB`) + **5–6 Pinned MoE Layers (`~38–42 GiB`)** |
| **SSD Streamed / Step** | **~215–225 GiB/step** (32–33 layers) -> **~18s I/O @ 12.5 GB/s** | **~195–205 GiB/step** (29–30 layers) -> **~16s I/O @ 12.5 GB/s** |

> **Startup Bubble Elimination**: Always pin **Layers 2..k** (the earliest MoE layers) in RAM/VRAM! When Step `t+1` begins at Layer 0, Layers `0, 1, 2..k` run completely from RAM/VRAM while the `io_uring` workers pre-fill the pinned ring with Layer `k+1..k+2` at full wire speed — zero cold-start stall!

---

## 2. Phased Development Plan

### Phase 0: Environment Setup & Hardware Microbenchmarks *(No 270 GB download required yet!)*
1. Create isolated `uv` virtual environment (`.venv`) with PyTorch + CUDA 12.6/12.8, Triton, FlashAttention-2, `safetensors`, `numpy`, `soundfile`, `Pillow`.
2. Write `benchmarks/bench_hardware.py` & `benchmarks/bench_io.c` (or C++/pybind11 extension) to measure on THIS exact machine:
   - Single-NVMe vs. Dual-NVMe `O_DIRECT` + `io_uring` (and multi-threaded `pread` `O_DIRECT` fallback) read throughput directly into `cudaHostAlloc` pinned buffers (confirming `11–13+ GB/s`!).
   - Check if CUDA GPUDirect Storage (`cuFile`) is usable or falls back to compat mode.
   - PCIe Gen4 x16 pinned H2D bandwidth concurrently with NVMe reads (verify PCIe root complex contention on AM5 / Ryzen 9 7900!).
   - RTX 4090 BF16 GEMM, FlashAttention-2, cuDNN SDPA, and Triton W4A16 synthetic MoE head microbenchmarks.
3. **Exit Gate**: Measured sustained Dual-NVMe → Pinned RAM → VRAM pipeline ≥ `10 GB/s` with zero page-cache bloat.

### Phase 1: Synthetic Full-Scale (40-Layer) Engine Skeleton & Overlap Verification
1. Build the core standalone PyTorch + C++/CUDA streaming runtime (`src/magi2_4090/`):
   - `io_engine/`: C++ extension using Linux `io_uring` + `O_DIRECT` (with automatic `pread` `O_DIRECT` thread-pool fallback) + CUDA pinned ring buffer + event-synchronized H2D copy stream.
   - `model/`: Clean single-GPU port of `Magi2Transformer` (removing `torchrun`/distributed boilerplate from `magi2.py`, adding Triton fused `rms_norm` and fused `mHC` Sinkhorn/mixing).
   - `scheduler.py`: 3-stage head-pipelined executor (`NVMe -> Pinned RAM -> VRAM -> Compute`) + static hot-layer pinning + optional dynamic dead-expert skipping (`n_tokens == 0`).
2. Benchmark on a **synthetic 40-layer dummy model** (reusing 2–4 real-sized 7.25 GB temporary files on both NVMe drives to simulate full 245 GB streaming without waiting on a 270 GB download) and verify exact numerical parity against `SandAI-org/MAGI-2/inference/model/magi2.py` on small synthetic dimensions!
3. **Exit Gate**: Bitwise/sub-ULP parity on synthetic DiT forward; verified overlap where GPU compute hides NVMe I/O at `S >= 31K`.

### Phase 2: Fused SM89 W4A16 Grouped MoE Kernels
1. Implement & benchmark our SM89 grouped MoE execution kernel (`src/magi2_4090/kernels/moe_w4a16.py`):
   - Support **NVFP4** (`E2M1` + block-16 `E4M3FN` scales, for `DAGroup-PKU/MAGI-2-NVFP4` & `mesmertech/MAGI-2-NVFP4`) and/or **GPTQ INT4** (group-64 asymmetric INT4, for `RadixArk/MAGI-2-INT4` — where Marlin SM89 W4A16 is a drop-in beast!).
   - Fused register-level dequant → BF16 MMA + fused `swiglu7` epilogue (no full-head BF16 unpack buffer!).
   - Grouped token dispatch per MoE head (single kernel launch per head for `W_gate_up` + `swiglu7`, single launch for `W_down`, replacing 512 Python `torch.mm` calls/head with 2 launches!).
2. **Exit Gate**: Per-head MoE latency on `S=31K` ≤ `25 ms/head` (`<= 400 ms/layer`), cosine similarity vs BF16 reference `>= 0.9999` (for identical quantized weights).

### Phase 3: Real Weight Ingestion, Repacker & First End-to-End Video+Audio Clip
1. Choose primary checkpoint (see Section 3 below), download transformer + companion models (`Qwen3.5-27B Q4_K_M` or `BF16`, `MAGI-2-TurboVAED`, `EAR_VAE`, `Wan2.2_VAE`).
2. Run `tools/repack_nvme.py` to build the 4 KiB-aligned dual-NVMe striped `.m2nvme` store.
3. Wire up Stage 1 (Text + Ref encoding) and Stage 3 (Turbo-VAED + EAR-VAE + ffmpeg muxing), strictly freeing each stage's weights before the next starts.
4. Generate our first real 540p 5s @ 12.5fps T2V and I2V MP4s with stereo audio and profile every millisecond (I/O wait, H2D wait, Attention, MoE, mHC)!
5. **Exit Gate**: End-to-end 540p 5s @ 12.5fps clip in **< 8 minutes** (beating the 15–21m community baseline with exact dense attention and all 16 steps!).

### Phase 4: Sol-Attn SM89 & TeaCache Acceleration
1. **Sol-Attn SM89** (`src/magi2_4090/kernels/sol_attn_magi2.py`):
   - Adapt `NVlabs/Sana` SM89 Sol-Attn to MAGI-2's **GQA 64:8** + **attention sinks** (`return_lse=True`, `out * sigmoid(lse - sinks)`), keeping text tokens as exact dense sinks + dense first `K` steps and dense boundary layers (`0, 1, 38, 39`).
   - Validate with the real-QKV correctness gate (`rel_l2 <= 0.005`) and visual A/B comparison at 540p & 720p.
2. **TeaCache for MAGI-2** (`src/magi2_4090/teacache.py`):
   - Adapt `Sana` `teacache.py` to MAGI-2's 16-step schedule and 4-stream `mHC` hidden state.
   - Calibrate polynomial/threshold on 16-step trajectories so 3–5 middle steps can be safely reused without temporal flicker or audio desync.
3. **Exit Gate**: 540p 5s @ 12.5fps in **~3.5–5 min**; 720p 5s @ 12.5fps in **~6–10 min**, with minimal perceptual degradation vs. exact 16-step dense baseline.

---

## 3. Open Design Decisions to Align On

Before we start writing Phase 0 benchmarks and downloading ~270 GB of weights, here are the key choices to decide together:

1. **Primary 4-bit Transformer Checkpoint**:
   - **Option A — `DAGroup-PKU/MAGI-2-NVFP4` (277.8 GiB)**: Best quality/simplicity balance — keeps ALL non-expert layers (`split_linear`, attention, `mHC`, dense layers) in exact BF16/FP32 and already splits each MoE layer into 8× 2-head NVFP4 parts.
   - **Option B — `RadixArk/MAGI-2-INT4` (271 GiB)**: Exact BF16 non-experts + GPTQ-calibrated group-64 INT4 experts (can leverage ultra-fast SM89 Marlin W4A16 kernels!).
   - **Option C — `mesmertech/MAGI-2-NVFP4` (253.6 GiB)**: Quantizes non-experts too, freeing ~24 GiB more RAM for caching extra MoE layers.
2. **Text Encoder (`Qwen3.5-27B`) Mode**:
   - **Option A (Recommended default)**: `Qwen3.5-27B Q4_K_M GGUF` (~16.7 GB) — fits entirely in 24 GB VRAM, encodes in seconds, proven in community clips.
   - **Option B (Optional high-fidelity mode)**: Full BF16 `Qwen3.5-27B` (56 GB) streamed layerwise once per prompt (~15–20s).
3. **Dual-NVMe Striping**:
   - Split the ~245 GB MoE shards ~50/50 across Drive A (`/mnt/ssd0`, `Samsung 990 PRO`) and Drive B (`/mnt/ssd1`, `SK hynix P41`, ~125 GB per drive), OR keep everything on Drive A only (simpler, single-drive ~6.5–7.5 GB/s, still compute-bound for ≥ 540p 10s / 720p 5s!).
