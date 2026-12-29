# 01 — MAGI-2 on RTX 4090: Deep Research Notes & Roofline Analysis

*Date: 2026-12-29*

---

## 1. Reference Hardware Profile

### 1.1 Machine Profile
- **GPU**: NVIDIA GeForce RTX 4090 (`24,564 MiB` VRAM, Ada Lovelace `SM89`, PCIe Gen4 x16 max)
  - Achieved BF16 Tensor Core (FP32 accum): ~130 TFLOPS (165 TFLOPS peak; 330 TFLOPS FP16 accum)
  - FP8 Tensor Core (`SM89` via cuBLASLt `_scaled_mm` / CUTLASS / Triton, NOT `torch.addmm`): ~330 TFLOPS (FP32 accum) / 660 TFLOPS (FP16 accum)
  - VRAM bandwidth: `1,008 GB/s`
  - Pinned PCIe Gen4 x16 H2D bandwidth: `~24–26 GB/s`
- **CPU**: AMD Ryzen 9 7900 (12 cores / 24 threads, Zen 4 with AVX-512, AVX-512 BF16, AVX-512 VNNI)
- **RAM**: `61 GiB` usable (~64 GB DDR5; ~48–52 GiB usable during dedicated runs)
- **Storage (Dual PCIe Gen4 x4 NVMe!)**:
  - **Drive A**: `Samsung SSD 990 PRO 4TB` (`PCIe Gen4 x4`, ~7.0–7.4 GB/s sequential read)
  - **Drive B**: `SK hynix Platinum P41 2TB` (`PCIe Gen4 x4`, ~6.5–7.0 GB/s sequential read)
  - **Combined striped NVMe read bandwidth**: **~12–14 GB/s**
- **Software**: Linux `6.8`, Python `3.12.3`, `uv`, CUDA `12.8` / `13.x` (GPUDirect Storage `nvidia-fs` kernel module not loaded, so native Linux `io_uring O_DIRECT` is used).

### 1.2 Storage Footprint Summary
- Total steady-state checkpoint disk footprint is **~270–340 GB** (4-bit MAGI-2 transformer `~245–278 GiB` plus companion models `Qwen3.5-27B`, `Wan2.2_VAE.pth`, `ear_vae_44k.pyt`, and `MAGI-2-TurboVAED`), fitting on a single NVMe drive or striped ~50/50 across two NVMe drives.

---

## 2. Exact MAGI-2 Architecture (Verified from `SandAI-org/MAGI-2`)

From `SandAI-org/MAGI-2` (`inference/model/magi2.py`, `configs/magi2.json`) and `sand-ai/MAGI-2` (`model.safetensors.index.json`):

### 2.1 Structural Summary
- **Unified single-stream Audio + Video + Text + Reference sequence**:
  - Layout: `[video] [audio] [text] [ref_audios] [ref_images] [ref_videos] [pad]`
  - Inside layers, tokens are stably sorted by modality (`VIDEO=0, AUDIO=1, TEXT=2`) so per-modality linear layers (`GroupedLinear`) and norms apply to contiguous slices.
  - **16 Euler denoising steps**, shifted flow schedule (`video_shift=7.0`, `audio_shift=3.0`), **no Classifier-Free Guidance (CFG)** (1 forward pass per step!).
- **Manifold-Constrained Hyper-Connections (`mHC`)**:
  - `num_stream = 4`, so the residual stream width is `4 * 6144 = 24,576` (`bf16`).
  - Every Attention and MLP branch is wrapped by a `HyperConnection` (`proj` in fp32 + 20 Sinkhorn iterations to form a doubly stochastic `4x4` stream-mixing matrix).
- **40 Transformer Layers (`hidden_size = 6144`)**:
  - **4 Dense Multimodal Layers** (`mm_layers = [0, 1, 38, 39]`): `num_modality = 3` (separate weights for video/audio/text), dense SwiGLU MLP (`intermediate_size = 16384`).
  - **36 Multi-Head Latent MoE Layers** (`moe_layers = [2..37]`):
    - **Attention**: Shared across modalities (`num_modality = 1`), GQA `64` query heads / `8` KV heads, `head_dim = 128`, QK RMSNorm, 4-axis multimodal Fourier RoPE, sigmoid output gate (`linear_g` fp32), and **attention sinks** (`sinks [64]` fp32 applied via `out * sigmoid(lse - sinks)`).
    - **MoE Block**:
      - `split_linear`: `6144 -> 8192`
      - `MultiHeadMoE`: splits `8192` into **`num_heads = 16` heads of `d_head = 512`**. Each head has its **own independent router and `256` experts** (`16 * 256 = 4,096` experts per layer!), activating `top_k = 8` experts per token per head via sigmoid gating + expert bias (`route_scale = 5.16`). Each expert is a clamped SwiGLU (`swiglu7`: `gate.clamp(max=7) * sigmoid(1.702*gate) * (up.clamp(-7,7) + 1)`) with `d_expert = 2048`.
      - `merge_linear`: `8192 -> 6144`
      - `shared_expert` (`intermediate = 2048`) + `modality_specific_expert` (`3 x intermediate = 2048`).

### 2.2 Exact Parameter & Memory Breakdown

| Component | Count | BF16 Size | 8-Bit Size (~1.05 B/p) | 4-Bit Size (~0.5625 B/p) |
| --- | ---: | ---: | ---: | ---: |
| Dense mm_layers (`0, 1, 38, 39`) | 4 layers | **10.04 GB** (2.51 GB/layer) | ~5.3 GB | **2.88 GB** |
| MoE non-routed (`Attn + mHC + split/merge + shared + mod_spec + router`) | 36 layers | **26.80 GB** (0.744 GB/layer) | ~14.1 GB | **7.92 GB** |
| **Subtotal: ALL non-routed weights** | **40 layers** | **36.84 GB** | **~19.4 GB** | **10.80 GB** |
| Single routed expert (`512 -> 2048 -> 512`, SwiGLU) | 3.15M params | 6.29 MB | 3.30 MB | **1.77 MB** |
| Single MoE head (256 experts) | 805M params | 1.61 GB | 0.85 GB | **453 MB** |
| One MoE layer routed experts (16 heads = 4,096 experts) | 12.89B params | 25.77 GB | 13.53 GB | **7.25 GB** |
| **All 36 MoE layers routed experts** | **463.9B params** | **927.71 GB** | **487.05 GB** | **260.92 GB** |
| **TOTAL Transformer** | **482B params** | **964.56 GB** | **~506 GB** | **~245–278 GiB** *(depends on non-expert precision)* |

### 2.3 Companion Components ("The Appendages")

| Component | Official Source | Official Size | RTX 4090 Strategy |
| --- | --- | ---: | --- |
| **Text Encoder** | `Qwen/Qwen3.5-27B` (extracts `hidden_states[-3]` = layer 61 of 64, width `5120`) | 56 GB (BF16) | **Option A (Fast)**: `Qwen3.5-27B Q4_K_M GGUF` (~16.74 GB, fits in 24 GB VRAM, ~2–5s). **Option B (Exact)**: BF16 layerwise streamed from SSD/RAM (~15–20s, runs once per prompt). Note: official code requires exact chat template / tokenization (`transformers==5.17.0` behavior). |
| **Video VAE Encoder** | `Wan-AI/Wan2.2-TI2V-5B` (`Wan2.2_VAE.pth`) | 2.8 GB | Needed only for I2V / R2V. Fits in VRAM; unload before denoising. |
| **Audio VAE** | `earlab/EAR_VAE` (`ear_vae_44k.pyt`) | 0.6 GB | Fits in VRAM; encode refs before denoising, decode 44.1 kHz stereo after denoising. |
| **Video Decoder** | `sand-ai/MAGI-2-TurboVAED` | 0.4 GB | Fits in VRAM; load after denoising & tile if needed. |

---

## 3. Critical Insight: Video Diffusion MoE != LLM Decode MoE

In autoregressive LLM decoding (`S = 1`), top-8/256 routing touches only 3% of experts per layer.
In MAGI-2 video diffusion, an entire spatiotemporal sequence runs in **one forward pass**:

| Workload | Latent `T` | Video Tokens `V` | Audio Tokens `A` | Total `S` (incl. ~256 text) | `hidden` `[S, 24576]` BF16 | Avg Tokens / Expert (`S/32`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **540p 5s @ 12.5fps** (`896x512`) | 17 | 30,464 | 224 | **30,944** | **1.52 GB** | **967** |
| **540p 10s @ 12.5fps** / **5s @ 25fps** | 32 | 57,344 | 431 | **58,031** | **2.85 GB** | **1,814** |
| **720p 5s @ 12.5fps** (`1280x720`) | 17 | 61,200 | 224 | **61,680** | **3.03 GB** | **1,928** |
| **540p 10s @ 25fps** | 63 | 112,896 | 431 | **113,583** | **5.58 GB** | **3,550** |
| **720p 10s @ 25fps** | 63 | 226,800 | 431 | **227,487** | **11.18 GB** | **7,109** |

**Consequences:**
1. **Nearly 100% of all 4,096 experts per layer are active every step** (though checking `n == 0` still skips dead experts for free).
2. **Every expert GEMM has huge batch size** (`M ≈ 967` to `7,109` tokens!), which puts MoE GEMMs firmly in the **compute-bound** regime on RTX 4090!
3. **Upstream `magi2.py` bottleneck**: `MultiHeadMoE._experts()` loops in Python over `16 × 256 = 4,096` experts issuing individual `torch.mm` calls (2.35M Python GEMM dispatches per 16-step generation!). Replacing this with fused grouped GEMM per head is mandatory.
4. **Streaming granularity**: Because each MoE head (`256` experts) is completely independent and weighs only **453 MB in 4-bit**, we never need a whole layer in VRAM — a **2-head or 4-head VRAM ping-pong ring** takes only **0.9–1.8 GB VRAM**, leaving ~16–20 GB VRAM for activations + pinned hot weights!

---

## 4. Roofline Analysis on This Exact Hardware

Assuming RTX 4090 achieved `130 TFLOPS` BF16 GEMM, `120 TFLOPS` FlashAttn-2, `24 GB/s` pinned PCIe H2D, `6.5 GB/s` single NVMe (`990 PRO`), and `12.5 GB/s` dual-NVMe striped (`990 PRO + P41`), with 4-bit routed experts (`7.25 GB/layer`) and non-routed weights resident in RAM:

| Workload | Per-Layer Compute (`Attn + MoE`) | 1×NVMe (`7.25 GB`) | 2×NVMe (`7.25 GB`) | PCIe H2D (`7.25 GB`) | Bottleneck (2×NVMe) | Est. 16-Step Dense | Est. w/ Sol-Attn (16 steps) | Est. w/ Sol-Attn + TeaCache (10 steps) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **540p 5s @ 12.5fps** (`31K`) | `261 + 329 = 591 ms` | 1,115 ms | **580 ms** | 302 ms | **Balanced / Compute** | **6.0 min** *(11.0m on 1×NVMe)* | **5.7 min** | **3.6 min** |
| **540p 10s @ 12.5fps** (`58K`) | `919 + 618 = 1,536 ms` | 1,115 ms | **580 ms** | 302 ms | **Compute** | **15.8 min** | **8.9 min** | **5.6 min** |
| **720p 5s @ 12.5fps** (`62K`) | `1,039 + 657 = 1,696 ms` | 1,115 ms | **580 ms** | 302 ms | **Compute** | **17.4 min** | **9.7 min** | **6.1 min** |
| **540p 10s @ 25fps** (`114K`) | `3,523 + 1,209 = 4,732 ms` | 1,115 ms | **580 ms** | 302 ms | **Compute (Attn)** | **49.2 min** | **22.9 min** | **14.3 min** |
| **720p 10s @ 25fps** (`227K`) | `14,131 + 2,422 = 16,553 ms` | 1,115 ms | **580 ms** | 302 ms | **Compute (Attn)** | **174.0 min** | **68.5 min** | **42.8 min** |

> **Key Takeaway:** On 4-bit weights with dual-NVMe `O_DIRECT` + `io_uring` prefetching, **NVMe streaming latency is 100% hidden behind GPU compute across every single workload ≥ 540p 5s @ 12.5fps!** Even on a single NVMe drive, everything ≥ 540p 10s@12.5fps or 720p 5s@12.5fps is compute-bound!

---

## 5. Techniques Borrowed from Reference Repositories

### 5.1 From `NVlabs/Sana` (`sol-engine/models/minimax_h3/RTX4090`) & `@xieenze_jr`
Inspecting `NVlabs/Sana` (`sol-engine/models/minimax_h3/RTX4090/{README.md, adapter.py, teacache.py, pipeline.py, gpu_infer.py}`):
- **End-to-end 4.44× speedup on RTX 4090** (`2239s → 504s` on 33B BF16 MiniMax-H3 768p@5s):
  - **TeaCache** (`teacache.py`): **3.18× speedup** by probing relative L1 change of modulated block inputs and reusing the cached block-stack residual when accumulated change `< threshold` (with `retain_steps` warmup + `cooldown_steps` exact tail). For MAGI-2 (16 steps, 4-stream `mHC`), we can adapt this to skip ~4–6 smooth middle steps (~1.3–1.6× speedup) after empirical calibration.
  - **SM89 Sol-Attn** (`adapter.py`): **1.22× incremental** (3–4× on attention itself, `19.65%` effective block density at 38K tokens!) using block-pooled key centroids, diagonal thresholding (`tau=1.0`), exact local band (`|i-j| <= 1`), exact dense text/sink prefix queries, dense first steps + first 2 layers, and a one-shot real-QKV correctness gate (`rel_l2 <= 0.005`). For MAGI-2, we must extend Sol-Attn to support **GQA 64:8** and return **LSE** so MAGI-2's attention sinks (`sigmoid(lse - sinks)`) stay exact!
  - **Strict component residency** (`pipeline.py`): Keep text encoder, DiT, and VAEs mutually exclusive on the 24 GB GPU; materialize full VAE only for decoding with bounded tile batches.
  - **Regional `torch.compile`**: Compile repeating homogeneous blocks without tracing the whole offload loop.

### 5.2 From `MiniMax-AI/MiniMax-M4` (`MFlashKV`, Technical Report §3.1 & §3.3)
Inspecting `MiniMax-AI/MiniMax-M4` (`MiniMax_M4_Technical_Report.pdf`, pages 20–26):
- **4 KiB Page-Aligned Storage Layout**: Zero read amplification by aligning every streamed unit (in M4, 16-token KV blocks; in MAGI-2, quantized MoE head chunks) to 4 KiB NVMe boundaries.
- **Zero-Polling Split Submit/Complete Async I/O**: Separate I/O submission from completion synchronization so compute threads/streams never spin-poll waiting for NVMe. On Linux 6.8 with dual consumer NVMe, `io_uring` + `O_DIRECT` + `cudaHostRegister` pinned buffers gives us the exact single-CPU-overhead-free equivalent without needing enterprise RDMA/GPUDirect Storage drivers (though we will also benchmark whether CUDA GDS `cuFile` works on this box!).
- **Lookahead Prefetching**: In M4, layer `n-2` triggers SSD reads for layer `n`. In MAGI-2, the layer/head execution sequence is **100% deterministic**, so while Attention of layer `L` runs, NVMe prefetches heads `0..k` of layer `L`; while head `h` computes on GPU, NVMe reads head `h+2` into pinned RAM while PCIe H2D transfers head `h+1` into VRAM!
- **Memory-Traffic & Power-Aware Design**: Minimize redundant HBM round-trips (e.g., fuse W4 dequant + GEMM + SwiGLU; fuse `rms_norm` and `mHC` Sinkhorn/mixing in Triton) to avoid hitting the RTX 4090's 450W power wall on memory-heavy ops.

### 5.3 Survey of Community Pre-Quantized Checkpoints & RTX 4090 Baseline
Surveying community Hugging Face 4-bit quantizations and published RTX 4090 benchmarks:

| Checkpoint | Size on Disk | Non-Expert Precision | Expert Quant Format | Pros / Cons for Our SM89 Engine |
| --- | ---: | --- | --- | --- |
| **`DAGroup-PKU/MAGI-2-NVFP4`** *(RBA-MAGI-2)* | **277.81 GiB** (37 shards) | **Exact BF16 / FP32** (34.81 GiB in shard 1!) | NVFP4 (`E2M1` + block-16 `E4M3FN / 1024`, 32×4×4 swizzled), **pre-partitioned into 8× 2-head parts/layer** (`6.75 GiB/layer`) | **Top Quality Pick!** Preserves `split_linear`, attention, `mHC`, and dense layers in exact BF16 (`SNR > 21.6 dB`, `cos > 0.9965`). Unswizzle once during NVMe repacking so our SM89 W4A16 kernel reads linear block-16 scales directly! |
| **`RadixArk/MAGI-2-INT4`** | **271 GiB** (41 shards) | **Exact BF16 / FP32** (`dense-0..4`) | **GPTQ-calibrated** asymmetric INT4, group size 64 (`experts-02..37`) | **Best for Marlin W4A16!** GPTQ calibration + group-64 INT4 maps natively to existing Marlin / Triton SM89 INT4×BF16 kernels! |
| **`mesmertech/MAGI-2-NVFP4`** | **253.55 GiB** (41 shards) | Quantized NVFP4 | NVFP4 (`E2M1` + block-16 `E4M3FN` + FP32 per-expert scale) | Smallest NVFP4 (saves ~24 GiB RAM for non-experts!), proven on RTX 4090 in `ComfyUI-MAGI2Wrapper`. |
| **`mesmertech/MAGI-2-INT4-ConvRot`** | **228.04 GiB** | Quantized INT4 ConvRot | Signed INT4 + per-row FP32 scale + 256-col Hadamard rotation | Smallest disk footprint (`228 GiB`), requires online Hadamard rotation of inputs. |
| **`mesmertech/MAGI-2-W4A8-ConvRot`** | **256.09 GiB** | Quantized W4A8 ConvRot | 4-bit codebook LUT + block-16 FP8 + per-row FP32 + Hadamard | Extra codebook dequant overhead vs plain INT4/NVFP4. |

**Existing RTX 4090 Benchmark (`ComfyUI-MAGI2Wrapper`, exact same CPU+RAM+GPU class: RTX 4090 + Ryzen 9 7900 + 61 GB RAM + 6.4 GB/s NVMe):**
- Initial release (`NVFP4`, 848×480, 5.2s @ 12.5fps, 16 steps): **21m 13s** (`77.5 s/step`, effective read rate `~2.7 GB/s`).
- Latest release (multi-reader `pread` + `POSIX_FADV_DONTNEED` + cross-head pipelining): **~14–15 min** (`~52–56 s/step`, effective read rate `~3.7–4.2 GB/s`).
- **Why we can beat this by 2.5×–4×**:
  1. Dual-NVMe `O_DIRECT` + `io_uring` striping (`~12–13 GB/s` vs `~3.7–4.2 GB/s` buffered `pread` on 1 drive).
  2. Fused SM89 W4A16 grouped MoE GEMM (no full-tensor BF16 unpack into VRAM).
  3. SM89 Sol-Attn + optional TeaCache.
  4. Native standalone engine (zero ComfyUI graph/wrapper overhead).
