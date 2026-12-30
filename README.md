# magi2-local

A custom, high-throughput **single-GPU inference engine** for **Sand AI's MAGI-2** — a **482B-parameter** (27B active) Multi-Head Latent MoE joint audio-video diffusion transformer — engineered to run end-to-end on a single consumer **NVIDIA RTX 4090 (24 GiB VRAM)** with **64 GB system RAM** and **1 or 2 NVMe SSDs**.

Officially, MAGI-2 targets **8× 140+ GB datacenter GPUs** (`~900 GiB` BF16 weights + `56 GiB` BF16 `Qwen3.5-27B` text encoder). `magi2-local` runs the full 40-layer 482B model locally with **exact BF16 text & multimodal reference encoding**, **exact BF16/FP32 non-expert transformer weights**, **NVFP4 (4-bit) routed MoE experts**, synchronized **44.1 kHz stereo audio**, and **zero NVMe stall** (`0.00s` I/O wait across `4.17 TB` streamed per clip) at just **`11.65 GiB` peak VRAM**.

---

## How It Works

`magi2-local` splits generation into three strictly isolated stages so encoders, the 482B transformer, and decoders never compete for VRAM or system RAM:

1. **Stage 1 — Encode Conditions (`~28s`, `2.4 GiB` VRAM, `3.6 GiB` RAM)**: Streams the full `55.6 GB` exact BF16 `Qwen/Qwen3.5-27B` text/multimodal encoder one decoder layer at a time from NVMe onto the GPU (evicting each finished shard from the Linux page cache), encodes optional first-frame / reference media with `Wan2.2_VAE` and `EAR-VAE`, and frees all encoders back to `0 MiB` VRAM.
2. **Stage 2 — 16-Step 482B Denoising (`5.0–10.2 min`, `11.7 GiB` VRAM)**: Keeps non-expert weights (`34.8 GiB` BF16/FP32) split per layer (pinned in host RAM up to your budget, with the rest double-buffered from SSD) while streaming the 36 routed MoE layers (`243 GiB` NVFP4, 16 independent `432 MiB` heads per layer) through a 3-stage asynchronous pipeline:
   `[1–2× NVMe io_uring O_DIRECT -> Pinned RAM Ring] || [Async PCIe H2D -> VRAM Ring] || [SM89 Triton Compute]`
3. **Stage 3 — Decode & Mux (`~5s`, `6.9 GiB` VRAM)**: Frees the transformer completely, decodes video frames with `MAGI-2-TurboVAED`, decodes stereo 44.1 kHz audio with `EAR-VAE`, and streams both into an H.264/AAC MP4 via FFmpeg.

---

## Improvements Over Upstream `SandAI-org/MAGI-2` & Provenance

Upstream [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) is a multi-GPU BF16 reference implementation requiring Ulysses/Expert-Parallel distributed collectives, `flash-attn`, and a 4,096-iteration Python loop per MoE layer. Below is every major change in `magi2-local` and where each idea came from:

| Component / Improvement | Impact | Source / Provenance |
| --- | --- | --- |
| **NVFP4 Routed MoE + Exact BF16 Non-Experts** (`277.8 GiB` vs `898.8 GiB`) | `3.24×` smaller weights while keeping all 784 sensitive tensors (`split_linear`, `Attention`, `mHC` hyper-connections, `shared_expert`, routers, dense boundary layers `[0, 1, 38, 39]`) in exact BF16/FP32 (`cos > 0.9965`, `SNR > 21.6 dB`) | **Community checkpoint**: [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) |
| **1- or 2-SSD Striped `io_uring O_DIRECT` Flat Shards (`.m2nvme`)** | Streams 4 KiB-aligned, offline-unswizzled `432 MiB` MoE heads directly into CUDA pinned host ring buffers at **`14.69 GB/s`** (2× NVMe) with **zero OS page-cache thrashing** | **Inspired by** [`MiniMax-AI/MiniMax-M4`](https://github.com/MiniMax-AI/MiniMax-M4) (`MFlashKV` NVMe offloading) & [`RBA-MAGI-2`](https://github.com/AI4AI-for-Anything/RBA-fast-magi-2) (`nvme_64g`); **built from scratch** in C ([`_nvme_io.c`](src/magi2_local/io_engine/_nvme_io.c)) + Python ([`repack_nvme.py`](tools/repack_nvme.py), [`shard_format.py`](src/magi2_local/io_engine/shard_format.py)) |
| **3-Stage Async Overlap Pipeline (`NVMe \|\| PCIe H2D \|\| GPU Compute`)** | Deep NVMe lookahead (`12` heads), non-blocking CUDA event polling, and pre-compute H2D kickoff hide storage latency completely (**`0.00s` NVMe wait** across `4.17 TB` streamed per 16-step clip) | **Original systems engineering & profiling** ([`streamer.py`](src/magi2_local/io_engine/streamer.py)) |
| **Coalesced `tl.interleave` Triton NVFP4 Unpack (`888.4 GB/s`) + Native `torch._grouped_mm` (`125 TFLOPS`)** | Replaces upstream's 4,096-iteration Python MoE loop; `5.5×` faster on Ada (`SM89`) than a fused Triton W4A16 GEMM (`22.9 TFLOPS`) and `7.1×` faster than strided unpack (`124 GB/s`) | **Original experimentation & microbenchmarking** ([`nvfp4.py`](src/magi2_local/kernels/nvfp4.py), [`moe_grouped.py`](src/magi2_local/kernels/moe_grouped.py)) |
| **Zero-Atomic Deterministic `moe_gather_reduce` + Zero-Sync Grouped Dispatch + FP32 `bmm` Router** | Eliminates PyTorch `index_add_` bottleneck (`518 ms → 5.9 ms/layer`, **`88×` faster**), removes per-chunk GPU→CPU sync stalls (`576 → 36` syncs/step), and speeds up routing `4.5×` (`61.3 → 13.5 ms/layer`) | **Original profiling & Triton kernel work** ([`moe_grouped.py`](src/magi2_local/kernels/moe_grouped.py), [`magi2.py`](src/magi2_local/model/magi2.py), [`profile_layer.py`](benchmarks/profile_layer.py)) |
| **cuDNN 9 GQA (`64:8`) LSE Attention + Fused QK-Norm/RoPE/Sink-Gate/mHC + Chunked Long-Seq Ops** | Zero `flash-attn` build dependency; exact FP32 log-sum-exp (`lse`) attention sinks at `154–158 TFLOPS`; fused Triton QK-Norm+RoPE, 4-stream Sinkhorn `mHC`, and tiled `D=24576` RMSNorm; 64-bit offsets + chunked `HyperConnection`/`DenseMLP`/`PostAdapter`/`route` prevent OOM on 720p+ sequences | **Original SM89 Triton kernel work** ([`ops.py`](src/magi2_local/kernels/ops.py), [`magi2.py`](src/magi2_local/model/magi2.py)) |
| **Budget-Aware `NonExpertRunner` (RAM-Pinned + Pinned-Staged Async SSD Double-Buffering)** | Fits all `34.8 GiB` of BF16/FP32 non-experts into just `3.73 GiB` VRAM (1 dense + 2 MoE templates) and any user-configured Host RAM budget (safe ceiling auto-sized from `MemAvailable`) | **Original systems engineering** ([`non_experts.py`](src/magi2_local/io_engine/non_experts.py)) |
| **Layer-Streamed Exact BF16 `Qwen3.5-27B` with Per-Shard `mmap` Eviction** | Runs the full `55.6 GB` exact BF16 text + multimodal reference encoder in **`2.37 GiB` VRAM** and **`3.64 GiB` Host RSS** (`22–26s`), freeing to `0 MiB` before denoising | **Inspired by** `RBA-MAGI-2`'s zero-spike Qwen streaming concept; **built from scratch** with per-layer shard eviction + `POSIX_FADV_DONTNEED` ([`text_encoder.py`](src/magi2_local/pipeline/text_encoder.py)) |
| **Opt-In SM89 Triton Block-Sparse Attention (`Sol-Attn` for `64:8` GQA + Exact LSE Sinks)** | Hits **`0.94×` of cuDNN 9 SASS at 100% density** (`rel_l2=0.00012`) and **`2.15×–2.45×` faster at 720p**, while unconditionally keeping all audio, text, and reference tokens 100% dense | **Inspired by** [`NVlabs/Sana` (`sol-engine/models/minimax_h3/RTX4090`)](https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3/RTX4090); **built from scratch** for SM89 GQA 64:8 + LSE sinks ([`sparse_attn.py`](src/magi2_local/kernels/sparse_attn.py)) |
| **Opt-In Log-SNR Velocity Step Caching (`s5`, `s8_safe`, `s8`)** | Skips 5 or 8 redundant mid/late denoising steps using damped log-SNR $\lambda(t)$ 1st-order extrapolation (`< 50 MiB` VRAM, `0 GB` NVMe I/O on skipped steps → **`1.93×` faster end-to-end**) | **Inspired by** `RBA-MAGI-2`'s `{5,6,8,9,10,12,13,14}` log-SNR schedule & `NVlabs/Sana`'s `teacache.py`; **implemented from scratch** in velocity space ([`step_cache.py`](src/magi2_local/pipeline/step_cache.py)) |
| **Strict 3-Stage Lifecycle + Hardened Local Execution** | Safe `torch.load(..., weights_only=True)` for both VAEs, native PyTorch SDPA in `EAR-VAE`, eager `Wan2.2_VAE`, strict manifest/index path confinement, sandboxed FFmpeg (`-protocol_whitelist file`, timeouts, frame/duration caps), and memory-safe C `io_uring` error/EOF handling | **Original hardening & engineering** ([`runner.py`](src/magi2_local/pipeline/runner.py), [`ear_vae.py`](src/magi2_local/pipeline/ear_vae.py), [`vae2_2.py`](src/magi2_local/pipeline/vae2_2.py), [`references.py`](src/magi2_local/pipeline/references.py)) |

---

## Reference Hardware & Verified Performance

### Reference Machine Configuration

| Resource | Specification | Measured Throughput |
| --- | --- | --- |
| **GPU** | NVIDIA GeForce RTX 4090 (24 GiB GDDR6X, Ada `SM89`, PCIe Gen4 x16) | `26.85 GB/s` pinned H2D, `154–158 TFLOPS` cuDNN SDPA, `125 TFLOPS` grouped MoE, `888.4 GB/s` NVFP4 unpack |
| **CPU** | AMD Ryzen 9 7900 (12C / 24T, Zen 4) | AVX-512 |
| **System RAM** | 64 GB DDR5 (`61 GiB` usable) | `24 GiB` pinned non-expert budget + `6.05 GiB` NVMe pinned ring |
| **NVMe #1** | Samsung SSD 990 PRO 4TB (PCIe Gen4 x4) | `7.52 GB/s` `io_uring O_DIRECT` |
| **NVMe #2** | SK hynix Platinum P41 2TB (PCIe Gen4 x4) | `7.38 GB/s` `io_uring O_DIRECT` |
| **Aggregate Storage** | 2-SSD head-striped `.m2nvme` (`121.5 GiB` per drive) | **`14.69 GB/s`** sustained (`0.0%` contention under simultaneous `26.8 GB/s` PCIe H2D + Tensor Core GEMMs) |
| **OS / Software** | Ubuntu Linux `6.8`, Python `3.12.3`, PyTorch `2.16.0+cu132`, Triton `3.9.0`, `transformers==5.17.0` | Native Linux `io_uring` (automatic multi-thread `pread O_DIRECT` fallback if `io_uring` is restricted) |

### Verified End-to-End Real-Weight Benchmarks

Tested on Sand AI's official `sample_000` Image-to-Video prompt (`896×512` 540p, 5.0s @ 12.5 fps, 65 video frames + 44.1 kHz stereo audio, `32,583` tokens, `seed = 42`):

| Mode | Stage 1 (BF16 Qwen3.5 + VAE) | Stage 2 (482B DiT) | Stage 3 (VAEs + Mux) | Total Wall Time | Step Time (Dense / Sparse) | NVMe Wait | Peak VRAM | Quality vs Exact Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Exact Dense** *(default)* (`--cache-mode dense --attn-mode dense`) | `28.3 s` | `10.16 min` (16/16 steps) | `5.0 s` | **`10.73 min`** | `36.2 s` / — | **`0.00 s`** (`4.17 TB`) | **`11.65 GiB`** | Reference (100% dense) |
| **Fast Mode** (`--cache-mode s8_safe --attn-mode sol_conservative`) | `28.7 s` | **`4.98 min`** (8/16 steps) | `4.8 s` | **`5.55 min`** (`1.93×`) | `35.8 s` / **`30.8 s`** | **`0.01 s`** (`2.09 TB`) | **`11.66 GiB`** | `23.19 dB` video PSNR, `0.9617` audio spectral cos |

### What to Expect on Other Hardware & Resolutions

Because 482B NVFP4 streaming reads `243 GiB` (`260.9 GB`) of routed MoE experts per computed step, wall time is governed by `max(GPU_compute_time, 260.9 GB / NVMe_read_bandwidth)`:

| Configuration | 540p 5s @ 12.5 fps (Exact Dense, 16 steps) | 540p 5s @ 12.5 fps (Fast Mode, 8 steps) | 720p 5s @ 12.5 fps (Exact Dense, 16 steps) | 720p 5s @ 12.5 fps (Fast Mode, 8 steps) | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RTX 4090 + 2× Gen4 NVMe (`~14.7 GB/s`)** *(verified)* | **`~10.7 min`** *(measured)* | **`~5.6 min`** *(measured)* | `~18.5 min` *(compute-bound)* | `~7.5–9.0 min` | `11.7 GiB` (540p) / `~18.4 GiB` (720p) |
| **RTX 4090 + 1× Gen4 NVMe (`~7.4 GB/s`)** | `~11–12 min` *(I/O ≈ 35s/step)* | `~5.8–6.3 min` | `~18.5 min` *(compute-bound)* | `~8.0–9.5 min` | `11.7 GiB` (540p) / `~18.4 GiB` (720p) |
| **RTX 4090 + 1× Gen3 NVMe (`~3.4 GB/s`)** | `~21–23 min` *(I/O-bound: ~77s/step)* | `~11–12 min` | `~22–24 min` *(I/O-bound)* | `~11–13 min` | `11.7 GiB` / `~18.4 GiB` |
| **16 GiB Ampere/Ada/Blackwell GPU (e.g. RTX 4080 / 5070 Ti) + Gen4 NVMe** | `~15–20 min` *(fits in 11.7 GiB!)* | `~8–10 min` | May OOM at 720p; use `480p`/`540p` | Use `480p`/`540p` | `~11.7 GiB` at 540p |

> **1-SSD vs. 2-SSD**: At 540p (`36s/step` compute), a single top-tier PCIe Gen4 NVMe (`~7.5 GB/s`, `34.8s` per `260.9 GB`) already sits right at the compute/I/O balance point. A second Gen4 NVMe eliminates wait time on sparse steps (`30.8s`), shorter resolutions (`480p`), and faster GPUs (RTX 5090). On PCIe Gen3 NVMe (`~3.4 GB/s`), 2-SSD striping yields a straight **`~2×` speedup**.

---

## Minimum Requirements & Setup

> **Using an AI coding agent?** You can simply point your agent to this repository and ask it to set up the environment, download and repack the checkpoints for your SSD layout, and run your first generation — it has everything it needs to take care of the rest.

### Hardware & OS Requirements

| Requirement | Minimum | Recommended |
| --- | --- | --- |
| **OS** | Any `x86_64` glibc Linux distro with `gcc`, Linux kernel headers (`<linux/io_uring.h>`), and kernel `5.10+` (`O_DIRECT` filesystem) | Any modern Linux distro (Arch, Fedora, Debian, Ubuntu, openSUSE, NixOS, etc.) on kernel `6.1+` with `io_uring` enabled |
| **GPU** | NVIDIA Ampere/Ada/Blackwell GPU with **16 GiB VRAM** (BF16 + cuDNN 9 SDPA, for 480p/540p) | **RTX 4090 (24 GiB, SM89)** or RTX 5090 (32 GiB) |
| **System RAM** | **32 GB RAM** (use `--non-expert-ram-gb 8` to stream more non-experts from SSD) | **64 GB DDR5 RAM** (`--non-expert-ram-gb 24`) |
| **NVMe Storage** | **~340 GB** steady-state (`~620 GB` peak during download + repack, or `~360 GB` peak if repacking with `--delete-src-shards`) | **1× or 2× PCIe Gen4 NVMe SSDs** with **700 GB+** free |

*Steady-state disk breakdown*: repacked 482B `.m2nvme` store + split non-experts (`278 GiB`), `Qwen3.5-27B` BF16 (`55.6 GB`), `Wan2.2_VAE.pth` (`2.8 GB`), `EAR_VAE` (`0.6 GB`), `MAGI-2-TurboVAED` (`0.4 GB`) ≈ **`338 GiB`** total.

### Manual Setup (Step-by-Step)

#### 1. Create Environment & Install
Requires Python 3.12+, PyTorch `>= 2.6` with CUDA 12.8+ / 13.x (cuDNN 9 + `torch._grouped_mm`), Triton, and **`transformers==5.17.0`** (pinned by upstream MAGI-2 so `Qwen3.5-27B` chat template and video sampling match verbatim):

```bash
git clone https://github.com/GuilhermeFreire/magi2-local.git && cd magi2-local
uv venv .venv --python 3.12

# Install CUDA PyTorch first, then install this package & its remaining dependencies
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e .
```

*(On first run, `_nvme_io.c` is compiled atomically via `gcc` into `~/.cache/magi2-local/` keyed by source SHA-256.)*

#### 2. Download Checkpoints (~338 GiB total)
Downloads `DAGroup-PKU/RBA-MAGI-2-NVFP4`, exact BF16 `Qwen/Qwen3.5-27B`, `sand-ai/MAGI-2-TurboVAED`, `Wan-AI/Wan2.2-TI2V-5B` (`Wan2.2_VAE.pth`), and `earlab/EAR_VAE` with resumable `hf-xet` transfers (optional `--*-rev` flags allow pinning exact Hugging Face commit SHAs):

```bash
.venv/bin/python tools/download_ckpts.py --ckpt-root /path/to/magi2_ckpt --components all
```

#### 3. Repack Transformer into 4 KiB-Aligned `.m2nvme` Store (~4–5 min)

**2-SSD Striped Mode (fastest — `121.5 GiB` + `35 GiB` on drive 0, `121.5 GiB` on drive 1):**
```bash
PYTHONPATH=src .venv/bin/python tools/repack_nvme.py \
    --src /path/to/magi2_ckpt/RBA-MAGI-2-NVFP4 \
    --drive0 /mnt/ssd0/magi2_nvme \
    --drive1 /mnt/ssd1/magi2_nvme
```

**1-SSD Mode (simply omit `--drive1`; all `278 GiB` goes onto one NVMe):**
```bash
PYTHONPATH=src .venv/bin/python tools/repack_nvme.py \
    --src /path/to/magi2_ckpt/RBA-MAGI-2-NVFP4 \
    --drive0 /mnt/ssd0/magi2_nvme
```

*(Optional: add `--delete-src-shards` if disk space is tight — deletes freshly repacked source MoE shards only after `manifest.json` is written and verified.)*

#### 4. Generate Audio+Video (T2V / I2V / R2V)

**Exact 16-Step Dense (highest fidelity, ~10.7 min @ 540p 5s):**
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True .venv/bin/magi2-local \
    --nvme-dir /mnt/ssd0/magi2_nvme \
    --ckpt-root /path/to/magi2_ckpt \
    --prompt "A red fox running across fresh snow at sunrise, crisp crunching footsteps in the cold morning air." \
    --resolution 540p --seconds 5 --fps 12.5 --steps 16 --seed 42 \
    --non-expert-ram-gb 24 \
    --output outputs/fox_dense.mp4
```

**Fast Mode (~5.5 min @ 540p 5s, ~2× faster with near-dense quality):**
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True .venv/bin/magi2-local \
    --nvme-dir /mnt/ssd0/magi2_nvme \
    --ckpt-root /path/to/magi2_ckpt \
    --prompt-file path/to/prompt.txt \
    --image path/to/first_frame.jpg \
    --resolution 540p --seconds 5 --fps 12.5 --steps 16 --seed 42 \
    --non-expert-ram-gb 24 \
    --cache-mode s8_safe --attn-mode sol_conservative \
    --output outputs/clip_fast.mp4
```

**Key CLI flags** ([`cli.py`](src/magi2_local/pipeline/cli.py)):
- `--image`: first-frame image for Image-to-Video (I2V).
- `--reference-groups`: JSON list of multimodal references (`image_path` / `video_path` / `audio_path`) for Reference-to-Video (R2V).
- `--resolution {480p,540p,720p}`, `--aspect-ratio {16:9,9:16,4:3,3:4,1:1,21:9}`, `--seconds`, `--fps {12.5,25.0}`.
- `--cache-mode {dense,s5,s8_safe,s8}` (`dense` = 16/16 steps, `s5` = 11/16, `s8_safe`/`s8` = 8/16).
- `--attn-mode {dense,sol_conservative,sol_fast}` (`dense` = cuDNN 9, `sol_*` = SM89 Triton block-sparse GQA).
- `--non-expert-ram-gb`: Host RAM budget for pinned BF16/FP32 non-experts (auto-sized if omitted; use `24` on 64 GB hosts, `6–8` on 32 GB hosts).

#### 5. Run Verification & Regression Tests
```bash
PYTHONPATH=src:. .venv/bin/python tests/test_parity.py
PYTHONPATH=src:. .venv/bin/python tests/test_repack_and_nonexperts.py
PYTHONPATH=src:. .venv/bin/python tests/test_phase4_accel.py
PYTHONPATH=src:. .venv/bin/python tests/test_hardening.py
```

---

## Codebase Breakdown (From Scratch vs. Adapted)

- **Written from scratch (~70% of codebase)**:
  - Native C `io_uring` / `pread` `O_DIRECT` engine & 3-stage async streamer: [`src/magi2_local/io_engine/`](src/magi2_local/io_engine/) (`_nvme_io.c`, `shard_format.py`, `streamer.py`, `non_experts.py`)
  - All SM89 Triton GPU kernels: [`src/magi2_local/kernels/`](src/magi2_local/kernels/) (`nvfp4.py`, `ops.py`, `moe_grouped.py`, `sparse_attn.py`)
  - Single-GPU streaming `Magi2Transformer`: [`src/magi2_local/model/`](src/magi2_local/model/) (`config.py`, `magi2.py`)
  - 3-stage runner, CLI, log-SNR velocity step cache, and layer-streaming `Qwen3.5-27B` weight reader: `runner.py`, `cli.py`, `step_cache.py`, `text_encoder.py`
  - Repacker, downloader, parity/hardening test suites, and hardware microbenchmarks: [`tools/`](tools/), [`tests/`](tests/), [`benchmarks/`](benchmarks/)
- **Adapted from [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) (~30% of codebase)** to guarantee exact latent/prompt/media compatibility:
  - Video & audio VAEs (`turbo_vaed.py`, `vae2_2.py`, `ear_vae.py`), multimodal coordinate/sequence builder (`sequence.py`), reference media loaders (`references.py`), and the verbatim `Qwen3.5-27B` chat-template rules in `text_encoder.py`.

---

## Technical Notes & Benchmarks

- [01 — Research Notes & Roofline Analysis](docs/01_research_notes.md)
- [02 — System Architecture & Implementation Plan](docs/02_architecture_and_plan.md)
- [03 — Hardware Microbenchmarks (NVMe `io_uring`, PCIe H2D, SM89 NVFP4)](docs/03_phase0_benchmarks.md)
- [04 — Core Engine Parity & 40-Layer Streaming Benchmarks](docs/04_phase1_results.md)
- [05 — GPU Kernel & 3-Stage Overlap Optimizations](docs/05_phase2_results.md)
- [06 — Real-Weight End-to-End Verification & A/B Results](docs/06_phase3_4_real_results.md)

## License & Attribution

- Adapted model/VAE/pipeline components originate from [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2); see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- MAGI-2 model weights and derivatives (including [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4)) are governed by Sand AI's **MAGI Model Community License Agreement v1.0** (non-commercial use only without a separate commercial license).
