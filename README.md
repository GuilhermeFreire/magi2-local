# MAGI-2 Single-GPU RTX 4090 Inference Engine

A custom, high-throughput **single-GPU inference engine** for **Sand AI's MAGI-2** — a **482B-parameter** (27B active) Multi-Head Latent MoE joint audio-video diffusion transformer — engineered to run end-to-end on a single consumer **NVIDIA RTX 4090 (24 GiB VRAM)** with **64 GB system RAM** and **1 or 2 NVMe SSDs**.

Officially, MAGI-2 targets **8× 140+ GB datacenter GPUs** (`~900 GiB` BF16 weights + `56 GiB` BF16 `Qwen3.5-27B` text encoder). This engine runs the full 40-layer 482B model locally with **exact BF16 text encoding**, **exact BF16/FP32 non-expert weights**, **NVFP4 routed MoE experts**, synchronized **44.1 kHz stereo audio**, and **zero NVMe stall** (`0.00s` I/O wait across `4.17 TB` streamed per clip) at just **`11.65 GiB` peak VRAM**.

---

## Improvements Over Upstream `SandAI-org/MAGI-2` & Provenance

Upstream [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) is a multi-GPU BF16 reference implementation requiring Ulysses/EP distributed collectives, `flash-attn`, and a 4,096-iteration Python MoE expert loop. Below is every major improvement in this engine and where the idea came from:

| Component / Improvement | Impact | Source / Provenance |
| --- | --- | --- |
| **NVFP4 MoE + Exact BF16 Non-Experts** (`277.8 GiB` vs `898.8 GiB`) | `3.24×` smaller weights while keeping all 784 sensitive tensors (`split_linear`, `Attention`, `mHC`, `shared_expert`, routers, dense layers `[0, 1, 38, 39]`) in exact BF16/FP32 (`cos > 0.9965`, `SNR > 21.6 dB`) | **Community checkpoint**: [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) (discovered during research) |
| **1- or 2-SSD Striped `io_uring O_DIRECT` Flat Shards (`.m2nvme`)** | Streams 4 KiB-aligned, offline CuTe-unswizzled 432 MiB MoE heads directly into CUDA pinned ring buffers at **`14.69 GB/s`** (2× NVMe) with **zero Linux page-cache thrashing** | **Inspired by** [`MiniMax-AI/MiniMax-M4`](https://github.com/MiniMax-AI/MiniMax-M4) (`MFlashKV` NVMe offloading) & [`RBA-MAGI-2`](https://github.com/AI4AI-for-Anything/RBA-fast-magi-2) (`nvme_64g`); **built from scratch** in C ([`_nvme_io.c`](src/magi2_4090/io_engine/_nvme_io.c)) + Python ([`repack_nvme.py`](tools/repack_nvme.py), [`shard_format.py`](src/magi2_4090/io_engine/shard_format.py)) |
| **3-Stage Async Overlap Pipeline (`NVMe \|\| PCIe H2D \|\| GPU Compute`)** | `nvme_lookahead=12`, non-blocking CUDA event polling, and pre-compute H2D kickoff eliminate NVMe stalls completely (**`0.00s` wait** across `4.17 TB` read per 16-step clip) | **Original engineering & profiling** ([`streamer.py`](src/magi2_4090/io_engine/streamer.py), [`docs/05_phase2_results.md`](docs/05_phase2_results.md)) |
| **Coalesced `tl.interleave` Triton NVFP4 Unpack (`888.4 GB/s`) + Native `torch._grouped_mm` (`125 TFLOPS`)** | Replaces upstream's 4,096-iteration Python MoE loop; `5.5×` faster on SM89 than a fused Triton W4A16 GEMM (`22.9 TFLOPS`) and `7.1×` faster than strided unpack (`124 GB/s`) | **Original experimentation & microbenchmarking** ([`nvfp4.py`](src/magi2_4090/kernels/nvfp4.py), [`moe_grouped.py`](src/magi2_4090/kernels/moe_grouped.py), [`docs/03_phase0_benchmarks.md`](docs/03_phase0_benchmarks.md)) |
| **Zero-Atomic Deterministic `moe_gather_reduce` + 1-Sync Batched Routing + FP32 `bmm` Router** | Eliminates `index_add_` bottleneck (`518 ms → 5.9 ms/layer`, **`88×` faster**), cuts GPU→CPU syncs from `576 → 36`/step, and speeds up routing `4.5×` (`61.3 → 13.5 ms/layer`) | **Original profiling & Triton kernel work** ([`moe_grouped.py`](src/magi2_4090/kernels/moe_grouped.py), [`magi2.py`](src/magi2_4090/model/magi2.py), [`benchmarks/profile_layer.py`](benchmarks/profile_layer.py)) |
| **cuDNN 9 GQA (`64:8`) LSE Attention + Fused QK-Norm/RoPE/Sink-Gate/mHC + Chunked 720p Ops** | Zero `flash-attn` build dependency; exact FP32 `lse` attention sinks at `154–158 TFLOPS`; fused Triton QK-Norm+RoPE & 4-stream Sinkhorn `mHC`; chunked `HyperConnection`/`DenseMLP` prevent 720p OOM (`-2.6 GiB` VRAM at 540p) | **Original SM89 Triton kernel work** ([`ops.py`](src/magi2_4090/kernels/ops.py), [`magi2.py`](src/magi2_4090/model/magi2.py)) |
| **Budget-Aware `NonExpertRunner` (RAM-Pinned + Async SSD Double-Buffering)** | Fits all `34.8 GiB` of BF16/FP32 non-experts into just `3.73 GiB` VRAM (1 dense + 2 MoE templates) and any user-configured Host RAM budget (default auto-sized for 64 GB hosts) | **Original systems engineering** ([`non_experts.py`](src/magi2_4090/io_engine/non_experts.py)) |
| **Layer-Streamed Exact BF16 `Qwen3.5-27B` with Per-Shard `mmap` Eviction** | Runs the full `55.6 GB` exact BF16 text + multimodal reference encoder in **`2.37 GiB` VRAM** and **`3.64 GiB` Host RSS** (`22–26s`), freeing to `0 MiB` before denoising | **Inspired by** `RBA-MAGI-2`'s zero-spike Qwen streaming concept; **built from scratch** with per-layer shard eviction + `POSIX_FADV_DONTNEED` ([`text_encoder.py`](src/magi2_4090/pipeline/text_encoder.py)) |
| **SM89 Triton Block-Sparse Attention (`Sol-Attn` for `64:8` GQA + Exact LSE Sinks)** | Opt-in sparse attention hitting **`0.94×` of cuDNN 9 SASS at 100% density** (`rel_l2=0.00012`) and **`2.15×–2.45×` faster at 720p**, while keeping all audio, text, and reference tokens 100% dense | **Inspired by** [`NVlabs/Sana` (`sol-engine/models/minimax_h3/RTX4090`)](https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3/RTX4090); **built from scratch** for SM89 GQA 64:8 + LSE sinks ([`sparse_attn.py`](src/magi2_4090/kernels/sparse_attn.py)) |
| **Opt-In Log-SNR Velocity Step Caching (`s5`, `s8_safe`, `s8`)** | Skips 5 or 8 redundant mid/late steps with damped log-SNR $\lambda(t)$ 1st-order extrapolation (`< 50 MiB` VRAM, `0 GB` NVMe I/O on skipped steps → **`1.93×` faster end-to-end**) | **Inspired by** `RBA-MAGI-2`'s `{5,6,8,9,10,12,13,14}` log-SNR schedule & `NVlabs/Sana`'s `teacache.py`; **implemented from scratch** in velocity space ([`step_cache.py`](src/magi2_4090/pipeline/step_cache.py)) |
| **Strict 3-Stage Component Lifecycle (Encode → Free → Denoise → Free → Decode)** | Prevents encoders, DiT, and VAEs from ever competing for VRAM or Host RAM; adapts `EAR-VAE` to native PyTorch SDPA and runs `Wan2.2_VAE` eager for PyTorch 2.16 compatibility | **Inspired by** `RBA-MAGI-2` `nvme_64g` & standard low-VRAM diffusion engines ([`runner.py`](src/magi2_4090/pipeline/runner.py), [`ear_vae.py`](src/magi2_4090/pipeline/ear_vae.py), [`vae2_2.py`](src/magi2_4090/pipeline/vae2_2.py)) |

---

## Reference Hardware & Verified Performance

### Reference Machine Configuration

| Resource | Specification | Measured Throughput |
| --- | --- | --- |
| **GPU** | NVIDIA GeForce RTX 4090 (24 GiB GDDR6X, SM89, PCIe Gen4 x16) | `26.85 GB/s` pinned H2D, `154–158 TFLOPS` cuDNN SDPA, `125 TFLOPS` grouped MoE, `888.4 GB/s` NVFP4 unpack |
| **CPU** | AMD Ryzen 9 7900 (12C / 24T, Zen 4) | AVX-512 |
| **System RAM** | 64 GB DDR5 (`61 GiB` usable) | `24 GiB` pinned non-expert budget + `6.05 GiB` NVMe pinned ring |
| **NVMe #1** | Samsung SSD 990 PRO 4TB (PCIe Gen4 x4) | `7.52 GB/s` `io_uring O_DIRECT` |
| **NVMe #2** | SK hynix Platinum P41 2TB (`/`, PCIe Gen4 x4) | `7.38 GB/s` `io_uring O_DIRECT` |
| **Aggregate Storage** | 2-SSD head-striped `.m2nvme` (`121.5 GiB` per drive) | **`14.69 GB/s`** sustained (`0.0%` contention under simultaneous `26.8 GB/s` PCIe H2D + Tensor Core GEMMs) |
| **OS / Software** | Ubuntu Linux `6.8`, Python `3.12.3`, PyTorch `2.16.0+cu132`, Triton `3.9.0`, `transformers==5.17.0` | Native Linux `io_uring` (automatic multi-thread `pread O_DIRECT` fallback if `io_uring` is restricted) |

### Verified Real-Weight End-to-End Benchmarks

Tested on Sand AI's official `sample_000` I2V (`896×512` 540p, 5.0s @ 12.5 fps, 65 video frames + 44.1 kHz stereo audio, `S = 32,583` tokens, `seed = 42`):

| Mode | Stage 1 (BF16 Qwen3.5 + VAE) | Stage 2 (482B DiT) | Stage 3 (VAEs + Mux) | Total Wall Time | Step Time (Dense / Sparse) | NVMe Wait | Peak VRAM | Quality vs Exact Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Exact Dense** (`--cache-mode dense --attn-mode dense`) | `28.3 s` | `10.16 min` (16/16) | `5.0 s` | **`10.73 min`** | `36.2 s` / — | **`0.00 s`** (`4.17 TB`) | **`11.65 GiB`** | Reference (100% dense) |
| **Phase 4 Fast** (`--cache-mode s8_safe --attn-mode sol_conservative`) | `28.7 s` | **`4.98 min`** (8/16) | `4.8 s` | **`5.55 min`** (`1.93×`) | `35.8 s` / **`30.8 s`** | **`0.01 s`** (`2.09 TB`) | **`11.66 GiB`** | `23.19 dB` video PSNR, `0.9617` audio spectral cos |

### What to Expect on Different Hardware & Resolutions

Because 482B NVFP4 streaming reads `243 GiB` (`260.9 GB`) of routed MoE experts per computed step, performance is governed by `max(GPU_compute_time, 260.9 GB / NVMe_read_bandwidth)`:

| Configuration | 540p 5s @ 12.5 fps (Exact 16-Step) | 540p 5s @ 12.5 fps (`s8_safe` + `sol_conservative`) | 720p 5s @ 12.5 fps (Exact 16-Step) | 720p 5s @ 12.5 fps (`s8_safe` + `sol_conservative`) | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RTX 4090 + 2× Gen4 NVMe (`~14.7 GB/s`)** *(verified)* | **`~10.7 min`** *(measured)* | **`~5.6 min`** *(measured)* | `~18.5 min` *(compute-bound)* | `~7.5–9.0 min` | `11.7 GiB` (540p) / `~18.4 GiB` (720p) |
| **RTX 4090 + 1× Gen4 NVMe (`~7.4 GB/s`)** | `~11–12 min` *(I/O ≈ 35s/step)* | `~5.8–6.3 min` | `~18.5 min` *(still compute-bound!)* | `~8–9.5 min` | `11.7 GiB` (540p) / `~18.4 GiB` (720p) |
| **RTX 4090 + 1× Gen3 NVMe (`~3.4 GB/s`)** | `~21–23 min` *(I/O-bound: ~77s/step)* | `~11–12 min` | `~22–24 min` *(I/O-bound)* | `~11–13 min` | `11.7 GiB` / `~18.4 GiB` |
| **16 GiB SM89/SM86 GPU (e.g. RTX 4080 / 5070 Ti) + Gen4 NVMe** | `~15–20 min` *(540p fits in 11.7 GiB!)* | `~8–10 min` | May OOM at 720p; use `480p`/`540p` | Use `480p`/`540p` | `~11.7 GiB` at 540p |

> **Key takeaway on 1-SSD vs 2-SSD**: At 540p (`36s/step` compute), a single top-tier Gen4 NVMe (`7.5 GB/s`, `34.8s` to read `260.9 GB`) is already right at the compute-vs-I/O balance point! A second Gen4 NVMe gives zero-wait headroom for fast/sparse steps (`30.8s/step`), shorter sequences (`480p`), and future RTX 5090 / FP4 Tensor Core speeds. On Gen3 NVMe (`~3.4 GB/s`), 2-SSD striping delivers a straight **`~2×` speedup**.

---

## Minimum Requirements & Setup

> **Using an AI coding agent?** You can simply point your agent to this repository and ask it to set up the environment, download and repack the checkpoints for your SSD layout, and run your first generation — it has everything it needs to take care of the rest.

### Hardware & OS Requirements

| Requirement | Minimum | Recommended |
| --- | --- | --- |
| **OS** | Linux (x86_64) with `gcc` and kernel `5.10+` (`O_DIRECT`; `io_uring` preferred) | Ubuntu 22.04 / 24.04 (kernel `6.1+`) |
| **GPU** | NVIDIA Ampere/Ada/Blackwell GPU with **16 GiB VRAM** (for 480p/540p, BF16 + cuDNN 9 SDPA) | **RTX 4090 (24 GiB, SM89)** or RTX 5090 (32 GiB) |
| **System RAM** | **32 GB RAM** (use `--non-expert-ram-gb 8` to stream more non-experts from SSD) | **64 GB DDR5 RAM** (`--non-expert-ram-gb 24`) |
| **NVMe Storage** | **~340 GB** steady-state (`~620 GB` temporary during download + repack if keeping raw shards; or use `--delete-src-shards` during repack to need only `~360 GB` peak!) | **1× or 2× PCIe Gen4 NVMe SSDs** with **700 GB+** free |

*Steady-state disk breakdown*: repacked 482B `.m2nvme` store + split non-experts (`278 GiB`), `Qwen3.5-27B` BF16 (`55.6 GB`), `Wan2.2_VAE.pth` (`2.8 GB`), `EAR_VAE` (`0.6 GB`), `MAGI-2-TurboVAED` (`0.4 GB`) ≈ **`338 GiB`** total.

### Manual Setup (Step-by-Step)

#### 1. Create Environment & Install Dependencies
Requires Python 3.12+, PyTorch with CUDA 12.8+ / 13.x (cuDNN 9 + `torch._grouped_mm`), Triton, and **`transformers==5.17.0`** (pinned by upstream MAGI-2 so `Qwen3.5-27B` chat template & video sampling match verbatim):

```bash
git clone <your-repo-url> magi2-rtx4090 && cd magi2-rtx4090
uv venv .venv --python 3.12

# Install PyTorch (CUDA 12.8 or 13.x) + Triton + runtime dependencies
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python \
    "transformers==5.17.0" diffusers accelerate "huggingface-hub>=1.0" hf-xet \
    safetensors einops pillow soundfile imageio-ffmpeg numpy
```

*(On first run, `_nvme_io.c` is automatically compiled into `_nvme_io.so` using `gcc`.)*

#### 2. Download Checkpoints (~338 GiB total)
Downloads `DAGroup-PKU/RBA-MAGI-2-NVFP4`, exact BF16 `Qwen/Qwen3.5-27B`, `sand-ai/MAGI-2-TurboVAED`, `Wan-AI/Wan2.2-TI2V-5B` (`Wan2.2_VAE.pth`), and `earlab/EAR_VAE` with resumable `hf-xet` acceleration:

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

*(Add `--delete-src-shards` if disk space is tight — it deletes each `6.75 GiB` source MoE shard immediately after verifying its repacked `.m2nvme` output.)*

#### 4. Run Generation (T2V / I2V / R2V)

**Exact 16-Step Dense (highest fidelity, ~10.7 min @ 540p 5s):**
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=src .venv/bin/python -m magi2_4090.pipeline.cli \
    --nvme-dir /mnt/ssd0/magi2_nvme \
    --ckpt-root /path/to/magi2_ckpt \
    --prompt "A red fox running across fresh snow at sunrise, crisp crunching footsteps in the cold morning air." \
    --resolution 540p --seconds 5 --fps 12.5 --steps 16 --seed 42 \
    --non-expert-ram-gb 24 \
    --output outputs/fox_dense.mp4
```

**Fast Mode (~5.5 min @ 540p 5s, ~2× faster with near-dense quality):**
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=src .venv/bin/python -m magi2_4090.pipeline.cli \
    --nvme-dir /mnt/ssd0/magi2_nvme \
    --ckpt-root /path/to/magi2_ckpt \
    --prompt-file path/to/prompt.txt \
    --image path/to/first_frame.jpg \
    --resolution 540p --seconds 5 --fps 12.5 --steps 16 --seed 42 \
    --non-expert-ram-gb 24 \
    --cache-mode s8_safe --attn-mode sol_conservative \
    --output outputs/clip_fast.mp4
```

**Key CLI flags** ([`cli.py`](src/magi2_4090/pipeline/cli.py)):
- `--image`: first-frame image for Image-to-Video (I2V).
- `--reference-groups`: JSON list of multimodal references (`image_path` / `video_path` / `audio_path`) for Reference-to-Video (R2V).
- `--resolution {480p,540p,720p}`, `--aspect-ratio {16:9,9:16,4:3,3:4,1:1,21:9}`, `--seconds`, `--fps {12.5,25.0}`.
- `--cache-mode {dense,s5,s8_safe,s8}` (`dense` = 16/16 steps, `s5` = 11/16, `s8_safe`/`s8` = 8/16).
- `--attn-mode {dense,sol_conservative,sol_fast}` (`dense` = cuDNN 9, `sol_*` = SM89 Triton block-sparse GQA).
- `--non-expert-ram-gb`: Host RAM budget for pinned BF16/FP32 non-experts (auto-sized if omitted; use `24` on 64 GB hosts, `6–8` on 32 GB hosts).

#### 5. Run Verification Tests
```bash
PYTHONPATH=src:. .venv/bin/python tests/test_parity.py
PYTHONPATH=src:. .venv/bin/python tests/test_repack_and_nonexperts.py
PYTHONPATH=src:. .venv/bin/python tests/test_phase4_accel.py
PYTHONPATH=src:. .venv/bin/python tests/test_hardening.py
```

---

## Codebase Breakdown (From Scratch vs. Adapted)

- **Written from scratch (~70% of codebase)**:
  - Native C `io_uring` / `pread` `O_DIRECT` engine & 3-stage async streamer: [`src/magi2_4090/io_engine/`](src/magi2_4090/io_engine/) (`_nvme_io.c`, `shard_format.py`, `streamer.py`, `non_experts.py`)
  - All SM89 Triton GPU kernels: [`src/magi2_4090/kernels/`](src/magi2_4090/kernels/) (`nvfp4.py`, `ops.py`, `moe_grouped.py`, `sparse_attn.py`)
  - Single-GPU streaming `Magi2Transformer`: [`src/magi2_4090/model/`](src/magi2_4090/model/) (`config.py`, `magi2.py`)
  - 3-stage runner, CLI, log-SNR step cache, and layer-streaming `Qwen3.5-27B` weight reader: `runner.py`, `cli.py`, `step_cache.py`, `text_encoder.py`
  - Repacker, downloader, parity test suites, and hardware microbenchmarks: [`tools/`](tools/), [`tests/`](tests/), [`benchmarks/`](benchmarks/)
- **Adapted from [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) (~30% of codebase)** to guarantee exact latent/prompt/media compatibility:
  - Video & audio VAEs (`turbo_vaed.py`, `vae2_2.py`, `ear_vae.py`), multimodal coordinate/sequence builder (`sequence.py`), reference media loaders (`references.py`), and the verbatim `Qwen3.5-27B` chat-template rules in `text_encoder.py`.

---

## Engineering Notes & Benchmarks

- [01 — Research Notes & Roofline Analysis](docs/01_research_notes.md)
- [02 — Engine Architecture & Phased Development Plan](docs/02_architecture_and_plan.md)
- [03 — Phase 0 Hardware Microbenchmarks (NVMe `io_uring`, PCIe H2D, SM89 NVFP4)](docs/03_phase0_benchmarks.md)
- [04 — Phase 1 Engine Implementation, Parity & 40-Layer Benchmarks](docs/04_phase1_results.md)
- [05 — Phase 2 GPU Kernel & Overlap Optimization Results](docs/05_phase2_results.md)
- [06 — Phase 3 & 4 Real-Weight End-to-End Verification & A/B Results](docs/06_phase3_4_real_results.md)

## License & Attribution

- Adapted model/VAE/pipeline components originate from [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) and its upstream third-party licenses (`TurboVAED`, `Wan2.2 VAE`, `EAR-VAE`).
- MAGI-2 model weights and derivatives (including [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4)) are governed by Sand AI's **MAGI Model Community License Agreement v1.0** (non-commercial use only without a separate commercial license).
