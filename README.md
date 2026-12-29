# MAGI-2 Local RTX 4090 Inference Engine

A custom, high-throughput single-GPU inference engine for **Sand AI's MAGI-2** (482B total / 27B active Multi-Head Latent MoE joint audio-video diffusion transformer) running end-to-end on a single **NVIDIA RTX 4090 (24 GiB VRAM)** with **64 GB system RAM** and **1 or 2 PCIe Gen4 NVMe SSDs**.

## Verified Real-Weight Performance (RTX 4090, 2× NVMe `io_uring O_DIRECT`)

Tested end-to-end on SandAI's `sample_000` I2V (`896×512` 540p, 5s @ 12.5 fps, 65 frames + 44.1 kHz stereo audio, `S = 32,583` tokens, exact BF16 `Qwen/Qwen3.5-27B` + `DAGroup-PKU/RBA-MAGI-2-NVFP4` + `MAGI-2-TurboVAED` + `EAR-VAE`):

| Mode | Stage 1 (Qwen3.5 + VAE) | Stage 2 (482B DiT) | Stage 3 (VAEs + Mux) | Total Time | NVMe Wait | Peak VRAM | Quality vs Exact Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Exact Dense** (`--cache-mode dense --attn-mode dense`) | `28.3 s` | `10.16 min` (16/16 steps) | `5.0 s` | **`10.73 min`** | **`0.00 s`** (`4.17 TB`) | **`11.65 GiB`** | Reference (100% dense) |
| **Phase 4 Fast** (`--cache-mode s8_safe --attn-mode sol_conservative`) | `28.7 s` | **`4.98 min`** (8/16 steps) | `4.8 s` | **`5.55 min`** (`1.93×`) | **`0.01 s`** (`2.09 TB`) | **`11.66 GiB`** | `23.19 dB` video PSNR, `0.9617` audio spectral cos |

## Architecture Highlights

1. **Exact BF16 Non-Experts + NVFP4 MoE (`DAGroup-PKU/RBA-MAGI-2-NVFP4`)**: Keeps all 784 sensitive tensors (`split_linear`, `Attention`, `mHC`, `shared_expert`, routers, dense layers `[0, 1, 38, 39]`) in exact BF16/FP32 and streams only the 36 routed MoE expert layers (`243.0 GiB`) in NVFP4.
2. **Configurable 1-SSD or 2-SSD `io_uring O_DIRECT` Streamer** ([_nvme_io.c](src/magi2_4090/io_engine/_nvme_io.c), [streamer.py](src/magi2_4090/io_engine/streamer.py)): Streams 4 KiB-aligned, CuTe-unswizzled 432 MiB MoE heads at **14.69 GB/s** (2× NVMe) directly into CUDA pinned ring buffers with **zero OS page-cache bloat** and **0.00s NVMe wait**.
3. **SM89 Triton Kernels + Native `torch._grouped_mm`**:
   - `888.4 GB/s` coalesced NVFP4→BF16 unpack ([nvfp4.py](src/magi2_4090/kernels/nvfp4.py)) + `125 TFLOPS` `torch._grouped_mm` + deterministic zero-atomic `moe_gather_reduce` ([moe_grouped.py](src/magi2_4090/kernels/moe_grouped.py)).
   - Fused QK-Norm+RoPE, `swiglu7`, 4-stream Sinkhorn `mHC`, and cuDNN 9 `64:8` GQA attention with exact LSE sinks ([ops.py](src/magi2_4090/kernels/ops.py)).
   - Opt-in SM89 Triton **Sol-Attn** ([sparse_attn.py](src/magi2_4090/kernels/sparse_attn.py)): `0.94×` cuDNN 9 at 100% density, `2.15×–2.45×` faster at 720p while keeping audio/text/reference tokens 100% dense.
   - Opt-in **Log-SNR Step Caching** ([step_cache.py](src/magi2_4090/pipeline/step_cache.py)): `s5` (11/16 steps), `s8_safe`, and `s8` (8/16 steps) with `< 50 MiB` VRAM overhead.
4. **Strict 3-Stage Lifecycle + Streaming Exact BF16 `Qwen3.5-27B`** ([text_encoder.py](src/magi2_4090/pipeline/text_encoder.py)): Encodes prompts and multimodal references in exact BF16 using only **`2.37 GiB` VRAM** and **`3.64 GiB` Host RSS**, then frees to `0 MiB` before denoising.

## Quick Start

### 1. Download Checkpoints
```bash
.venv/bin/python tools/download_ckpts.py --ckpt-root /path/to/magi2_ckpt --components all
```

### 2. Repack to 2-SSD (or omit `--drive1` for 1-SSD)
```bash
PYTHONPATH=src .venv/bin/python tools/repack_nvme.py \
    --src /path/to/magi2_ckpt/RBA-MAGI-2-NVFP4 \
    --drive0 /mnt/ssd0/magi2_nvme \
    --drive1 /path/to/ssd1/magi2_nvme
```

### 3. Generate Audio+Video

**Exact 16-step dense (highest fidelity, ~10.7 min at 540p 5s):**
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=src .venv/bin/python -m magi2_4090.pipeline.cli \
    --nvme-dir /mnt/ssd0/magi2_nvme \
    --ckpt-root /path/to/magi2_ckpt \
    --prompt-file path/to/prompt.txt \
    --image path/to/first_frame.jpg \
    --resolution 540p --seconds 5 --fps 12.5 --steps 16 --seed 42 \
    --non-expert-ram-gb 24 \
    --output outputs/out_dense.mp4
```

**Fast mode (~5.5 min at 540p 5s, 2× faster):**
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=src .venv/bin/python -m magi2_4090.pipeline.cli \
    --nvme-dir /mnt/ssd0/magi2_nvme \
    --ckpt-root /path/to/magi2_ckpt \
    --prompt "A red fox running across fresh snow at sunrise, crisp crunching footsteps in the cold morning air." \
    --resolution 540p --seconds 5 --fps 12.5 --steps 16 --seed 42 \
    --non-expert-ram-gb 24 \
    --cache-mode s8_safe --attn-mode sol_conservative \
    --output outputs/out_fast.mp4
```

## Running Tests
```bash
PYTHONPATH=src:. .venv/bin/python tests/test_parity.py
PYTHONPATH=src:. .venv/bin/python tests/test_repack_and_nonexperts.py
PYTHONPATH=src:. .venv/bin/python tests/test_phase4_accel.py
```

## Documentation

- [Research Notes & Roofline Analysis](docs/01_research_notes.md)
- [Engine Architecture & Phased Development Plan](docs/02_architecture_and_plan.md)
- [Phase 0 Hardware Microbenchmarks](docs/03_phase0_benchmarks.md)
- [Phase 1 Engine Implementation, Parity & 40-Layer Benchmarks](docs/04_phase1_results.md)
- [Phase 2 GPU Kernel & Overlap Optimization Results](docs/05_phase2_results.md)
- [Phase 3 & 4 Real-Weight End-to-End Verification & A/B Results](docs/06_phase3_4_real_results.md)

## License Note

MAGI-2 weights and derivatives are subject to Sand AI's **MAGI Model Community License Agreement v1.0** (non-commercial use only without a separate commercial license).
