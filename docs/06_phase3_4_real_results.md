# Phase 3 & Phase 4: Real-Weight End-to-End Verification & A/B Results

## Summary

Full **482B-parameter MAGI-2** joint audio+video generation is running end-to-end on a single **NVIDIA RTX 4090 (24 GiB VRAM)** + **61 GiB DDR5 RAM** + **Dual PCIe Gen4 NVMe (`io_uring O_DIRECT`)**, with **exact BF16 `Qwen/Qwen3.5-27B`** text/reference encoding, **exact BF16/FP32 non-expert DiT weights**, **`DAGroup-PKU/RBA-MAGI-2-NVFP4`** routed MoE weights, **`MAGI-2-TurboVAED`**, **`Wan2.2_VAE`**, and **`EAR-VAE`** 44.1 kHz stereo audio.

## Real Checkpoints & Repacked 2-SSD Store

| Component | Checkpoint | Disk Size | Peak VRAM | Peak Host RSS | Time |
| --- | --- | ---: | ---: | ---: | ---: |
| Text / Multimodal Ref Encoder | `Qwen/Qwen3.5-27B` (exact BF16, layer-streamed) | 55.6 GB | **2.37 GiB** | **3.64 GiB** | `22–26 s` |
| First-Frame / Ref Video Encoder | `Wan-AI/Wan2.2-TI2V-5B` (`Wan2.2_VAE.pth`, FP32) | 2.8 GB | `< 3 GiB` | `< 4 GiB` | `1.7 s` |
| 482B DiT Non-Experts (784 tensors) | `RBA-MAGI-2-NVFP4` shard 1 (split into 41 files) | 34.8 GiB | `3.73 GiB` | `24.0 GiB` (budgeted) | overlapped |
| 482B DiT Routed MoE (36×16 heads) | `RBA-MAGI-2-NVFP4` shards 2..37 → `.m2nvme` (2-SSD) | 121.5 GiB × 2 | `1.27 GiB` ring | `6.05 GiB` ring | `0.00s` wait |
| Video Decoder | `sand-ai/MAGI-2-TurboVAED` (BF16) | 0.4 GB | `6.85 GiB` | `< 2 GiB` | `1.6 s` |
| Stereo Audio Decoder (44.1 kHz) | `earlab/EAR_VAE` (native PyTorch SDPA) | 0.6 GB | `< 1 GiB` | `< 2 GiB` | `0.9 s` |

- Repacking all 482B parameters (`34.8 GiB` non-expert split + `243.0 GiB` CuTe 32×4×4 GPU unswizzle + 4 KiB-aligned `O_DIRECT` write across 2 SSDs) took **`4.2 min`**.
- 1-SSD mode is equally supported by omitting `--drive1` during repacking (`tools/repack_nvme.py`).

## End-to-End Real MAGI-2 A/B Results (`sample_000` I2V, 540p `896×512`, 5s @ 12.5 fps, `S=32,583`, `seed=42`)

| Configuration | Stage 1 (Qwen3.5 + VAE) | Stage 2 (482B DiT) | Stage 3 (Video + Audio VAE) | Total Wall Time | Step Time (dense / sparse) | NVMe Wait / Step | Peak VRAM | Video PSNR vs Dense | Audio Spectral Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exact Dense (`dense` + `dense`)** | `28.3 s` | `10.16 min` (16/16 steps) | `5.0 s` | **`10.73 min`** | `36.2 s` / — | **`0.00 s`** (`4.17 TB` total) | **`11.65 GiB`** | Ref (`∞`) | Ref (`1.0000`) |
| **Phase 4 Fast (`s8_safe` + `sol_conservative`)** | `28.7 s` | **`4.98 min`** (8/16 steps) | `4.8 s` | **`5.55 min`** (`1.93×`) | `35.8 s` / **`30.8 s`** | **`0.01 s`** (`2.09 TB` total) | **`11.66 GiB`** | **`23.19 dB`** (`MAE 7.9/255`) | **`0.9617`** |

### SM89 Triton Sol-Attn Microbenchmark (`H_q=64, H_kv=8, D=128`, exact LSE + sinks)

| Workload | cuDNN 9 Dense | Sol-Attn `tau=-1000` (100% dense) | Sol-Attn `tau=2.0` (`sol_conservative`) | Sol-Attn `tau=1.0` (`sol_fast`) |
| --- | ---: | ---: | ---: | ---: |
| **540p (`S=30,944`)** | `205.4 ms` | `219.3 ms` (`0.94×`, `rel_l2=0.0003`) | **`103.5 ms` (`1.98×`, 45.9% dens)** | **`92.2 ms` (`2.23×`, 40.6% dens)** |
| **720p (`S=61,680`)** | `812.7 ms` | `863.9 ms` (`0.94×`, `rel_l2=0.0003`) | **`378.0 ms` (`2.15×`, 43.1% dens)** | **`331.5 ms` (`2.45×`, 37.3% dens)** |

- All audio, text, and reference token blocks are unconditionally protected as dense keys and dense queries (`rel_l2 = 0.00012` vs cuDNN 9 even at `tau = 0.0`).

## Bugs Caught & Fixed During Real-Weight Bring-Up

1. **`Qwen3_5VisionRotaryEmbedding` API change in `transformers==5.17.0`**: Updated `StreamingQwen35TextEncoder` to pass `config.vision_config` instead of `head_dim // 2`.
2. **`Qwen3.5-27B` `safetensors` mmap RSS spike (`48.43 GiB -> 3.64 GiB`)**: Closed each shard handle immediately after loading a layer and evicted completed shards with `posix_fadvise(POSIX_FADV_DONTNEED)`.
3. **`NonExpertRunner.load_dense_layer` cross-stream race condition**: Added `self._h2d_stream.wait_stream(cur)` before overwriting `_dense_gpu` so consecutive dense layers (`0 -> 1` and `38 -> 39`) never overwrite GPU weights mid-matmul. Verified via 1-step $x_0$-prediction decode, full 16-step render, and a dedicated regression test in `tests/test_repack_and_nonexperts.py`.
4. **VRAM headroom without static layer caching**: Running `--vram-cache-layers 0` keeps peak VRAM at **`11.65 GiB`** (less than half of the RTX 4090's 24 GiB) with `0.00s` NVMe wait, eliminating `expandable_segments` allocator pressure on desktop Linux systems.
