# 03 — Phase 0 Hardware Microbenchmark Results

*Measured on: 2026-12-29 | Host: AMD Ryzen 9 7900 (AM5, 12C/24T) + 61 GiB DDR5 + NVIDIA RTX 4090 24 GiB (SM89) + Samsung 990 PRO 4TB + SK hynix Platinum P41 2TB*
*Software: Ubuntu Linux `6.8.0-163-generic`, NVIDIA Driver `620.70.10`, PyTorch `2.11.0+cu128`, CUDA `12.8`, cuDNN `9.19.0`, Triton `3.6.0`*

---

## 1. Storage I/O (`benchmarks/bench_io.c`, `O_DIRECT`)

GPUDirect Storage (`gdscheck -p`) reports `NVMe: compat` (no native `nvidia_fs` P2P DMA kernel module), so our native Linux `io_uring` + `O_DIRECT` (with `pread` `O_DIRECT` fallback) streaming into `cudaHostAlloc` pinned memory is the optimal data path.

| Storage Mode | Method | Best Config | Measured Bandwidth | Page Cache Delta |
| --- | --- | --- | ---: | ---: |
| **Single Drive A** (Drive A, Samsung 990 PRO 4TB) | `io_uring O_DIRECT` | `4 MiB`, `QD=16` | **7.52 GB/s** | ~0 MiB |
| **Single Drive A** (Drive A, Samsung 990 PRO 4TB) | `pread O_DIRECT` | `4 MiB`, `8 thr` | **7.50 GB/s** | ~0 MiB |
| **Single Drive B** (Drive B, SK hynix P41 2TB) | `pread O_DIRECT` | `4 MiB`, `8 thr` | **7.31–7.38 GB/s** | ~0 MiB |
| **Dual NVMe Striped (A + B)** | `io_uring O_DIRECT` | `1 MiB`, `QD=16/32 per drv` | **14.66–14.69 GB/s** | ~0 MiB |
| **Dual NVMe Striped (A + B)** | `pread O_DIRECT` | `4 MiB`, `8+8 thr` | **14.73 GB/s** | ~0 MiB |

### Simultaneous Contention Test (`benchmarks/bench_overlap.py`)
Running Dual-NVMe `io_uring O_DIRECT` **at the exact same time** as continuous `453 MiB` pinned H2D transfers + RTX 4090 BF16 Tensor Core GEMMs:
- **Dual-NVMe read rate under GPU load**: **`14.69 GB/s`** (A=`7.51`, B=`7.38`) vs `14.66 GB/s` idle (**0% drop**).
- **GPU Pinned H2D rate under Dual-NVMe load**: **`26.84 GB/s`** vs `26.83 GB/s` baseline (**0% drop**).
- **Conclusion**: Zero PCIe root-complex or DDR5 memory contention on this AM5 platform. All three pipeline stages (Dual-NVMe -> Pinned RAM -> VRAM -> Compute) overlap at full wire speed.

---

## 2. RTX 4090 Compute & Memory (`benchmarks/bench_gpu.py`, `benchmarks/bench_nvfp4_fast.py`)

### 2.1 PCIe Gen4 x16 Pinned H2D
- `64 MiB` → `26.83 GB/s`
- `453 MiB` (1 full MoE head in NVFP4) → **`17.69 ms` (`26.85 GB/s`)**
- `7.25 GB` (1 full MoE layer in NVFP4) → **`270 ms`**

### 2.2 Attention (`GQA 64:8, D=128, BF16` via PyTorch 2.11 SDPA / cuDNN 9.19)

| Workload | Sequence `S` | Latency / Layer | Achieved TFLOPS | Peak Alloc VRAM |
| --- | ---: | ---: | ---: | ---: |
| 480p 5s @ 12.5 fps | 27,392 | **156.6 ms** | 157.0 TF | 0.96 GiB |
| 540p 5s @ 12.5 fps | 30,944 | **198.7 ms** | 157.9 TF | 1.08 GiB |
| 540p 10s @ 12.5 fps | 58,032 | **725.0 ms** | 152.2 TF | 2.02 GiB |
| 720p 5s @ 12.5 fps | 61,680 | **788.5 ms** | 158.1 TF | 2.14 GiB |
| 540p 10s @ 25.0 fps | 113,584 | **2,681.5 ms** | 157.7 TF | 3.94 GiB |

### 2.3 NVFP4 (`E2M1` + Block-16 `E4M3FN`) Unpack + `torch._grouped_mm`
Testing a coalesced (`tl.interleave`) Triton NVFP4 unpack kernel into a small reusable 32-expert (~134 MB) BF16 scratchpad followed by native PyTorch 2.11 `torch._grouped_mm`:
- **Bit-exactness vs LUT reference**: `max_diff = 0.0`
- **Coalesced Triton unpack bandwidth**: **`888.4 GB/s`** (**88%** of RTX 4090's 1,008 GB/s HBM peak)
  - 32 experts `W_gate_up` (`134.2 MB` BF16): **`0.194 ms`**
  - Full MoE head (256 experts, `gate_up + down`): **`2.32 ms`**
  - Full MoE layer (4,096 experts): **`37.2 ms`**
- **Combined Unpack + `torch._grouped_mm`** (32-expert batches):
  - `540p 5s @ 12.5 fps (M=967)`: **`98.1 TFLOPS`** effective → **`254.1 ms / layer`** (4,096 experts!)
  - `540p 10s @ 12.5 fps (M=1814)`: **`121.7 TFLOPS`** effective (96.5% of raw cuBLAS BF16!) → **`384.2 ms / layer`**

> **Architectural Win:** Unpacking 32 experts at a time via our `888 GB/s` Triton kernel into a ~200 MB reusable BF16 scratchpad and calling PyTorch 2.11's native `torch._grouped_mm` reaches **121.7 TFLOPS** (nearly full cuBLAS BF16 peak) with bit-exact NVFP4 decoding and zero custom Tensor Core assembly complexity!

---

## 3. Updated Measured Roofline: 1 SSD vs. 2 SSDs

Using `DAGroup-PKU/RBA-MAGI-2-NVFP4` (`6.75 GiB = 7.25 GB` per MoE layer; 36 MoE layers, with ~3 layers pinned in RAM/VRAM → 33 layers streamed from SSD per step):
- **1× SSD (`Samsung 990 PRO`, `7.52 GB/s`)**: **`964 ms / layer`** I/O floor
- **2× SSDs (`990 PRO + P41`, `14.69 GB/s`)**: **`494 ms / layer`** I/O floor

| Workload | Measured GPU Compute / MoE Layer *(Attn + MoE + Proj)* | 2× SSDs (Exact 16 Steps) | 1× SSD (Exact 16 Steps) | 1-SSD Penalty (Dense Attn) | 2× SSDs w/ Sol-Attn (16 Steps) | 1× SSD w/ Sol-Attn (16 Steps) | 1-SSD Penalty (Sol-Attn) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **480p 5s @ 12.5 fps** | `157 + 225 + 35 = 417 ms` | **~4.5 min** | **~8.5 min** | **1.89× slower** | **~4.4 min** | **~8.5 min** | **1.93× slower** |
| **540p 5s @ 12.5 fps** | `199 + 254 + 40 = 493 ms` | **~4.8 min** | **~8.8 min** | **1.83× slower** | **~4.6 min** | **~8.8 min** | **1.91× slower** |
| **540p 10s @ 12.5 fps** | `725 + 384 + 75 = 1,184 ms` | **~11.5 min** | **~11.5 min** | **0% (Compute-bound)** | **~6.5 min** | **~9.1 min** | **1.40× slower** |
| **720p 5s @ 12.5 fps** | `789 + 410 + 80 = 1,279 ms` | **~12.4 min** | **~12.4 min** | **0% (Compute-bound)** | **~7.1 min** | **~9.1 min** | **1.28× slower** |
| **540p 10s @ 25.0 fps** | `2,682 + 750 + 150 = 3,582 ms` | **~34.5 min** | **~34.5 min** | **0% (Compute-bound)** | **~15.0 min** | **~15.0 min** | **0% (Compute-bound)** |

*(Adding TeaCache to skip 4–6 smooth middle steps cuts both times by a further ~25–35%, e.g. **~3.0–3.5 min** for 540p 5s @ 12.5 fps on 2× SSDs!)*
