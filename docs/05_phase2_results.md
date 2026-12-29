# 05 — Phase 2 GPU Kernel & Overlap Optimization Results

*Date: 2026-12-29*

---

## 1. Atomic Commit Progression (Each Verified Bit-Exact / Parity-Passing)

| Commit | Change | Key Impact |
| --- | --- | --- |
| `e536936` *(Phase 1 baseline)* | Initial C `io_uring O_DIRECT` streamer + Triton NVFP4 unpack + cuDNN 9 GQA LSE + `torch._grouped_mm` | 540p warm: `30.45 s/step` (`8.12 min`), `nvme_wait=0.88 s`; 720p: `72.13 s/step` (`19.24 min`) |
| `f168e24` *(Phase 2.1)* | Fused Triton `qk_norm_rope_to_bhsd` + `v_perm_to_bhsd` + `sink_gate_perm` Attention kernels | Attention: `281.5 ms -> 248.2 ms/layer` (`-1.77 s/step` measured), `-2.6 GiB` peak VRAM at 540p |
| `44aadba` *(Phase 2.2)* | Deterministic zero-atomic Triton `moe_gather_reduce` (88× faster than FP32 `index_add_`), vectorized `swiglu7` (1.8× faster), FP32 `bmm` router (4.5× faster) | 1 MoE head: `62.7 ms -> 22.4 ms` (**2.8× faster**), 100% deterministic MoE reduction |
| `9adfc17` *(Phase 2.3)* | Batch all 16 heads' expert counts into 1 GPU→CPU sync per layer (`36` vs `576` syncs/step), `nvme_lookahead=12`, double-buffered non-expert H2D | Dropped `nvme_wait` to **`0.00 s`**, revealed H2D serialization when `start_h2d` ran after compute |
| `388830c` *(Phase 2.4)* | Non-blocking `pinned_free_events[cand].query()` in `prefetch_nvme` + restored pre-compute `start_h2d(h+1)` | **100% 3-stage hardware overlap (`nvme_wait=0.00 s`, `H2D_wait=0.00 s`, `NonExpH2D=0.00 s`)** |

---

## 2. Final Phase 2 Full 40-Layer (482B) Real-NVMe Benchmarks

Measured on RTX 4090 (24 GiB) + Ryzen 9 7900 + Dual PCIe Gen4 NVMe (`Samsung 990 PRO` + `SK hynix P41`, `io_uring O_DIRECT`), exact dense cuDNN 9 attention, all 40 layers, `finite=True`:

| Workload | Drives | Cache (`VRAM / RAM`) | Phase 1 Baseline | **Phase 2 Final (`388830c`)** | Projected 16 Steps | `nvme_wait` | Peak VRAM (`alloc / res`) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **540p 5s @ 12.5 fps** (`S=30,944`) | **2× NVMe** | `1L / 2L` *(Step 1 cold)* | `32.56 s` | **`29.59 s`** | `7.89 min` | **`0.00 s`** | `18.57 / 18.85 GiB` |
| **540p 5s @ 12.5 fps** (`S=30,944`) | **2× NVMe** | `1L / 2L` *(Step 2 warm)* | `30.45 s` | **`27.23 s`** | **`7.26 min`** | **`0.00 s`** | `19.57 / 19.79 GiB` |
| **720p 5s @ 12.5 fps** (`S=61,680`) | **2× NVMe** | `0L / 0L` | `72.13 s` | **`67.22 s`** | **`17.93 min`** | **`0.00 s`** | `18.40 / 19.30 GiB` |

### Why We Are Now at the Pure Dense-Compute Floor
At 540p 5s @ 12.5 fps (`S = 30,944`), the theoretical sum of isolated GPU kernels across all 40 layers is **`~27–28 s/step`**:
- `40 × Attention` (cuDNN 9 SDPA @ 158 TFLOPS + `qkv`/`proj` cuBLAS): **`~10.5–11.2 s`**
- `36 × 16 MoE heads` (Triton 888 GB/s NVFP4 unpack + `torch._grouped_mm` @ 125 TFLOPS + `0.37 ms` gather-reduce): **`~12.9 s`**
- `36 × MoE non-routed` (`split`/`merge`/`shared`/`mod_spec`/`route`/`mHC`) + `4 × DenseMLP`: **`~4.2 s`**

Our full end-to-end 40-layer step — **including streaming `239.2 GB` from Dual-NVMe and `274 GB` over PCIe Gen4 x16** — runs in **`27.23 s`**, meaning **NVMe and PCIe overhead are 100% hidden (`0.00 s` wait)**. Any further speedup beyond `7.26 min` (540p) / `17.93 min` (720p) comes from algorithmic compute reduction in Phase 4 (**SM89 Sol-Attn** + **TeaCache / log-SNR step caching**).
