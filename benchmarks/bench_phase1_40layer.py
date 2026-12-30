#!/usr/bin/env python3
"""Full-scale 40-layer (482B) synthetic MAGI-2 RTX 4090 streaming benchmark.

Exercises the EXACT real MAGI-2 architecture (40 layers, hidden=6144, 64:8 GQA + sinks,
4-stream mHC, 36 MoE layers x 16 heads x 256 NVFP4 experts = 432 MiB/head = 243 GiB total)
with real O_DIRECT io_uring reads from 1 or 2 NVMe drives -> pinned RAM ring -> PCIe H2D ->
VRAM ring -> coalesced Triton NVFP4 unpack -> torch._grouped_mm + cuDNN 9 SDPA.

Uses 6.75 GiB of temporary O_DIRECT shard files (re-mapped across all 36 MoE layers, with
zero OS page-cache caching thanks to O_DIRECT) and deletes them on exit.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch

from magi2_local.io_engine.shard_format import (
    DN_Q_BYTES,
    DN_S_BYTES,
    GU_Q_BYTES,
    GU_S_BYTES,
    HEAD_BYTES_NVFP4,
    HeadLocation,
    NVMeStoreManifest,
)
from magi2_local.io_engine.streamer import AsyncHeadStreamer
from magi2_local.kernels.moe_grouped import MoEScratchpad
from magi2_local.model.config import Magi2ModelConfig
from magi2_local.model.magi2 import ForwardContext, Magi2Transformer, TransformerLayer


WORKLOADS = {
    "480p_5s_12.5": (27392, 27000, 224, 168),   # S, V, A, L
    "540p_5s_12.5": (30944, 30464, 224, 256),
    "540p_10s_12.5": (58032, 57344, 431, 257),
    "720p_5s_12.5": (61680, 61200, 224, 256),
}


def get_mem_cached_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("Cached:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def create_valid_nvfp4_head_file(path: Path, num_heads: int) -> None:
    """Create a num_heads x 432 MiB file containing valid finite NVFP4 weights/scales using O_DIRECT."""
    # Build one 432 MiB head in memory (valid E2M1 nibbles + small FP8 scales so activations stay finite)
    head_u8 = torch.empty(HEAD_BYTES_NVFP4, dtype=torch.uint8)
    # Random E2M1 nibbles (0..255) for qweight, small constant FP8 scale (0.5 -> 0x30 in fp8_e4m3fn) for scales
    o0 = 0
    o1 = o0 + GU_Q_BYTES
    o2 = o1 + GU_S_BYTES
    o3 = o2 + DN_Q_BYTES
    o4 = o3 + DN_S_BYTES
    # Fill qweights with deterministic small E2M1 pattern (0x19 = +0.5, -0.5) for fast file generation
    head_u8[o0:o1].fill_(0x19)
    # Small FP8 E4M3FN scale = 1.0 -> divided by 1024.0 = ~0.001 (keeps 40-layer activations finite!)
    scale_byte = torch.tensor([1.0], dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    head_u8[o1:o2].fill_(scale_byte)
    head_u8[o2:o3].fill_(0x19)
    head_u8[o3:o4].fill_(scale_byte)

    raw = memoryview(head_u8.numpy())
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
    try:
        # Write in 16 MiB aligned chunks from a 4 KiB aligned pinned buffer
        aligned = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
        aligned_mv = memoryview(aligned.numpy())
        for _ in range(num_heads):
            for off in range(0, HEAD_BYTES_NVFP4, 16 * 1024 * 1024):
                aligned_mv[:] = raw[off : off + 16 * 1024 * 1024]
                os.write(fd, aligned_mv)
        os.fsync(fd)
    finally:
        os.close(fd)


class SharedNonExpertBenchModel:
    """Runs the exact 40-layer Magi2Transformer forward with real per-layer H2D of non-experts,
    sharing 1 pinned dense template + 1 pinned MoE-non-expert template in host RAM so we don't
    need 35 GiB host RAM allocated for dummy weights while transferring the exact 34.81 GiB/step.
    """

    def __init__(self, cfg: Magi2ModelConfig, device: torch.device, e_batch: int = 32) -> None:
        self.cfg = cfg
        self.device = device
        # Build 1 real dense layer (idx 0, mm_layers=3 -> 2.51 GB) and 1 real MoE non-expert layer (idx 2 -> 0.744 GB)
        self.dense_layer = TransformerLayer(cfg, layer_idx=0, allocate_bf16_experts=False)
        self.moe_layer = TransformerLayer(cfg, layer_idx=2, allocate_bf16_experts=False)
        for mod in (self.dense_layer, self.moe_layer):
            for p in mod.parameters():
                if p.dtype in (torch.bfloat16, torch.float32):
                    p.data.normal_(0.0, 0.01)
            for name, b in mod.named_buffers():
                b.data.zero_()

        # Pin both templates in host RAM (zero-D2H offloading)
        self._dense_host = self._pin_module(self.dense_layer)
        self._moe_host = self._pin_module(self.moe_layer)

        # Double-buffered GPU MoE non-expert copies so next layer's H2D overlaps with current layer compute!
        self._dense_gpu = {k: torch.empty_like(v, device=device) for k, v in self._dense_host.items()}
        self._moe_gpu_ring = [
            {k: torch.empty_like(v, device=device) for k, v in self._moe_host.items()} for _ in range(2)
        ]
        self._moe_h2d_events = [torch.cuda.Event(), torch.cuda.Event()]
        self._moe_comp_events = [torch.cuda.Event(), torch.cuda.Event()]
        self._non_expert_stream = torch.cuda.Stream(device=device)

        moe = cfg.moe_config
        self.scratch = MoEScratchpad(
            e_batch=e_batch,
            d_head=(moe.split_merge_intermediate_size or cfg.hidden_size) // moe.num_heads,
            d_expert=moe.expert_intermediate_size,
            device=device,
        )

    @staticmethod
    def _pin_module(mod: torch.nn.Module) -> Dict[str, torch.Tensor]:
        host = {}
        for name, t in [*mod.named_parameters(), *mod.named_buffers()]:
            if t is not None:
                p = t.detach().cpu().contiguous().pin_memory()
                t.data = p
                host[name] = p
        return host

    def _stage_to_gpu(self, mod: torch.nn.Module, host: Dict[str, torch.Tensor], gpu: Dict[str, torch.Tensor]) -> None:
        with torch.cuda.stream(self._non_expert_stream):
            for name, h in host.items():
                gpu[name].copy_(h, non_blocking=True)
        torch.cuda.current_stream(self.device).wait_stream(self._non_expert_stream)
        for name, t in [*mod.named_parameters(), *mod.named_buffers()]:
            if name in gpu:
                t.data = gpu[name]

    def _begin_moe_non_expert_h2d(self, slot: int) -> None:
        with torch.cuda.stream(self._non_expert_stream):
            self._non_expert_stream.wait_event(self._moe_comp_events[slot])
            for name, h in self._moe_host.items():
                self._moe_gpu_ring[slot][name].copy_(h, non_blocking=True)
            self._moe_h2d_events[slot].record(self._non_expert_stream)

    def _bind_module_gpu(self, mod: torch.nn.Module, gpu: Dict[str, torch.Tensor]) -> None:
        for name, t in [*mod.named_parameters(), *mod.named_buffers()]:
            if name in gpu:
                t.data = gpu[name]

    @torch.no_grad()
    def run_step(
        self,
        hidden: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        streamer: AsyncHeadStreamer,
        nvme_lookahead: int = 12,
        detailed_profile: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        moe_layers = list(self.cfg.moe_config.moe_layers)
        moe_set = set(moe_layers)
        num_heads = self.cfg.moe_config.num_heads
        schedule = [(L, h) for L in moe_layers for h in range(num_heads)]
        schedule_cursor = [0]

        # Prime NVMe prefetch ring before Layer 0!
        for i in range(min(nvme_lookahead, len(schedule))):
            streamer.prefetch_nvme(*schedule[i])

        profile: Dict[str, float] = {"non_expert_h2d_s": 0.0, "attn_s": 0.0, "moe_s": 0.0, "dense_mlp_s": 0.0}
        torch.cuda.synchronize()
        t_step0 = time.perf_counter()

        # Pre-stage first MoE layer's non-expert weights while Dense Layer 0/1 run!
        moe_slot = 0
        self._begin_moe_non_expert_h2d(moe_slot)

        for layer_idx in range(self.cfg.num_layers):
            is_moe = layer_idx in moe_set
            mod = self.moe_layer if is_moe else self.dense_layer
            mod.layer_idx = layer_idx
            if is_moe:
                mod.mlp.moe_mlp.layer_idx = layer_idx
                t_h = time.perf_counter() if detailed_profile else 0.0
                torch.cuda.current_stream(self.device).wait_event(self._moe_h2d_events[moe_slot])
                self._bind_module_gpu(mod, self._moe_gpu_ring[moe_slot])
                if detailed_profile:
                    torch.cuda.synchronize()
                    profile["non_expert_h2d_s"] += time.perf_counter() - t_h
                # Overlap NEXT MoE layer's non-expert H2D with this layer's compute!
                next_slot = moe_slot ^ 1
                if (layer_idx + 1) in moe_set:
                    self._begin_moe_non_expert_h2d(next_slot)
            else:
                t_h = time.perf_counter() if detailed_profile else 0.0
                self._stage_to_gpu(mod, self._dense_host, self._dense_gpu)
                if detailed_profile:
                    torch.cuda.synchronize()
                    profile["non_expert_h2d_s"] += time.perf_counter() - t_h

            hidden = mod(
                hidden,
                rope,
                ctx,
                streamer=streamer if is_moe else None,
                scratch=self.scratch if is_moe else None,
                schedule=schedule if is_moe else None,
                schedule_cursor=schedule_cursor if is_moe else None,
                nvme_lookahead=nvme_lookahead,
                profile=profile if detailed_profile else None,
            )

            if is_moe:
                self._moe_comp_events[moe_slot].record(torch.cuda.current_stream(self.device))
                moe_slot ^= 1

        torch.cuda.synchronize()
        profile["total_s"] = time.perf_counter() - t_step0
        return hidden, profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=list(WORKLOADS.keys()), default="540p_5s_12.5")
    parser.add_argument("--drives", type=int, choices=[1, 2], default=2)
    parser.add_argument("--drive0", type=str, default=".")
    parser.add_argument("--drive1", type=str, default=".")
    parser.add_argument("--ram-cache-layers", type=int, default=0, help="Number of MoE layers to cache in pinned RAM (e.g., 2 or 3)")
    parser.add_argument("--vram-cache-layers", type=int, default=0, help="Number of MoE layers to cache in VRAM (e.g., 1)")
    parser.add_argument("--steps", type=int, default=1, help="Number of 40-layer denoising steps to run")
    parser.add_argument("--e-batch", type=int, default=32)
    parser.add_argument("--nvme-lookahead", type=int, default=12)
    parser.add_argument("--detailed-profile", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    cfg = Magi2ModelConfig()
    S, V, A, L_txt = WORKLOADS[args.workload]
    device = torch.device("cuda")

    drive_dirs = [args.drive0] if args.drives == 1 else [args.drive0, args.drive1]
    temp_files: List[Path] = []
    try:
        print(f"=== Phase 1 Full 40-Layer (482B) Synthetic Streaming Benchmark ===")
        print(f"Workload: {args.workload} (S={S}) | Drives: {args.drives} ({drive_dirs}) | RAM cache: {args.ram_cache_layers}L | VRAM cache: {args.vram_cache_layers}L")

        # Create real O_DIRECT synthetic NVFP4 shard files (total 6.75 GiB across 1 or 2 drives)
        heads_per_drive = 16 // args.drives
        for d_idx, d_dir in enumerate(drive_dirs):
            fpath = Path(d_dir) / f"tmp_m2_synth_40l_d{d_idx}.m2nvme"
            t0 = time.perf_counter()
            create_valid_nvfp4_head_file(fpath, heads_per_drive)
            print(f"  Created {fpath} ({heads_per_drive} heads = {heads_per_drive*432/1024:.2f} GiB) in {time.perf_counter()-t0:.2f}s")
            temp_files.append(fpath)

        # Map all 36 MoE layers x 16 heads to those real O_DIRECT files (zero page cache!)
        locs: Dict[Tuple[int, int], HeadLocation] = {}
        for layer_idx in cfg.moe_config.moe_layers:
            for head_idx in range(16):
                d = head_idx % args.drives
                slot_in_file = head_idx // args.drives
                locs[(layer_idx, head_idx)] = HeadLocation(
                    drive_idx=d,
                    file_path=str(temp_files[d]),
                    file_offset=slot_in_file * HEAD_BYTES_NVFP4,
                    nbytes=HEAD_BYTES_NVFP4,
                )
        manifest = NVMeStoreManifest(drive_dirs=drive_dirs, head_bytes=HEAD_BYTES_NVFP4, global_gain=1024.0, locations=locs)

        vram_layers: Set[int] = set(cfg.moe_config.moe_layers[: args.vram_cache_layers])
        ram_layers: Set[int] = set(
            cfg.moe_config.moe_layers[args.vram_cache_layers : args.vram_cache_layers + args.ram_cache_layers]
        )

        streamer = AsyncHeadStreamer(
            manifest,
            device=device,
            pinned_ring_slots=max(8, args.nvme_lookahead + 2),
            vram_ring_slots=3,
            ram_cache_layers=ram_layers,
            vram_cache_layers=vram_layers,
            qd_per_drive=32,
            prefer_uring=True,
        )
        print(f"  NVMe backend: {'io_uring O_DIRECT' if streamer.io.using_uring else 'pread O_DIRECT (8 thr/drv)'}")

        model = SharedNonExpertBenchModel(cfg, device=device, e_batch=args.e_batch)

        # Prepare synthetic inputs on GPU
        modality = torch.cat([
            torch.zeros(V, dtype=torch.long),
            torch.ones(A, dtype=torch.long),
            torch.full((L_txt,), 2, dtype=torch.long),
        ]).to(device)
        ctx = ForwardContext(modality, valid=S)
        rope = torch.randn(S, cfg.head_dim, dtype=torch.float32, device=device).sin()
        hidden_init = torch.randn(S, cfg.mhc_config.num_stream * cfg.hidden_size, dtype=torch.bfloat16, device=device) * 0.1

        cached_before = get_mem_cached_gib()
        for step in range(args.steps):
            streamer.reset_stats()
            torch.cuda.reset_peak_memory_stats()
            out, prof = model.run_step(
                hidden_init.clone(),
                rope,
                ctx,
                streamer=streamer,
                nvme_lookahead=args.nvme_lookahead,
                detailed_profile=args.detailed_profile,
            )
            finite = bool(torch.isfinite(out).all().item())
            peak_alloc = torch.cuda.max_memory_allocated() / (1024**3)
            peak_res = torch.cuda.max_memory_reserved() / (1024**3)
            nvme_gb = streamer.stats.nvme_bytes / 1e9
            eff_gbs = nvme_gb / prof["total_s"]
            proj_16_min = (prof["total_s"] * 16) / 60.0
            print(
                f"\n--- Step {step+1}/{args.steps} ({args.workload}, {args.drives}x NVMe) ---\n"
                f"  Total step time : {prof['total_s']:.2f} s  ->  16-step projected = {proj_16_min:.2f} min\n"
                f"  Breakdown       : Attn={prof['attn_s']:.2f}s | MoE(incl NVMe/H2D wait)={prof['moe_s']:.2f}s | DenseMLP={prof['dense_mlp_s']:.2f}s | NonExpH2D={prof['non_expert_h2d_s']:.2f}s\n"
                f"  Streamer stats  : NVMe={nvme_gb:.1f} GB ({eff_gbs:.2f} GB/s eff), nvme_wait={streamer.stats.nvme_wait_s:.2f}s, ram_hits={streamer.stats.ram_hits}, vram_hits={streamer.stats.vram_hits}\n"
                f"  VRAM peak       : alloc={peak_alloc:.2f} GiB | reserved={peak_res:.2f} GiB | finite={finite}"
            )
            assert finite, "Non-finite output detected!"

        cached_after = get_mem_cached_gib()
        print(f"\nLinux Page Cache delta across run: {(cached_after - cached_before)*1024:+.1f} MiB")
        streamer.close()
    finally:
        for fpath in temp_files:
            if fpath.exists():
                fpath.unlink()


if __name__ == "__main__":
    main()
