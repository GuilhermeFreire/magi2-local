"""Budget-aware non-expert weight loader & double-buffered GPU streamer for MAGI-2.

All 784 non-expert tensors of DAGroup-PKU/RBA-MAGI-2-NVFP4 total 34.81 GiB (exact BF16/FP32):
  - adapters (pre_adapter + post_adapter): ~0.04 GiB
  - 4 dense mm_layers (0, 1, 38, 39):      ~2.51 GB each (~10.04 GB total)
  - 36 MoE non-expert layers (2..37):      ~0.744 GB each (~26.80 GB total)

NonExpertRunner pins as many layers in host RAM as fit within `ram_budget_gib` (coordinated with
the NVMe streamer's pinned memory budget) and streams any remaining MoE layers asynchronously
into a 2-slot pinned host staging ring -> 2-slot GPU ring for true non-blocking PCIe DMA!
"""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Set

import torch
from safetensors import safe_open
from torch import nn

from magi2_4090.model.config import Magi2ModelConfig
from magi2_4090.model.magi2 import PostAdapter, PreAdapter, TransformerLayer


def _mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 16.0


def _load_layer_file(path: Path, prefix: str, pin: bool = True) -> Dict[str, torch.Tensor]:
    """Load all tensors from a per-layer safetensors file, stripping `prefix`, optionally pinned."""
    out: Dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            local = k[len(prefix) :] if k.startswith(prefix) else k
            t = f.get_tensor(k).contiguous()
            if pin:
                p = torch.empty_like(t, pin_memory=True)
                p.copy_(t)
                del t
                out[local] = p
            else:
                out[local] = t
    try:
        fd = os.open(str(path), os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError:
        pass
    return out


class NonExpertRunner:
    """Executes all 40 MAGI-2 layers using 1 dense GPU template + 2 double-buffered MoE GPU templates.

    VRAM footprint for ALL 40 layers' non-expert weights:
      - 1 dense template: ~2.34 GiB
      - 2 MoE templates:  ~1.39 GiB total (double-buffered async H2D overlapped with MoE compute)
    """

    def __init__(
        self,
        cfg: Magi2ModelConfig,
        non_experts_dir: str | Path,
        *,
        device: torch.device | str = "cuda",
        ram_budget_gib: Optional[float] = None,
        reserved_pinned_gib: float = 0.0,
    ) -> None:
        self.cfg = cfg
        self.ne_dir = Path(non_experts_dir)
        self.device = torch.device(device)
        self.moe_set: Set[int] = set(cfg.moe_config.moe_layers)

        # Auto-size safe pinned RAM budget accounting for AsyncHeadStreamer's pinned allocations
        avail = _mem_available_gib()
        safe_ceiling = max(0.0, min(36.0, avail * 0.60 - reserved_pinned_gib - 6.0))
        if ram_budget_gib is None:
            ram_budget_gib = max(0.0, min(36.0, avail * 0.50 - reserved_pinned_gib - 6.0))
        else:
            if ram_budget_gib < 0.0:
                raise ValueError(f"ram_budget_gib must be >= 0, got {ram_budget_gib}")
            if ram_budget_gib > safe_ceiling and ram_budget_gib > 0.0 and avail > 8.0:
                print(
                    f"[NonExpertRunner] Clamping requested {ram_budget_gib:.1f} GiB -> "
                    f"{safe_ceiling:.1f} GiB safe ceiling (MemAvailable={avail:.1f} GiB, "
                    f"streamer pinned={reserved_pinned_gib:.1f} GiB)"
                )
                ram_budget_gib = safe_ceiling
        self.ram_budget_gib = ram_budget_gib

        # Build meta templates for PreAdapter, PostAdapter, 1 Dense layer, and 1 MoE non-expert layer
        with torch.device("meta"):
            self.pre_adapter = PreAdapter(cfg)
            self.post_adapter = PostAdapter(cfg)
            self.dense_layer = TransformerLayer(cfg, layer_idx=0, allocate_bf16_experts=False)
            self.moe_layer = TransformerLayer(cfg, layer_idx=cfg.moe_config.moe_layers[0], allocate_bf16_experts=False)

        self.pre_adapter.to_empty(device="cpu")
        self.pre_adapter.rope.reset_buffers()
        self.post_adapter.to_empty(device="cpu")

        # Load adapters (~40 MB) with strict parameter verification
        adapters_path = self.ne_dir / "adapters.safetensors"
        with safe_open(str(adapters_path), framework="pt", device="cpu") as f:
            pre_sd = {k[len("pre_adapter.") :]: f.get_tensor(k) for k in f.keys() if k.startswith("pre_adapter.")}
            post_sd = {k[len("post_adapter.") :]: f.get_tensor(k) for k in f.keys() if k.startswith("post_adapter.")}
        self.pre_adapter.load_state_dict(pre_sd, strict=True)
        self.post_adapter.load_state_dict(post_sd, strict=True)

        # Allocate reusable GPU buffers for 1 dense layer and 2 double-buffered MoE layers
        self._dense_gpu: Dict[str, torch.Tensor] = self._alloc_template_gpu(self.dense_layer)
        self._moe_gpu_ring = [self._alloc_template_gpu(self.moe_layer) for _ in range(2)]
        self._dense_expected_keys = set(self._dense_gpu.keys())
        self._moe_expected_keys = set(self._moe_gpu_ring[0].keys())

        self._h2d_stream = torch.cuda.Stream(device=self.device)
        self._moe_h2d_events = [torch.cuda.Event(), torch.cuda.Event()]
        self._moe_comp_events = [torch.cuda.Event(), torch.cuda.Event()]

        # Pin as many layers in host RAM as fit within ram_budget_gib (prioritizing dense layers first!)
        self._ram_layers: Dict[int, Dict[str, torch.Tensor]] = {}
        budget_bytes = int(ram_budget_gib * (1024**3))
        used_bytes = 0
        priority_order = [i for i in range(cfg.num_layers) if i not in self.moe_set] + list(cfg.moe_config.moe_layers)
        for layer_idx in priority_order:
            fpath = self.ne_dir / f"layer_{layer_idx:02d}.safetensors"
            fsize = fpath.stat().st_size
            if used_bytes + fsize <= budget_bytes:
                prefix = f"block.layers.{layer_idx}."
                self._ram_layers[layer_idx] = _load_layer_file(fpath, prefix, pin=True)
                used_bytes += fsize

        # Allocate 2-slot pinned host staging ring ONLY if any MoE layers stream from SSD (~1.39 GiB total),
        # so SSD-streamed MoE non-experts perform true asynchronous PCIe DMA with zero CPU stall!
        has_ssd_moe = any(L not in self._ram_layers for L in self.moe_set)
        self._moe_pinned_staging: Optional[list[Dict[str, torch.Tensor]]] = (
            [self._alloc_template_pinned(self.moe_layer) for _ in range(2)] if has_ssd_moe else None
        )

        # Background SSD reader thread for any non-expert layers not pinned in RAM
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._inflight_ssd: Dict[int, Future[Dict[str, torch.Tensor]]] = {}
        print(
            f"[NonExpertRunner] Pinned {len(self._ram_layers)}/{cfg.num_layers} layers in RAM "
            f"({used_bytes / (1024**3):.2f} GiB / {ram_budget_gib:.1f} GiB budget); "
            f"{cfg.num_layers - len(self._ram_layers)} layers stream asynchronously from SSD."
        )

    def _alloc_template_gpu(self, mod: nn.Module) -> Dict[str, torch.Tensor]:
        gpu: Dict[str, torch.Tensor] = {}
        for name, t in [*mod.named_parameters(), *mod.named_buffers()]:
            if t is not None:
                gpu[name] = torch.empty(t.shape, dtype=t.dtype, device=self.device)
        return gpu

    @staticmethod
    def _alloc_template_pinned(mod: nn.Module) -> Dict[str, torch.Tensor]:
        pinned: Dict[str, torch.Tensor] = {}
        for name, t in [*mod.named_parameters(), *mod.named_buffers()]:
            if t is not None:
                pinned[name] = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        return pinned

    @staticmethod
    def _bind(mod: nn.Module, tensors: Dict[str, torch.Tensor]) -> None:
        param_names = set(name for name, _ in mod.named_parameters())
        for name, t in tensors.items():
            parent_name, _, attr = name.rpartition(".")
            parent = mod.get_submodule(parent_name) if parent_name else mod
            if name in param_names:
                setattr(parent, attr, nn.Parameter(t, requires_grad=False))
            else:
                parent.register_buffer(attr, t)

    def prefetch_layer_ssd(self, layer_idx: int) -> None:
        if layer_idx in self._ram_layers or layer_idx in self._inflight_ssd:
            return
        fpath = self.ne_dir / f"layer_{layer_idx:02d}.safetensors"
        prefix = f"block.layers.{layer_idx}."
        self._inflight_ssd[layer_idx] = self._pool.submit(_load_layer_file, fpath, prefix, False)

    def _get_host_layer(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        if layer_idx in self._ram_layers:
            return self._ram_layers[layer_idx]
        if layer_idx not in self._inflight_ssd:
            self.prefetch_layer_ssd(layer_idx)
        return self._inflight_ssd.pop(layer_idx).result()

    def begin_moe_h2d(self, layer_idx: int, slot: int) -> None:
        host = self._get_host_layer(layer_idx)
        if set(host.keys()) != self._moe_expected_keys:
            missing = sorted(self._moe_expected_keys - set(host.keys()))
            extra = sorted(set(host.keys()) - self._moe_expected_keys)
            raise KeyError(f"MoE layer {layer_idx} non-expert key mismatch: missing={missing}, extra={extra}")

        if layer_idx in self._ram_layers:
            src_host = host
        else:
            assert self._moe_pinned_staging is not None
            # Wait for previous H2D from this staging slot before refilling it
            self._moe_h2d_events[slot].synchronize()
            staged = self._moe_pinned_staging[slot]
            for name, h in host.items():
                staged[name].copy_(h)
            src_host = staged

        gpu = self._moe_gpu_ring[slot]
        with torch.cuda.stream(self._h2d_stream):
            self._h2d_stream.wait_event(self._moe_comp_events[slot])
            for name, h in src_host.items():
                gpu[name].copy_(h, non_blocking=True)
            self._moe_h2d_events[slot].record(self._h2d_stream)

    def bind_moe_layer(self, layer_idx: int, slot: int) -> TransformerLayer:
        torch.cuda.current_stream(self.device).wait_event(self._moe_h2d_events[slot])
        self._bind(self.moe_layer, self._moe_gpu_ring[slot])
        self.moe_layer.layer_idx = layer_idx
        self.moe_layer.mlp.moe_mlp.layer_idx = layer_idx
        return self.moe_layer

    def release_moe_slot(self, slot: int) -> None:
        self._moe_comp_events[slot].record(torch.cuda.current_stream(self.device))

    def load_dense_layer(self, layer_idx: int) -> TransformerLayer:
        host = self._get_host_layer(layer_idx)
        if set(host.keys()) != self._dense_expected_keys:
            missing = sorted(self._dense_expected_keys - set(host.keys()))
            extra = sorted(set(host.keys()) - self._dense_expected_keys)
            raise KeyError(f"Dense layer {layer_idx} key mismatch: missing={missing}, extra={extra}")

        cur = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self._h2d_stream):
            # Do not overwrite _dense_gpu while the previous dense layer is still executing on `cur`!
            self._h2d_stream.wait_stream(cur)
            for name, h in host.items():
                self._dense_gpu[name].copy_(h, non_blocking=True)
        cur.wait_stream(self._h2d_stream)
        if layer_idx not in self._ram_layers:
            self._h2d_stream.synchronize()
        self._bind(self.dense_layer, self._dense_gpu)
        self.dense_layer.layer_idx = layer_idx
        return self.dense_layer

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._inflight_ssd.clear()
        self._ram_layers.clear()
        self._dense_gpu.clear()
        self._moe_gpu_ring.clear()
        if self._moe_pinned_staging is not None:
            self._moe_pinned_staging.clear()
            self._moe_pinned_staging = None
