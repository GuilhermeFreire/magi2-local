#!/usr/bin/env python3
"""Repack DAGroup-PKU/RBA-MAGI-2-NVFP4 (37 safetensors shards, 277.81 GiB) into our
4 KiB-aligned, CuTe-unswizzled, 1-SSD or 2-SSD head-striped .m2nvme layout.

Also splits model-00001-of-00037.safetensors (34.81 GiB exact BF16/FP32 non-experts) into
per-layer safetensors files under <drive0>/non_experts/ so we can either pin them in RAM
up to a safe memory budget OR stream them layer-by-layer with zero 35 GiB RAM spike!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from magi2_4090.io_engine.shard_format import (
    D_EXPERT,
    D_HEAD,
    DN_Q_BYTES,
    DN_S_BYTES,
    EXPERTS_PER_HEAD,
    GU_Q_BYTES,
    GU_S_BYTES,
    HEAD_BYTES_NVFP4,
    NUM_MOE_HEADS,
    NVMeStoreManifest,
)
from magi2_4090.kernels.nvfp4 import unswizzle_cute_scales


def write_odirect_aligned(path: Path, buffers: List[torch.Tensor]) -> None:
    """Write a list of contiguous uint8 tensors (total size multiple of 4096) via O_DIRECT."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
    try:
        chunk_bytes = 16 * 1024 * 1024
        aligned = torch.empty(chunk_bytes, dtype=torch.uint8, pin_memory=True)
        aligned_mv = memoryview(aligned.numpy())
        for buf in buffers:
            flat = buf.contiguous().view(torch.uint8).view(-1)
            n = flat.numel()
            assert n % 4096 == 0, f"Buffer size {n} not 4 KiB aligned"
            src_mv = memoryview(flat.numpy())
            off = 0
            while off < n:
                take = min(chunk_bytes, n - off)
                if take == chunk_bytes:
                    aligned_mv[:] = src_mv[off : off + take]
                    os.write(fd, aligned_mv)
                else:
                    aligned_mv[:take] = src_mv[off : off + take]
                    os.write(fd, aligned_mv[:take])
                off += take
        os.fsync(fd)
    except Exception:
        os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    os.close(fd)
    tmp_path.rename(path)


def repack_non_experts(src_dir: Path, out_dir: Path, resume: bool = True) -> Path:
    """Split model-00001-of-00037.safetensors into per-layer files (pre/post + layer_00..layer_39)."""
    ne_dir = out_dir / "non_experts"
    ne_dir.mkdir(parents=True, exist_ok=True)
    done_marker = ne_dir / ".done"
    if resume and done_marker.exists():
        print(f"[repack] non_experts already split at {ne_dir}, skipping.")
        return ne_dir

    src_shard = src_dir / "model-00001-of-00037.safetensors"
    if not src_shard.is_file():
        raise FileNotFoundError(f"Missing {src_shard}")

    print(f"[repack] Splitting {src_shard.name} into per-layer non-expert files -> {ne_dir}")
    t0 = time.perf_counter()
    with safe_open(str(src_shard), framework="pt", device="cpu") as f:
        groups: Dict[str, List[str]] = defaultdict(list)
        for k in f.keys():
            if k.startswith("block.layers."):
                layer_idx = int(k.split(".")[2])
                groups[f"layer_{layer_idx:02d}"].append(k)
            else:
                groups["adapters"].append(k)

        for gname, keys in sorted(groups.items()):
            out_path = ne_dir / f"{gname}.safetensors"
            if resume and out_path.is_file() and out_path.stat().st_size > 0:
                continue
            tensors = {k: f.get_tensor(k) for k in keys}
            tmp_path = out_path.with_suffix(".safetensors.tmp")
            save_file(tensors, str(tmp_path))
            tmp_path.rename(out_path)
            del tensors

    done_marker.write_text("ok\n", encoding="utf-8")
    print(f"[repack] Split {len(groups)} non-expert groups in {time.perf_counter() - t0:.1f}s")
    return ne_dir


def repack_moe_layer(
    layer_idx: int,
    src_shard: Path,
    drive_dirs: List[Path],
    device: torch.device,
    resume: bool = True,
) -> None:
    """Unswizzle and split 1 MoE layer (8 x 2-head parts -> 16 x 432 MiB heads) across 1 or 2 drives."""
    num_drives = len(drive_dirs)
    heads_per_drive = NUM_MOE_HEADS // num_drives
    expected_bytes = heads_per_drive * HEAD_BYTES_NVFP4
    out_paths = [drive_dirs[d] / f"layer_{layer_idx:02d}_d{d}.m2nvme" for d in range(num_drives)]

    if resume and all(p.is_file() and p.stat().st_size == expected_bytes for p in out_paths):
        print(f"  [layer {layer_idx:02d}] already repacked ({expected_bytes / (1024**3):.2f} GiB/drv), skipping.")
        return

    t0 = time.perf_counter()
    # Accumulate 432 MiB head tensors per drive in exact head order (drive 0: 0,2,4..14; drive 1: 1,3,5..15)
    drive_buffers: List[List[torch.Tensor]] = [[] for _ in range(num_drives)]

    with safe_open(str(src_shard), framework="pt", device="cpu") as f:
        prefix = f"block.layers.{layer_idx}.mlp.moe_mlp"
        for p in range(8):
            gu_q = f.get_tensor(f"{prefix}.W_gate_up.part_{p}.qweight")          # [512, 4096, 256] uint8
            gu_s_sw = f.get_tensor(f"{prefix}.W_gate_up.part_{p}.scales_swizzled")  # [512, 131072] uint8
            dn_q = f.get_tensor(f"{prefix}.W_down.part_{p}.qweight")             # [512, 512, 1024] uint8
            dn_s_sw = f.get_tensor(f"{prefix}.W_down.part_{p}.scales_swizzled")     # [512, 65536] uint8

            # Unswizzle CuTe 32x4x4 scales on GPU (blazing fast) -> linear [512, N, K//16] fp8_e4m3fn
            gu_s = unswizzle_cute_scales(gu_s_sw.to(device), 2 * D_EXPERT, D_HEAD).view(torch.uint8).cpu()
            dn_s = unswizzle_cute_scales(dn_s_sw.to(device), D_HEAD, D_EXPERT).view(torch.uint8).cpu()
            del gu_s_sw, dn_s_sw

            # Split 512 experts into 2 heads of 256 experts each
            for sub in range(2):
                head_idx = 2 * p + sub
                e0, e1 = sub * EXPERTS_PER_HEAD, (sub + 1) * EXPERTS_PER_HEAD
                d = head_idx % num_drives
                q_gu_h = gu_q[e0:e1].contiguous()
                s_gu_h = gu_s[e0:e1].contiguous()
                q_dn_h = dn_q[e0:e1].contiguous()
                s_dn_h = dn_s[e0:e1].contiguous()
                assert q_gu_h.numel() == GU_Q_BYTES
                assert s_gu_h.numel() == GU_S_BYTES
                assert q_dn_h.numel() == DN_Q_BYTES
                assert s_dn_h.numel() == DN_S_BYTES
                drive_buffers[d].extend([q_gu_h, s_gu_h, q_dn_h, s_dn_h])

            del gu_q, gu_s, dn_q, dn_s

    for d in range(num_drives):
        write_odirect_aligned(out_paths[d], drive_buffers[d])
    drive_buffers.clear()

    # Evict source shard from OS page cache to keep 64 GB RAM clean during 243 GiB repacking!
    try:
        fd_src = os.open(str(src_shard), os.O_RDONLY)
        os.posix_fadvise(fd_src, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd_src)
    except OSError:
        pass

    dt = time.perf_counter() - t0
    print(f"  [layer {layer_idx:02d}] repacked 6.75 GiB -> {num_drives}x drive(s) in {dt:.2f}s ({7.25/dt:.2f} GB/s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Repack DAGroup-PKU/RBA-MAGI-2-NVFP4 into .m2nvme shards.")
    parser.add_argument("--src", type=str, required=True, help="Path to downloaded RBA-MAGI-2-NVFP4 directory")
    parser.add_argument("--drive0", type=str, required=True, help="Primary NVMe output dir (e.g. /mnt/ssd0/magi2_nvme)")
    parser.add_argument("--drive1", type=str, default=None, help="Optional second NVMe dir for 2-SSD striping")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing repacked files")
    parser.add_argument("--delete-src-shards", action="store_true", help="Delete each source MoE shard after repacking")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    src_dir = Path(args.src)
    drive_dirs = [Path(args.drive0)]
    if args.drive1:
        drive_dirs.append(Path(args.drive1))
    for d in drive_dirs:
        d.mkdir(parents=True, exist_ok=True)

    resume = not args.no_resume
    device = torch.device(args.device)
    moe_layers = list(range(2, 38))

    print(f"=== Repacking RBA-MAGI-2-NVFP4 -> {len(drive_dirs)}-SSD .m2nvme store ===")
    print(f"Source : {src_dir}")
    print(f"Drives : {[str(d) for d in drive_dirs]}")

    # 1. Copy metadata files (configs.json, audio_latent_stats.safetensors)
    for fname in ("configs.json", "config.json", "audio_latent_stats.safetensors"):
        src_f = src_dir / fname
        if src_f.is_file():
            dst_f = drive_dirs[0] / fname
            if not dst_f.exists():
                shutil.copy2(src_f, dst_f)

    # 2. Split 34.81 GiB non-experts into per-layer safetensors on drive0
    repack_non_experts(src_dir, drive_dirs[0], resume=resume)

    # 3. Repack all 36 MoE layers (model-00002 .. model-00037)
    t_all = time.perf_counter()
    for layer_idx in moe_layers:
        shard_path = src_dir / f"model-{layer_idx:05d}-of-00037.safetensors"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing MoE shard: {shard_path}")
        repack_moe_layer(layer_idx, shard_path, drive_dirs, device=device, resume=resume)
        if args.delete_src_shards:
            shard_path.unlink()

    # 4. Write manifest.json
    manifest = NVMeStoreManifest.build_striped_layout(
        drive_dirs=[str(d) for d in drive_dirs],
        moe_layers=moe_layers,
        num_heads=NUM_MOE_HEADS,
        head_bytes=HEAD_BYTES_NVFP4,
        global_gain=1024.0,
    )
    manifest_path = drive_dirs[0] / "manifest.json"
    manifest.save(manifest_path)
    print(f"\n=== Repack complete in {(time.perf_counter() - t_all) / 60:.1f} min! Manifest: {manifest_path} ===")


if __name__ == "__main__":
    main()
