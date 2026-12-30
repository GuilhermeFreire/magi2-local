#!/usr/bin/env python3
"""Repack DAGroup-PKU/RBA-MAGI-2-NVFP4 (37 safetensors shards, 277.81 GiB) into our
4 KiB-aligned, CuTe-unswizzled, 1-SSD or 2-SSD head-striped .m2nvme layout.

Also splits model-00001-of-00037.safetensors (34.81 GiB exact BF16/FP32 non-experts) into
per-layer safetensors files under <drive0>/non_experts/ so we can either pin them in RAM
up to a safe memory budget OR stream them layer-by-layer with zero 35 GiB RAM spike.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from magi2_local.io_engine.shard_format import (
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
from magi2_local.kernels.nvfp4 import unswizzle_cute_scales


def _write_all_odirect(fd: int, buf: memoryview) -> None:
    """Write every byte in `buf` via O_DIRECT, looping on short writes (never silently truncating)."""
    total = len(buf)
    sent = 0
    while sent < total:
        n = os.write(fd, buf[sent:])
        if n <= 0:
            raise OSError(f"O_DIRECT write failed after {sent}/{total} bytes (returned {n})")
        sent += n


def write_odirect_aligned(path: Path, buffers: List[torch.Tensor]) -> int:
    """Write a list of contiguous uint8 tensors (total size multiple of 4096) via O_DIRECT.

    Uses anonymous `mmap` for a guaranteed 4 KiB-aligned CPU buffer (works on both CPU and CUDA)
    and creates a unique O_EXCL | O_NOFOLLOW temp file to prevent symlink overwrites.
    Returns total bytes written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_DIRECT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(tmp_path), flags, 0o644)
    chunk_bytes = 16 * 1024 * 1024
    mm = mmap.mmap(-1, chunk_bytes)
    written_total = 0
    try:
        aligned_mv = memoryview(mm)
        for buf in buffers:
            flat = buf.contiguous().view(torch.uint8).view(-1)
            n = flat.numel()
            if n % 4096 != 0:
                raise ValueError(f"Buffer size {n} not 4 KiB aligned")
            src_mv = memoryview(flat.numpy())
            off = 0
            while off < n:
                take = min(chunk_bytes, n - off)
                if take == chunk_bytes:
                    aligned_mv[:] = src_mv[off : off + take]
                    _write_all_odirect(fd, aligned_mv)
                else:
                    aligned_mv[:take] = src_mv[off : off + take]
                    _write_all_odirect(fd, aligned_mv[:take])
                off += take
                written_total += take
        os.fsync(fd)
        aligned_mv.release()
    except BaseException:
        try:
            mm.close()
        except BufferError:
            pass
        os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise
    mm.close()
    os.close(fd)
    os.replace(str(tmp_path), str(path))
    return written_total


def _evict_page_cache(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError:
        pass


def repack_non_experts(src_dir: Path, out_dir: Path, resume: bool = True) -> Path:
    """Split model-00001-of-00037.safetensors into per-layer files (adapters + layer_00..layer_39)."""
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
            fd, tmp_name = tempfile.mkstemp(prefix=f".{gname}.", suffix=".safetensors.tmp", dir=str(ne_dir))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                save_file(tensors, str(tmp_path))
                os.replace(str(tmp_path), str(out_path))
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
            del tensors

    _evict_page_cache(src_shard)
    done_marker.write_text("ok\n", encoding="utf-8")
    print(f"[repack] Split {len(groups)} non-expert groups in {time.perf_counter() - t0:.1f}s")
    return ne_dir


def repack_moe_layer(
    layer_idx: int,
    src_shard: Path,
    drive_dirs: List[Path],
    device: torch.device,
    resume: bool = True,
) -> bool:
    """Unswizzle and split 1 MoE layer (8 x 2-head parts -> 16 x 432 MiB heads) across 1 or 2 drives.

    Returns True if this call actually wrote fresh outputs (False if skipped via resume).
    """
    num_drives = len(drive_dirs)
    heads_per_drive = NUM_MOE_HEADS // num_drives
    expected_bytes = heads_per_drive * HEAD_BYTES_NVFP4
    out_paths = [drive_dirs[d] / f"layer_{layer_idx:02d}_d{d}.m2nvme" for d in range(num_drives)]

    if resume and all(p.is_file() and p.stat().st_size == expected_bytes for p in out_paths):
        print(f"  [layer {layer_idx:02d}] already repacked ({expected_bytes / (1024**3):.2f} GiB/drv), skipping.")
        return False

    t0 = time.perf_counter()
    drive_buffers: List[List[torch.Tensor]] = [[] for _ in range(num_drives)]

    with safe_open(str(src_shard), framework="pt", device="cpu") as f:
        prefix = f"block.layers.{layer_idx}.mlp.moe_mlp"
        for p in range(8):
            gu_q = f.get_tensor(f"{prefix}.W_gate_up.part_{p}.qweight")
            gu_s_sw = f.get_tensor(f"{prefix}.W_gate_up.part_{p}.scales_swizzled")
            dn_q = f.get_tensor(f"{prefix}.W_down.part_{p}.qweight")
            dn_s_sw = f.get_tensor(f"{prefix}.W_down.part_{p}.scales_swizzled")

            gu_s = unswizzle_cute_scales(gu_s_sw.to(device), 2 * D_EXPERT, D_HEAD).view(torch.uint8).cpu()
            dn_s = unswizzle_cute_scales(dn_s_sw.to(device), D_HEAD, D_EXPERT).view(torch.uint8).cpu()
            del gu_s_sw, dn_s_sw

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
        written = write_odirect_aligned(out_paths[d], drive_buffers[d])
        if written != expected_bytes or out_paths[d].stat().st_size != expected_bytes:
            raise IOError(f"Short write on {out_paths[d]}: wrote {written}, expected {expected_bytes}")
    drive_buffers.clear()

    _evict_page_cache(src_shard)
    dt = time.perf_counter() - t0
    print(f"  [layer {layer_idx:02d}] repacked 6.75 GiB -> {num_drives}x drive(s) in {dt:.2f}s ({7.25/dt:.2f} GB/s)")
    return True


def _read_model_meta(src_dir: Path) -> tuple[list[int], float]:
    for fname in ("configs.json", "config.json"):
        p = src_dir / fname
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            arch = raw.get("arch_config", raw)
            moe_layers = list(arch.get("moe_config", {}).get("moe_layers", range(2, 38)))
            qcfg = raw.get("quantization_config", {})
            global_gain = float(qcfg.get("global_gain", 1024.0))
            return moe_layers, global_gain
    return list(range(2, 38)), 1024.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Repack DAGroup-PKU/RBA-MAGI-2-NVFP4 into .m2nvme shards.")
    parser.add_argument("--src", type=str, required=True, help="Path to downloaded RBA-MAGI-2-NVFP4 directory")
    parser.add_argument("--drive0", type=str, required=True, help="Primary NVMe output dir (e.g. /mnt/ssd0/magi2_nvme)")
    parser.add_argument("--drive1", type=str, default=None, help="Optional second NVMe dir for 2-SSD striping")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing repacked files")
    parser.add_argument(
        "--delete-src-shards",
        action="store_true",
        help="Delete freshly-repacked source MoE shards AFTER manifest verification (never deletes resumed shards)",
    )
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
    moe_layers, global_gain = _read_model_meta(src_dir)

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

    # 3. Repack all MoE layers
    t_all = time.perf_counter()
    freshly_repacked_shards: List[Path] = []
    for layer_idx in moe_layers:
        shard_path = src_dir / f"model-{layer_idx:05d}-of-00037.safetensors"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing MoE shard: {shard_path}")
        wrote_fresh = repack_moe_layer(layer_idx, shard_path, drive_dirs, device=device, resume=resume)
        if wrote_fresh:
            freshly_repacked_shards.append(shard_path)

    # 4. Write & verify manifest.json BEFORE any optional source-shard deletion
    manifest = NVMeStoreManifest.build_striped_layout(
        drive_dirs=[str(d.resolve()) for d in drive_dirs],
        moe_layers=moe_layers,
        num_heads=NUM_MOE_HEADS,
        head_bytes=HEAD_BYTES_NVFP4,
        global_gain=global_gain,
    )
    manifest_path = drive_dirs[0] / "manifest.json"
    manifest.save(manifest_path)
    NVMeStoreManifest.load(manifest_path)

    if args.delete_src_shards and freshly_repacked_shards:
        print(f"[repack] Deleting {len(freshly_repacked_shards)} freshly-repacked source MoE shards...")
        for sp in freshly_repacked_shards:
            sp.unlink(missing_ok=True)

    print(f"\n=== Repack complete in {(time.perf_counter() - t_all) / 60:.1f} min! Manifest: {manifest_path} ===")


if __name__ == "__main__":
    main()
