#!/usr/bin/env python3
"""Resumable checkpoint downloader for MAGI-2 RTX 4090 engine (uses hf-xet when installed)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MAGI-2 NVFP4 and companion checkpoints.")
    parser.add_argument("--ckpt-root", type=str, default="./ckpt", help="Destination directory for checkpoints")
    parser.add_argument(
        "--components",
        nargs="+",
        choices=["vaes", "text_encoder", "transformer", "all"],
        default=["all"],
    )
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--transformer-rev", type=str, default=None, help="Optional HF commit SHA for RBA-MAGI-2-NVFP4")
    parser.add_argument("--text-encoder-rev", type=str, default=None, help="Optional HF commit SHA for Qwen3.5-27B")
    parser.add_argument("--turbo-vae-rev", type=str, default=None, help="Optional HF commit SHA for MAGI-2-TurboVAED")
    parser.add_argument("--ear-vae-rev", type=str, default=None, help="Optional HF commit SHA for EAR_VAE")
    parser.add_argument("--wan-vae-rev", type=str, default=None, help="Optional HF commit SHA for Wan2.2-TI2V-5B")
    args = parser.parse_args()

    root = Path(args.ckpt_root)
    root.mkdir(parents=True, exist_ok=True)
    want = set(args.components)
    if "all" in want:
        want = {"vaes", "text_encoder", "transformer"}

    if "vaes" in want:
        t0 = time.perf_counter()
        print("[download] 1/3 sand-ai/MAGI-2-TurboVAED (~0.4 GB)...")
        snapshot_download(
            repo_id="sand-ai/MAGI-2-TurboVAED",
            revision=args.turbo_vae_rev,
            local_dir=str(root / "turbo_vae"),
            max_workers=args.max_workers,
        )
        print("[download] 2/3 earlab/EAR_VAE (~0.6 GB)...")
        hf_hub_download(
            repo_id="earlab/EAR_VAE",
            revision=args.ear_vae_rev,
            filename="pretrained_weight/ear_vae_44k.pyt",
            local_dir=str(root / "ear_vae"),
        )
        print("[download] 3/3 Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth (~2.8 GB)...")
        hf_hub_download(
            repo_id="Wan-AI/Wan2.2-TI2V-5B",
            revision=args.wan_vae_rev,
            filename="Wan2.2_VAE.pth",
            local_dir=str(root / "vae"),
        )
        print(f"[download] VAEs done in {time.perf_counter() - t0:.1f}s")

    if "text_encoder" in want:
        t0 = time.perf_counter()
        print("[download] Qwen/Qwen3.5-27B exact BF16 (~56 GB)...")
        snapshot_download(
            repo_id="Qwen/Qwen3.5-27B",
            revision=args.text_encoder_rev,
            local_dir=str(root / "text_encoder"),
            max_workers=args.max_workers,
        )
        print(f"[download] Qwen3.5-27B done in {(time.perf_counter() - t0) / 60:.1f} min")

    if "transformer" in want:
        t0 = time.perf_counter()
        print("[download] DAGroup-PKU/RBA-MAGI-2-NVFP4 (~278 GiB, 37 shards)...")
        snapshot_download(
            repo_id="DAGroup-PKU/RBA-MAGI-2-NVFP4",
            revision=args.transformer_rev,
            local_dir=str(root / "RBA-MAGI-2-NVFP4"),
            max_workers=args.max_workers,
        )
        print(f"[download] RBA-MAGI-2-NVFP4 done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
