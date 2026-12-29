#!/usr/bin/env python3
"""Command-line interface for running MAGI-2 on a single RTX 4090."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runner import GenerationRequest, Magi2RTX4090Runner, PipelinePaths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate audio+video with MAGI-2 (482B NVFP4) on a single RTX 4090.")
    parser.add_argument("--nvme-dir", type=str, required=True, help="Primary repacked .m2nvme directory (contains manifest.json)")
    parser.add_argument("--ckpt-root", type=str, required=True, help="Directory holding text_encoder/, turbo_vae/, ear_vae/, vae/")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt text")
    parser.add_argument("--prompt-file", type=str, default=None, help="Path to a .txt prompt file")
    parser.add_argument("--image", type=str, default=None, help="Optional first-frame image for I2V")
    parser.add_argument("--reference-groups", type=str, default=None, help="Optional JSON list of R2V reference groups")
    parser.add_argument("--output", type=str, default="outputs/out.mp4", help="Output MP4 path")
    parser.add_argument("--resolution", choices=["480p", "540p", "720p"], default="540p")
    parser.add_argument("--aspect-ratio", default="16:9")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--fps", type=float, choices=[12.5, 25.0], default=12.5)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-mode", choices=["dense", "s5", "s8_safe", "s8"], default="dense", help="Step caching mode")
    parser.add_argument("--attn-mode", choices=["dense", "sol_conservative", "sol_fast"], default="dense", help="Attention mode")
    parser.add_argument("--non-expert-ram-gb", type=float, default=None, help="Max RAM GiB for pinned non-expert layers (auto if unset)")
    parser.add_argument("--vram-cache-layers", type=int, default=0, help="Number of MoE layers to pin permanently in VRAM")
    parser.add_argument("--ram-cache-layers", type=int, default=0, help="Number of MoE layers to pin permanently in RAM")
    parser.add_argument("--nvme-lookahead", type=int, default=12)
    parser.add_argument("--e-batch", type=int, default=32)
    args = parser.parse_args()

    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    elif args.prompt:
        prompt = args.prompt
    else:
        raise ValueError("Specify --prompt or --prompt-file")

    nvme_dir = Path(args.nvme_dir)
    ckpt_root = Path(args.ckpt_root)
    wan_pth = ckpt_root / "vae" / "Wan2.2_VAE.pth"

    paths = PipelinePaths(
        nvme_manifest=nvme_dir / "manifest.json",
        non_experts_dir=nvme_dir / "non_experts",
        audio_latent_stats=nvme_dir / "audio_latent_stats.safetensors",
        text_encoder_dir=ckpt_root / "text_encoder",
        turbo_vae_dir=ckpt_root / "turbo_vae",
        ear_vae_dir=ckpt_root / "ear_vae",
        wan_vae_pth=wan_pth if wan_pth.is_file() else None,
        config_json=nvme_dir / "configs.json",
    )

    runner = Magi2RTX4090Runner(
        paths,
        non_expert_ram_gb=args.non_expert_ram_gb,
        vram_cache_layers=args.vram_cache_layers,
        ram_cache_layers=args.ram_cache_layers,
        nvme_lookahead=args.nvme_lookahead,
        e_batch=args.e_batch,
    )
    ref_groups = json.loads(args.reference_groups) if args.reference_groups else []
    req = GenerationRequest(
        prompt=prompt,
        output_path=args.output,
        image=args.image,
        reference_groups=ref_groups,
        seconds=args.seconds,
        resolution=args.resolution,
        aspect_ratio=args.aspect_ratio,
        fps=args.fps,
        steps=args.steps,
        seed=args.seed,
        cache_mode=args.cache_mode,
        attn_mode=args.attn_mode,
    )
    runner.run(req)


if __name__ == "__main__":
    main()
