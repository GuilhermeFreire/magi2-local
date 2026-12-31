"""End-to-end 3-stage MAGI-2 RTX 4090 inference pipeline (Encode -> Denoise -> Decode)."""

from __future__ import annotations

import gc
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Set

import numpy as np
import soundfile as sf
import torch
from PIL import Image

from magi2_local.io_engine.non_experts import NonExpertRunner
from magi2_local.io_engine.shard_format import NVMeStoreManifest
from magi2_local.io_engine.streamer import AsyncHeadStreamer
from magi2_local.kernels.moe_grouped import MoEScratchpad
from magi2_local.kernels.sparse_attn import SparseAttnConfig
from magi2_local.model.config import Magi2ModelConfig
from magi2_local.model.magi2 import ForwardContext

from .ear_vae import AudioVAE
from .references import (
    FFMPEG,
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)
from .sequence import DataProxyConfig, References, Sequence
from .step_cache import StepCacheConfig, StepVelocityCache
from .text_encoder import StreamingQwen35TextEncoder
from .turbo_vaed import get_turbo_vaed
from .vae2_2 import get_vae2_2

SIZES = {
    "480p": {
        "16:9": (848, 480),
        "9:16": (480, 848),
    },
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}
_DECODE_CHUNK = 16


@dataclass
class PipelinePaths:
    nvme_manifest: Path
    non_experts_dir: Path
    audio_latent_stats: Path
    text_encoder_dir: Path
    turbo_vae_dir: Path
    ear_vae_dir: Path
    wan_vae_pth: Optional[Path] = None
    config_json: Optional[Path] = None


@dataclass
class GenerationRequest:
    prompt: str
    output_path: str
    image: Optional[str] = None
    reference_groups: list = field(default_factory=list)
    seconds: float = 5.0
    resolution: str = "540p"
    aspect_ratio: str = "16:9"
    fps: float = 12.5
    steps: int = 16
    seed: int = 42
    video_shift: float = 7.0
    audio_shift: float = 3.0
    cache_mode: str = "dense"
    attn_mode: str = "dense"

    def __post_init__(self) -> None:
        if self.resolution not in SIZES:
            raise ValueError(f"Unsupported resolution '{self.resolution}' (expected {list(SIZES)})")
        if self.aspect_ratio not in SIZES[self.resolution]:
            raise ValueError(
                f"Unsupported aspect ratio '{self.aspect_ratio}' for {self.resolution} "
                f"(expected {list(SIZES[self.resolution])})"
            )
        if not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError(f"seconds must be finite and > 0, got {self.seconds}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.fps not in (12.5, 25.0):
            raise ValueError(f"fps must be 12.5 or 25.0, got {self.fps}")


def _snap(frames: float) -> float:
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    return 1 if fps == 25.0 else 0


def latent_lengths(seconds: float, fps: float, stride: int = 4) -> tuple[int, int]:
    tail = tail_frames(fps)
    video = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * 44100 / 1024))


def resizecrop(image: Image.Image, th: int, tw: int) -> Image.Image:
    w, h = image.size
    if w == tw and h == th:
        return image
    if h / w > th / tw:
        new_w, new_h = max(1, int(w)), max(1, int(int(w) * th / tw))
    else:
        new_w, new_h = max(1, int(int(h) * tw / th)), max(1, int(h))
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def _vae_input(frames: np.ndarray, device) -> torch.Tensor:
    value = torch.as_tensor(frames).to(device).permute(3, 0, 1, 2).unsqueeze(0)
    return value.to(torch.float32).div_(127.5).sub_(1)


def sample_noise(shape, *, seed: int, stream: str, device) -> torch.Tensor:
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator).to(device)


def _shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * t / (1 + (shift - 1) * t)


def save_video(path: str, frames: np.ndarray, fps: float, audio=None, sample_rate=44100):
    dst = Path(path)
    if dst.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {path}")
    if dst.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {path}")
    T, H, W, _ = frames.shape
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-protocol_whitelist", "file,pipe"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0"]
        if audio is not None:
            wav = os.path.join(tmp, "audio.wav")
            sf.write(wav, audio, sample_rate, subtype="FLOAT")
            cmd += ["-i", f"file:{wav}"]
        cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-bf", "0"]
        if audio is not None:
            cmd += ["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-shortest"]
        cmd += ["-movflags", "+faststart"]
        staged = os.path.join(tmp, "video.mp4")
        # Stream frame-by-frame to ffmpeg stdin so we never duplicate the full uncompressed video in RAM!
        proc = subprocess.Popen(cmd + [staged], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(T):
                proc.stdin.write(np.ascontiguousarray(frames[i]).tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        stderr = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=300)
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, stderr=stderr)
        shutil.move(staged, path)


class GenerationCancelled(RuntimeError):
    """Raised cooperatively when a generation job is cancelled."""


class Magi2RTX4090Runner:
    """Strict 3-stage runner: Stage 1 Encode -> Free -> Stage 2 Denoise -> Free -> Stage 3 Decode."""

    def __init__(
        self,
        paths: PipelinePaths,
        *,
        device: torch.device | str = "cuda",
        non_expert_ram_gb: Optional[float] = None,
        vram_cache_layers: int = 0,
        ram_cache_layers: int = 0,
        nvme_lookahead: int = 12,
        e_batch: int = 32,
    ) -> None:
        if vram_cache_layers < 0 or ram_cache_layers < 0:
            raise ValueError("vram_cache_layers and ram_cache_layers must be >= 0")
        if not (0 <= nvme_lookahead <= 32):
            raise ValueError(f"nvme_lookahead must be in [0, 32], got {nvme_lookahead}")
        if e_batch < 1:
            raise ValueError(f"e_batch must be >= 1, got {e_batch}")
        self.paths = paths
        self.device = torch.device(device)
        self.non_expert_ram_gb = non_expert_ram_gb
        self.vram_cache_layers = vram_cache_layers
        self.ram_cache_layers = ram_cache_layers
        self.nvme_lookahead = nvme_lookahead
        self.e_batch = e_batch
        cfg_path = paths.config_json or (paths.nvme_manifest.parent / "configs.json")
        self.cfg = Magi2ModelConfig.from_json(cfg_path)

    # ---- Stage 1: Encode conditions & free all encoders ----

    @torch.no_grad()
    def _stage1_encode(
        self,
        req: GenerationRequest,
        width: int,
        height: int,
        emit: Callable[[dict[str, Any]], None],
        check_cancel: Callable[[], None],
    ) -> dict:
        t0 = time.perf_counter()
        check_cancel()
        groups = parse_groups(req.reference_groups)
        images, videos, audios, parents = split_groups(groups)

        emit({
            "event": "stage1_start",
            "stage": 1,
            "substage": "qwen_init",
            "detail": f"Loading Qwen3.5-27B BF16 ({len(groups)} ref groups)...",
            "sub_current": 0,
            "sub_total": 62,
        })
        print(f"[stage 1] Encoding prompt with streaming BF16 Qwen3.5-27B ({len(groups)} ref groups)...")
        qwen = StreamingQwen35TextEncoder(self.paths.text_encoder_dir, device=self.device)
        text = qwen.encode(
            req.prompt,
            groups,
            progress_cb=lambda cur, tot: emit({
                "event": "stage1_qwen_layer",
                "stage": 1,
                "substage": "qwen",
                "detail": f"Qwen3.5-27B BF16 layer {cur}/{tot}",
                "sub_current": cur,
                "sub_total": tot,
                "peak_vram_gib": (torch.cuda.max_memory_allocated(self.device) / (1024**3)) if torch.cuda.is_available() else 0.0,
            }),
            cancel_check=check_cancel,
        )
        del qwen
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[stage 1] Text features: {tuple(text.shape)} in {time.perf_counter() - t0:.1f}s")

        first_frame = None
        ref_images, ref_videos, ref_audios = [], [], []
        check_cancel()

        if req.image is not None or images or videos:
            assert self.paths.wan_vae_pth is not None and self.paths.wan_vae_pth.is_file(), (
                "I2V/R2V requires Wan2.2_VAE.pth (--wan-vae)"
            )
            n_vis = (1 if req.image is not None else 0) + len(images) + len(videos)
            vis_done = 0
            emit({
                "event": "stage1_vae",
                "stage": 1,
                "substage": "wan_vae",
                "detail": f"Wan2.2 VAE encoding visual inputs (0/{n_vis})...",
                "sub_current": 0,
                "sub_total": n_vis,
            })
            vae = get_vae2_2(str(self.paths.wan_vae_pth), self.device, weight_dtype=torch.float32)
            try:
                if req.image is not None:
                    check_cancel()
                    im = resizecrop(load_image(req.image), height, width).resize((width, height), Image.Resampling.LANCZOS)
                    pixels = torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0).permute(2, 0, 1)
                    pixels = (2.0 * pixels - 1.0).to(self.device, torch.bfloat16)
                    first_frame = vae.encode(pixels[None, :, None].float())[0].cpu()
                    vis_done += 1
                    emit({"event": "stage1_vae", "stage": 1, "substage": "wan_vae", "detail": f"Wan2.2 VAE encoded first frame ({vis_done}/{n_vis})", "sub_current": vis_done, "sub_total": n_vis})
                for p in images:
                    check_cancel()
                    ref_images.append(vae.encode(_vae_input(prepare_reference_image(p), self.device))[0].cpu())
                    vis_done += 1
                    emit({"event": "stage1_vae", "stage": 1, "substage": "wan_vae", "detail": f"Wan2.2 VAE encoded visual inputs ({vis_done}/{n_vis})", "sub_current": vis_done, "sub_total": n_vis})
                for p in videos:
                    check_cancel()
                    ref_videos.append(vae.encode(_vae_input(prepare_reference_video(p), self.device))[0].cpu())
                    vis_done += 1
                    emit({"event": "stage1_vae", "stage": 1, "substage": "wan_vae", "detail": f"Wan2.2 VAE encoded visual inputs ({vis_done}/{n_vis})", "sub_current": vis_done, "sub_total": n_vis})
            finally:
                del vae
                gc.collect()
                torch.cuda.empty_cache()

        if audios:
            check_cancel()
            emit({
                "event": "stage1_audio_vae",
                "stage": 1,
                "substage": "ear_vae",
                "detail": f"EAR-VAE encoding {len(audios)} audio reference(s)...",
                "sub_current": 0,
                "sub_total": len(audios),
            })
            own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
            audio_vae = AudioVAE(str(self.paths.ear_vae_dir), str(self.paths.audio_latent_stats), self.device)
            try:
                for idx_a, (path, own) in enumerate(zip(audios, own_track), 1):
                    check_cancel()
                    ref_audios.append(audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu())
                    emit({"event": "stage1_audio_vae", "stage": 1, "substage": "ear_vae", "detail": f"EAR-VAE encoded audio reference ({idx_a}/{len(audios)})", "sub_current": idx_a, "sub_total": len(audios)})
            finally:
                del audio_vae
                gc.collect()
                torch.cuda.empty_cache()

        dt1 = time.perf_counter() - t0
        print(f"[stage 1] Condition encoding complete in {dt1:.1f}s (all encoders freed)")
        emit({
            "event": "stage1_done",
            "stage": 1,
            "detail": f"Encoded conditions in {dt1:.1f}s (text tokens={text.shape[0]})",
            "elapsed_stage_s": dt1,
            "text_tokens": int(text.shape[0]),
        })
        return {
            "text": text,
            "audio_parents": parents,
            "first_frame": first_frame,
            "ref_images": ref_images,
            "ref_videos": ref_videos,
            "ref_audios": ref_audios,
        }

    # ---- Stage 2: 16-step DiT denoising with Dual/Single-NVMe io_uring streaming ----

    @torch.no_grad()
    def _stage2_denoise(
        self,
        req: GenerationRequest,
        cond: dict,
        grid: tuple[int, int, int],
        audio_len: int,
        emit: Callable[[dict[str, Any]], None],
        check_cancel: Callable[[], None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_stage = time.perf_counter()
        dev = self.device
        manifest = NVMeStoreManifest.load(self.paths.nvme_manifest)
        moe_layers = list(self.cfg.moe_config.moe_layers)
        moe_set: Set[int] = set(moe_layers)

        vram_layers: Set[int] = set(moe_layers[: self.vram_cache_layers])
        ram_layers: Set[int] = set(moe_layers[self.vram_cache_layers : self.vram_cache_layers + self.ram_cache_layers])

        streamer = AsyncHeadStreamer(
            manifest,
            device=dev,
            pinned_ring_slots=max(8, self.nvme_lookahead + 2),
            vram_ring_slots=3,
            ram_cache_layers=ram_layers,
            vram_cache_layers=vram_layers,
            qd_per_drive=32,
            prefer_uring=True,
        )
        non_experts = NonExpertRunner(
            self.cfg,
            self.paths.non_experts_dir,
            device=dev,
            ram_budget_gib=self.non_expert_ram_gb,
            reserved_pinned_gib=streamer.pinned_ram_bytes / (1024**3),
        )
        moe_cfg = self.cfg.moe_config
        scratch = MoEScratchpad(
            e_batch=self.e_batch,
            d_head=(moe_cfg.split_merge_intermediate_size or self.cfg.hidden_size) // moe_cfg.num_heads,
            d_expert=moe_cfg.expert_intermediate_size,
            device=dev,
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(dev)

        print(
            f"[stage 2] DiT ready | {manifest.num_drives}x NVMe ({'io_uring' if streamer.io.using_uring else 'pread'} O_DIRECT) "
            f"| cache: {len(vram_layers)}L VRAM, {len(ram_layers)}L RAM"
        )

        try:
            refs = References(
                audios=[t.to(dev) for t in cond["ref_audios"]],
                images=[t.to(dev) for t in cond["ref_images"]],
                videos=[t.to(dev) for t in cond["ref_videos"]],
                audio_parents=cond["audio_parents"],
            )
            seq = Sequence(
                DataProxyConfig(),
                grid=grid,
                fps=req.fps,
                stride=4,
                audio_len=audio_len,
                text=cond["text"].to(dev),
                refs=refs,
                device=dev,
            )
            print(f"[stage 2] Sequence length: {seq.valid} tokens (video={seq.V}, audio={seq.A}, text={cond['text'].shape[0]})")

            num_heads = moe_cfg.num_heads
            schedule = [(L, h) for L in moe_layers for h in range(num_heads)]
            sparse_cfg = SparseAttnConfig.from_mode(req.attn_mode)
            step_cache = StepVelocityCache(StepCacheConfig.from_mode(req.cache_mode), req.steps)
            current_step = [0]

            if req.cache_mode != "dense" or req.attn_mode != "dense":
                print(
                    f"[stage 2] Accelerations active | cache={req.cache_mode} "
                    f"(skip {sorted(step_cache.skip_set)}) | attn={req.attn_mode}"
                )

            planned_modes = []
            for s_idx in range(req.steps):
                if step_cache.should_skip(s_idx):
                    planned_modes.append("CACHED")
                elif sparse_cfg.use_sparse(2, self.cfg.num_layers, s_idx, seq.valid):
                    planned_modes.append("sparse")
                else:
                    planned_modes.append("dense")

            emit({
                "event": "stage2_ready",
                "stage": 2,
                "detail": f"482B DiT ready ({manifest.num_drives}x NVMe {'io_uring' if streamer.io.using_uring else 'pread'} O_DIRECT)",
                "total_steps": req.steps,
                "total_layers": self.cfg.num_layers,
                "planned_modes": planned_modes,
                "seq_tokens": int(seq.valid),
                "video_tokens": int(seq.V),
                "audio_tokens": int(seq.A),
                "text_tokens": int(cond["text"].shape[0]),
                "num_drives": manifest.num_drives,
                "io_engine": "io_uring" if streamer.io.using_uring else "pread",
            })

            def forward_step(
                x: torch.Tensor,
                text: torch.Tensor,
                coords: torch.Tensor,
                modality: torch.Tensor,
                time_features: torch.Tensor,
                valid: int,
            ) -> torch.Tensor:
                check_cancel()
                ctx = ForwardContext(
                    modality,
                    valid,
                    video_tokens=seq.V,
                    step_idx=current_step[0],
                    num_layers=self.cfg.num_layers,
                    sparse_cfg=sparse_cfg,
                )
                # Permute tiny [S, 64] inputs before PreAdapter so hidden [S, 24576] (~5 GiB at 720p R2V)
                # is produced directly in modality-sorted order with ZERO hidden[ctx.perm] copy!
                modality_p = modality[ctx.perm]
                non_experts.pre_adapter.to(dev)
                rope = non_experts.pre_adapter.rope(coords)
                hidden = non_experts.pre_adapter(x[ctx.perm], text, modality_p)
                hidden[:, : time_features.shape[-1]] = time_features[ctx.perm].to(hidden.dtype)
                non_experts.pre_adapter.to("cpu")
                schedule_cursor = [0]

                # Prime NVMe prefetch ring before Layer 0!
                for idx in range(min(self.nvme_lookahead, len(schedule))):
                    streamer.prefetch_nvme(*schedule[idx])

                # Prefetch first unpinned non-expert layers from SSD & stage first MoE layer's non-experts
                non_experts.prefetch_layer_ssd(0)
                if self.cfg.num_layers > 1:
                    non_experts.prefetch_layer_ssd(1)
                if moe_layers:
                    non_experts.prefetch_layer_ssd(moe_layers[0])
                    moe_slot = 0
                    moe_pos = 0
                    non_experts.begin_moe_h2d(moe_layers[0], moe_slot)
                else:
                    moe_slot = 0
                    moe_pos = 0

                for layer_idx in range(self.cfg.num_layers):
                    check_cancel()
                    if layer_idx + 2 < self.cfg.num_layers:
                        non_experts.prefetch_layer_ssd(layer_idx + 2)

                    if layer_idx in moe_set:
                        mod = non_experts.bind_moe_layer(layer_idx, moe_slot)
                        next_slot = moe_slot ^ 1
                        if moe_pos + 1 < len(moe_layers):
                            non_experts.begin_moe_h2d(moe_layers[moe_pos + 1], next_slot)
                        hidden = mod(
                            hidden,
                            rope,
                            ctx,
                            streamer=streamer,
                            scratch=scratch,
                            schedule=schedule,
                            schedule_cursor=schedule_cursor,
                            nvme_lookahead=self.nvme_lookahead,
                        )
                        non_experts.release_moe_slot(moe_slot)
                        moe_slot ^= 1
                        moe_pos += 1
                    else:
                        mod = non_experts.load_dense_layer(layer_idx)
                        hidden = mod(hidden, rope, ctx)
                        if (layer_idx + 1) in moe_set or (layer_idx + 1) >= self.cfg.num_layers:
                            non_experts.release_dense_gpu()

                    emit({
                        "event": "stage2_layer",
                        "stage": 2,
                        "step": current_step[0] + 1,
                        "total_steps": req.steps,
                        "step_mode": planned_modes[current_step[0]],
                        "layer": layer_idx + 1,
                        "total_layers": self.cfg.num_layers,
                        "detail": f"Step {current_step[0] + 1}/{req.steps} [{planned_modes[current_step[0]]}] — Layer {layer_idx + 1}/{self.cfg.num_layers}",
                        "nvme_gb": streamer.stats.nvme_bytes / 1e9,
                        "nvme_wait_s": streamer.stats.nvme_wait_s,
                        "peak_vram_gib": (torch.cuda.max_memory_allocated(dev) / (1024**3)) if torch.cuda.is_available() else 0.0,
                    })

                # Run PostAdapter directly on permuted hidden (~5 GiB) and unpermute the tiny [S, 64] output!
                non_experts.post_adapter.to(dev)
                out_p = non_experts.post_adapter(hidden, modality_p)
                del hidden
                non_experts.post_adapter.to("cpu")
                return out_p[ctx.inv_perm]

            video = sample_noise((1, 48, *grid), seed=req.seed, stream="base_video", device=dev)[0]
            audio = sample_noise((1, audio_len, 64), seed=req.seed, stream="base_audio", device=dev)[0]
            first_frame = None if cond["first_frame"] is None else cond["first_frame"].to(dev)

            schedule_t = torch.linspace(1.0, 0.0, req.steps + 1, dtype=torch.float32)
            video_ts = _shift(schedule_t, req.video_shift)
            audio_ts = _shift(schedule_t, req.audio_shift)
            T = video.shape[1]

            def hold(v_lat: torch.Tensor) -> torch.Tensor:
                return v_lat if first_frame is None else torch.cat([first_frame.to(v_lat), v_lat[:, 1:]], dim=1)

            for step in range(req.steps):
                check_cancel()
                current_step[0] = step
                streamer.reset_stats()
                torch.cuda.synchronize()
                t_s = time.perf_counter()

                emit({
                    "event": "stage2_step_start",
                    "stage": 2,
                    "step": step + 1,
                    "total_steps": req.steps,
                    "step_mode": planned_modes[step],
                    "layer": 0,
                    "total_layers": self.cfg.num_layers,
                    "detail": f"Step {step + 1}/{req.steps} [{planned_modes[step]}] starting...",
                })

                video = hold(video)
                video_t = video_ts[step].repeat(T)
                if first_frame is not None:
                    video_t[0] = 0
                t_v_scalar = float(video_ts[step])
                t_a_scalar = float(audio_ts[step])

                if step_cache.should_skip(step):
                    v_video, v_audio = step_cache.extrapolate(t_v_scalar, t_a_scalar, dtype=video.dtype)
                    tag = "CACHED"
                else:
                    v_video, v_audio = seq.forward(forward_step, video, video_t, audio, audio_t=t_a_scalar)
                    step_cache.record(t_v_scalar, v_video, t_a_scalar, v_audio)
                    tag = "sparse" if sparse_cfg.use_sparse(2, self.cfg.num_layers, step, seq.valid) else "dense"

                video = hold(video - v_video * (video_ts[step] - video_ts[step + 1]).to(dev))
                audio = audio - v_audio * (audio_ts[step] - audio_ts[step + 1]).to(dev)

                torch.cuda.synchronize()
                dt_s = time.perf_counter() - t_s
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                print(
                    f"[stage 2] step {step + 1:2d}/{req.steps} [{tag:6s}] | {dt_s:5.2f}s | "
                    f"nvme={streamer.stats.nvme_bytes / 1e9:5.1f} GB (wait={streamer.stats.nvme_wait_s:.2f}s) | "
                    f"peak_vram={peak_gb:.2f} GiB"
                )
                emit({
                    "event": "stage2_step_done",
                    "stage": 2,
                    "step": step + 1,
                    "total_steps": req.steps,
                    "step_mode": tag,
                    "layer": self.cfg.num_layers,
                    "total_layers": self.cfg.num_layers,
                    "step_seconds": dt_s,
                    "nvme_gb": streamer.stats.nvme_bytes / 1e9,
                    "nvme_wait_s": streamer.stats.nvme_wait_s,
                    "peak_vram_gib": peak_gb,
                    "detail": f"Step {step + 1}/{req.steps} [{tag}] done in {dt_s:.1f}s",
                })

            dt_stage2 = time.perf_counter() - t_stage
            print(f"[stage 2] Denoising finished in {dt_stage2 / 60:.2f} min")
            emit({
                "event": "stage2_done",
                "stage": 2,
                "elapsed_stage_s": dt_stage2,
                "detail": f"Denoising finished in {dt_stage2 / 60:.2f} min",
            })
            return video.cpu(), audio.cpu()
        finally:
            streamer.close()
            non_experts.close()
            del scratch
            gc.collect()
            torch.cuda.empty_cache()

    # ---- Stage 3: Decode video + audio & mux MP4 ----

    @torch.no_grad()
    def _stage3_decode(
        self,
        video_lat: torch.Tensor,
        audio_lat: torch.Tensor,
        fps: float,
        output_path: str,
        emit: Callable[[dict[str, Any]], None],
        check_cancel: Callable[[], None],
    ) -> None:
        t0 = time.perf_counter()
        dev = self.device
        check_cancel()
        emit({
            "event": "stage3_video",
            "stage": 3,
            "substage": "turbo_vae",
            "detail": "Decoding video frames with MAGI-2-TurboVAED...",
            "sub_current": 0,
            "sub_total": 3,
        })
        print("[stage 3] Decoding video with MAGI-2-TurboVAED...")
        turbo_vae = get_turbo_vaed(str(self.paths.turbo_vae_dir), dev, torch.bfloat16)
        try:
            video = turbo_vae.decode(video_lat[None].to(dev, torch.bfloat16))[0]
            chunks = []
            for start in range(0, video.shape[1], _DECODE_CHUNK):
                chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
                chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
            frames = torch.cat(chunks + [chunks[-1][-1:]] * tail_frames(fps)).numpy()
        finally:
            del turbo_vae
            if "video" in locals():
                del video
            if "chunks" in locals():
                del chunks
            gc.collect()
            torch.cuda.empty_cache()

        check_cancel()
        emit({
            "event": "stage3_audio",
            "stage": 3,
            "substage": "ear_vae",
            "detail": f"Decoding stereo 44.1 kHz audio with EAR-VAE ({frames.shape[0]} video frames ready)...",
            "sub_current": 1,
            "sub_total": 3,
        })
        print("[stage 3] Decoding stereo 44.1 kHz audio with EAR-VAE...")
        audio_vae = AudioVAE(str(self.paths.ear_vae_dir), str(self.paths.audio_latent_stats), dev)
        try:
            waveform = audio_vae.decode(audio_lat.to(dev)).T.float().cpu().numpy()
            sr = audio_vae.sample_rate
        finally:
            del audio_vae
            gc.collect()
            torch.cuda.empty_cache()

        check_cancel()
        emit({
            "event": "stage3_mux",
            "stage": 3,
            "substage": "ffmpeg",
            "detail": f"Muxing {frames.shape[0]} frames @ {fps:g} fps + stereo audio to MP4...",
            "sub_current": 2,
            "sub_total": 3,
        })
        save_video(output_path, frames, fps, waveform, sr)
        dt3 = time.perf_counter() - t0
        print(f"[stage 3] Saved {output_path} ({frames.shape[0]} frames @ {fps} fps + 44.1kHz stereo) in {dt3:.1f}s")
        emit({
            "event": "stage3_done",
            "stage": 3,
            "sub_current": 3,
            "sub_total": 3,
            "elapsed_stage_s": dt3,
            "num_frames": int(frames.shape[0]),
            "detail": f"Saved {frames.shape[0]} frames @ {fps:g} fps + 44.1 kHz stereo in {dt3:.1f}s",
        })

    def run(
        self,
        req: GenerationRequest,
        *,
        progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        t_total = time.perf_counter()
        width, height = SIZES[req.resolution][req.aspect_ratio]
        T, A = latent_lengths(req.seconds, req.fps, stride=4)
        grid = (T, height // 16, width // 16)

        def emit(payload: dict[str, Any]) -> None:
            if progress_cb is not None:
                progress_cb(payload)

        def check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled("Generation cancelled by user")

        print(f"=== MAGI-2 Local | {width}x{height} @ {req.fps:g} fps ({req.seconds}s -> {T}v/{A}a latents), seed={req.seed} ===")
        emit({
            "event": "started",
            "stage": 1,
            "width": width,
            "height": height,
            "fps": req.fps,
            "seconds": req.seconds,
            "video_latents": T,
            "audio_latents": A,
            "total_steps": req.steps,
            "detail": f"Starting {width}x{height} @ {req.fps:g} fps ({req.seconds:g}s)",
        })

        cond = self._stage1_encode(req, width, height, emit, check_cancel)
        video_lat, audio_lat = self._stage2_denoise(req, cond, grid, A, emit, check_cancel)
        del cond
        self._stage3_decode(video_lat, audio_lat, req.fps, req.output_path, emit, check_cancel)
        total_s = time.perf_counter() - t_total
        print(f"=== Total end-to-end time: {total_s / 60:.2f} min -> {req.output_path} ===")
        emit({
            "event": "completed",
            "stage": 3,
            "total_seconds": total_s,
            "output_path": req.output_path,
            "detail": f"Completed in {total_s / 60:.2f} min",
        })
