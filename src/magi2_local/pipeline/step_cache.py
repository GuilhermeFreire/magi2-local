"""Opt-in diffusion step caching (Log-SNR capped 1st-order velocity extrapolation) for MAGI-2.

Default mode (`dense`) skips 0 steps and is 100% bit-exact.
Opt-in presets (`s5`, `s8_safe`, `s8`) skip redundant mid/late denoising steps using
log-SNR lambda(t) = log((1-t)/t) damped 1st-order extrapolation over the last two
computed steps (inspired by RBA-MAGI-2's `{5,6,8,9,10,12,13,14}` skip schedule),
requiring < 50 MiB VRAM and 0 GB NVMe I/O on skipped steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Set, Tuple

import torch


@dataclass(frozen=True)
class StepCacheConfig:
    mode: str = "dense"
    video_coeff: float = 0.80
    audio_coeff: float = 0.70
    max_ratio: float = 2.0
    skip_steps_16: frozenset[int] = frozenset()

    @classmethod
    def from_mode(cls, mode: str) -> "StepCacheConfig":
        if mode == "dense":
            return cls(mode="dense", skip_steps_16=frozenset())
        if mode == "s5":
            # 11/16 computed steps (1.45x speedup, max 2 consecutive skips, ultra-high fidelity)
            return cls(
                mode="s5",
                video_coeff=0.75,
                audio_coeff=0.60,
                max_ratio=1.75,
                skip_steps_16=frozenset({6, 9, 10, 13, 14}),
            )
        if mode == "s8_safe":
            # 8/16 computed steps (2.0x speedup, conservative damping)
            return cls(
                mode="s8_safe",
                video_coeff=0.70,
                audio_coeff=0.50,
                max_ratio=1.50,
                skip_steps_16=frozenset({5, 6, 8, 9, 10, 12, 13, 14}),
            )
        if mode == "s8":
            # 8/16 computed steps (2.0x speedup, RBA-MAGI-2 schedule)
            return cls(
                mode="s8",
                video_coeff=0.80,
                audio_coeff=0.70,
                max_ratio=2.00,
                skip_steps_16=frozenset({5, 6, 8, 9, 10, 12, 13, 14}),
            )
        raise ValueError(f"Unknown cache mode '{mode}' (expected dense, s5, s8_safe, s8)")


def _log_snr(t: float) -> float:
    t_clamped = min(max(float(t), 1e-5), 1.0 - 1e-5)
    return math.log((1.0 - t_clamped) / t_clamped)


class StepVelocityCache:
    """Tracks the last two exact DiT velocity outputs and extrapolates on skipped steps."""

    def __init__(self, cfg: StepCacheConfig, total_steps: int) -> None:
        self.cfg = cfg
        self.total_steps = total_steps
        self.skip_set: Set[int] = self._resolve_skip_set(cfg, total_steps)
        self._v_prev: Optional[Tuple[float, torch.Tensor]] = None
        self._v_curr: Optional[Tuple[float, torch.Tensor]] = None
        self._a_prev: Optional[Tuple[float, torch.Tensor]] = None
        self._a_curr: Optional[Tuple[float, torch.Tensor]] = None
        self.computed_steps = 0
        self.skipped_steps = 0

    @staticmethod
    def _resolve_skip_set(cfg: StepCacheConfig, total_steps: int) -> Set[int]:
        if cfg.mode == "dense" or not cfg.skip_steps_16:
            return set()
        if total_steps == 16:
            return set(cfg.skip_steps_16)
        if total_steps < 8:
            return set()
        # Scale 16-step schedule proportionally while preserving early anchor steps (0..3),
        # the final step (total_steps - 1), and capping consecutive skipped steps!
        max_consec = 2 if (cfg.mode == "s5" or total_steps < 12) else 3
        candidates = sorted(
            {
                int(round(s16 * (total_steps - 1) / 15.0))
                for s16 in cfg.skip_steps_16
                if 4 <= int(round(s16 * (total_steps - 1) / 15.0)) <= total_steps - 2
            }
        )
        scaled: Set[int] = set()
        run_len = 0
        prev_s = -10
        for s in candidates:
            if s == prev_s + 1:
                if run_len >= max_consec:
                    # Force this step to be computed as an anchor step!
                    run_len = 0
                    prev_s = -10
                    continue
                run_len += 1
            else:
                run_len = 1
            scaled.add(s)
            prev_s = s
        return scaled

    def should_skip(self, step: int) -> bool:
        return (
            step in self.skip_set
            and self._v_prev is not None
            and self._v_curr is not None
            and self._a_prev is not None
            and self._a_curr is not None
        )

    def record(self, t_video: float, v_video: torch.Tensor, t_audio: float, v_audio: torch.Tensor) -> None:
        self.computed_steps += 1
        if self.cfg.mode == "dense":
            return
        self._v_prev = self._v_curr
        self._v_curr = (_log_snr(t_video), v_video.detach().to(torch.bfloat16))
        self._a_prev = self._a_curr
        self._a_curr = (_log_snr(t_audio), v_audio.detach().to(torch.bfloat16))

    def extrapolate(self, t_video: float, t_audio: float, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self._v_prev is not None and self._v_curr is not None
        assert self._a_prev is not None and self._a_curr is not None
        self.skipped_steps += 1

        lam_v = _log_snr(t_video)
        lam_v0, vv0 = self._v_prev
        lam_v1, vv1 = self._v_curr
        rv = (lam_v - lam_v1) / max(lam_v1 - lam_v0, 1e-6)
        rv = min(max(rv, 0.0), self.cfg.max_ratio) * self.cfg.video_coeff
        v_pred = vv1.to(dtype) + rv * (vv1.to(dtype) - vv0.to(dtype))

        lam_a = _log_snr(t_audio)
        lam_a0, va0 = self._a_prev
        lam_a1, va1 = self._a_curr
        ra = (lam_a - lam_a1) / max(lam_a1 - lam_a0, 1e-6)
        ra = min(max(ra, 0.0), self.cfg.max_ratio) * self.cfg.audio_coeff
        a_pred = va1.to(dtype) + ra * (va1.to(dtype) - va0.to(dtype))

        return v_pred, a_pred
