"""Unit & parity tests for Phase 4 opt-in accelerations (StepVelocityCache + SM89 Sol-Attn)."""

from __future__ import annotations

import math
import torch

from magi2_local.kernels.ops import attention_with_sinks_and_gate_bhsd
from magi2_local.kernels.sparse_attn import (
    SparseAttnConfig,
    sparse_attention_with_sinks_and_gate_bhsd,
)
from magi2_local.pipeline.step_cache import StepCacheConfig, StepVelocityCache, _log_snr


def test_step_cache() -> None:
    print("1. Verify StepVelocityCache schedules & log-SNR extrapolation")
    sched = torch.linspace(1.0, 0.0, 17, dtype=torch.float32)
    v_ts = 7.0 * sched / (1.0 + 6.0 * sched)
    a_ts = 3.0 * sched / (1.0 + 2.0 * sched)

    # dense never skips
    c_dense = StepVelocityCache(StepCacheConfig.from_mode("dense"), 16)
    for s in range(16):
        assert not c_dense.should_skip(s)
        c_dense.record(float(v_ts[s]), torch.zeros(2), float(a_ts[s]), torch.zeros(2))
    assert c_dense.computed_steps == 16 and c_dense.skipped_steps == 0

    # s5 and s8 schedules
    for mode, exp_comp, exp_skip in [("s5", 11, 5), ("s8_safe", 8, 8), ("s8", 8, 8)]:
        c = StepVelocityCache(StepCacheConfig.from_mode(mode), 16)
        for s in range(16):
            tv, ta = float(v_ts[s]), float(a_ts[s])
            if c.should_skip(s):
                vv, va = c.extrapolate(tv, ta)
                assert torch.isfinite(vv).all() and torch.isfinite(va).all()
            else:
                # Linear function of log-SNR
                vv = torch.full((4, 4), 2.0 * _log_snr(tv) + 1.0)
                va = torch.full((4, 4), -0.5 * _log_snr(ta) + 3.0)
                c.record(tv, vv, ta, va)
        assert c.computed_steps == exp_comp, f"{mode}: computed {c.computed_steps} != {exp_comp}"
        assert c.skipped_steps == exp_skip, f"{mode}: skipped {c.skipped_steps} != {exp_skip}"
        # Final step 15 must ALWAYS be computed
        assert 15 not in c.skip_set
        assert all(s not in c.skip_set for s in range(5))

    # Exact linear extrapolation check when coeff=1.0, max_ratio=10.0
    cfg_lin = StepCacheConfig(mode="custom", video_coeff=1.0, audio_coeff=1.0, max_ratio=10.0, skip_steps_16=frozenset({5}))
    c_lin = StepVelocityCache(cfg_lin, 16)
    for s in (3, 4):
        tv, ta = float(v_ts[s]), float(a_ts[s])
        c_lin.record(tv, torch.tensor([3.0 * _log_snr(tv) + 2.0]), ta, torch.tensor([-2.0 * _log_snr(ta) + 1.0]))
    tv5, ta5 = float(v_ts[5]), float(a_ts[5])
    vv5, va5 = c_lin.extrapolate(tv5, ta5)
    assert abs(float(vv5.item()) - (3.0 * _log_snr(tv5) + 2.0)) < 0.05
    assert abs(float(va5.item()) - (-2.0 * _log_snr(ta5) + 1.0)) < 0.05
    print("  [StepVelocityCache dense/s5/s8_safe/s8 + log-SNR math] PASS")


def test_sparse_attn_parity_and_protection() -> None:
    print("2. Verify SM89 Sol-Attn dense parity & audio/text/ref dense protection")
    torch.manual_seed(42)
    dev = torch.device("cuda")
    valid, S, Hq, Hkv, D = 2003, 2050, 64, 8, 128
    vid = 1792  # 14 * 128, so rows [1792..2003) are audio/text/ref

    q = torch.randn((1, Hq, valid, D), dtype=torch.bfloat16, device=dev)
    k = torch.randn((1, Hkv, valid, D), dtype=torch.bfloat16, device=dev)
    v = torch.randn((1, Hkv, valid, D), dtype=torch.bfloat16, device=dev)
    sinks = torch.randn((Hq,), dtype=torch.float32, device=dev)
    g_raw = torch.randn((S, Hq), dtype=torch.float32, device=dev)
    perm = torch.randperm(S, device=dev)

    ref = attention_with_sinks_and_gate_bhsd(q, k, v, sinks, g_raw, perm, valid)

    # 2a. Full dense mode (tau=-1000.0) must match cuDNN 9 to < 1e-3 rel_l2
    out_dense, dens = sparse_attention_with_sinks_and_gate_bhsd(
        q, k, v, sinks, g_raw, perm, valid, video_tokens=vid, tau=-1000.0, return_density=True
    )
    diff = (out_dense.float() - ref.float()).abs()
    rel = float(diff.norm() / ref.float().norm())
    assert dens == 1.0 and diff.max().item() < 0.05 and rel < 0.002, f"Dense parity failed: max={diff.max()}, rel={rel}"
    print(f"  [Dense parity tau=-1000] density=1.000 max_abs={diff.max().item():.5f} rel_l2={rel:.6f} PASS")

    # 2b. Aggressive sparsity (tau=0.0): non-video queries (seq pos in [vid..valid)) MUST still match cuDNN 9!
    out_sp, dens_sp = sparse_attention_with_sinks_and_gate_bhsd(
        q, k, v, sinks, g_raw, perm, valid, video_tokens=vid, tau=0.0, local_radius=1, return_density=True
    )
    # Find modality-sorted rows r where perm[r] in [vid, valid)
    non_vid_rows = (perm >= vid) & (perm < valid)
    diff_nv = (out_sp[non_vid_rows].float() - ref[non_vid_rows].float()).abs()
    rel_nv = float(diff_nv.norm() / ref[non_vid_rows].float().norm())
    assert diff_nv.max().item() < 0.05 and rel_nv < 0.002, f"Non-video protection failed: max={diff_nv.max()}, rel={rel_nv}"
    # Padding rows (perm >= valid) must be exact zero
    pad_rows = perm >= valid
    assert float(out_sp[pad_rows].abs().max().item()) == 0.0
    print(
        f"  [Audio/Text/Ref protection tau=0.0] total_density={dens_sp:.3f} "
        f"non_video_rel_l2={rel_nv:.6f} pad_max=0.0 PASS"
    )

    # 2c. Policy gating
    cfg = SparseAttnConfig.from_mode("sol_fast")
    assert not cfg.use_sparse(layer_idx=0, num_layers=40, step_idx=10, valid_tokens=30944)   # dense boundary
    assert not cfg.use_sparse(layer_idx=39, num_layers=40, step_idx=10, valid_tokens=30944)  # dense boundary
    assert not cfg.use_sparse(layer_idx=10, num_layers=40, step_idx=2, valid_tokens=30944)   # early step
    assert not cfg.use_sparse(layer_idx=10, num_layers=40, step_idx=10, valid_tokens=4096)   # short seq
    assert cfg.use_sparse(layer_idx=10, num_layers=40, step_idx=10, valid_tokens=30944)      # active!
    print("  [SparseAttnConfig policy gating] PASS")


if __name__ == "__main__":
    test_step_cache()
    test_sparse_attn_parity_and_protection()
    print("\nALL PHASE 4 ACCELERATION TESTS PASSED!")
