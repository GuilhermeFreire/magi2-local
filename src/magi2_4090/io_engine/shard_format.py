"""4 KiB-aligned flat binary shard layout (.m2nvme) for MAGI-2 NVFP4 MoE heads.

Each MAGI-2 MoE layer (layers 2..37) has 16 independent MoE heads of 256 experts each:
  - W_gate_up.qweight: [256, 4096, 256] uint8          = 256 MiB (268,435,456 B)
  - W_gate_up.scales:  [256, 4096, 32]  float8_e4m3fn  =  32 MiB  (33,554,432 B)
  - W_down.qweight:    [256, 512, 1024] uint8          = 128 MiB (134,217,728 B)
  - W_down.scales:     [256, 512, 128]  float8_e4m3fn  =  16 MiB  (16,777,216 B)
  Total per head = 432 MiB (452,984,832 B), every sub-tensor aligned to 16 MiB (4096 x 4 KiB).

In 2-SSD striped mode:
  - Drive 0 holds even heads (0, 2, 4, 6, 8, 10, 12, 14) of every MoE layer
  - Drive 1 holds odd  heads (1, 3, 5, 7, 9, 11, 13, 15) of every MoE layer
In 1-SSD mode:
  - Drive 0 holds all 16 heads (0..15) of every MoE layer.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch

NUM_MOE_HEADS = 16
EXPERTS_PER_HEAD = 256
D_HEAD = 512
D_EXPERT = 2048

GU_Q_SHAPE = (EXPERTS_PER_HEAD, 2 * D_EXPERT, D_HEAD // 2)       # (256, 4096, 256)
GU_S_SHAPE = (EXPERTS_PER_HEAD, 2 * D_EXPERT, D_HEAD // 16)      # (256, 4096, 32)
DN_Q_SHAPE = (EXPERTS_PER_HEAD, D_HEAD, D_EXPERT // 2)           # (256, 512, 1024)
DN_S_SHAPE = (EXPERTS_PER_HEAD, D_HEAD, D_EXPERT // 16)          # (256, 512, 128)

GU_Q_BYTES = 256 * 4096 * 256   # 268,435,456 (256 MiB)
GU_S_BYTES = 256 * 4096 * 32    #  33,554,432 ( 32 MiB)
DN_Q_BYTES = 256 * 512 * 1024   # 134,217,728 (128 MiB)
DN_S_BYTES = 256 * 512 * 128    #  16,777,216 ( 16 MiB)

HEAD_LAYOUT_NVFP4 = {
    "gu_q": (0, GU_Q_BYTES, GU_Q_SHAPE, torch.uint8),
    "gu_s": (GU_Q_BYTES, GU_S_BYTES, GU_S_SHAPE, torch.float8_e4m3fn),
    "dn_q": (GU_Q_BYTES + GU_S_BYTES, DN_Q_BYTES, DN_Q_SHAPE, torch.uint8),
    "dn_s": (GU_Q_BYTES + GU_S_BYTES + DN_Q_BYTES, DN_S_BYTES, DN_S_SHAPE, torch.float8_e4m3fn),
}

HEAD_BYTES_NVFP4 = GU_Q_BYTES + GU_S_BYTES + DN_Q_BYTES + DN_S_BYTES  # 452,984,832 (432 MiB)
assert HEAD_BYTES_NVFP4 == 432 * 1024 * 1024
assert HEAD_BYTES_NVFP4 % 4096 == 0


def slice_head_nvfp4(
    flat_u8: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy view of a contiguous 432 MiB uint8 buffer as (gu_q, gu_s, dn_q, dn_s)."""
    off0 = 0
    off1 = off0 + GU_Q_BYTES
    off2 = off1 + GU_S_BYTES
    off3 = off2 + DN_Q_BYTES
    off4 = off3 + DN_S_BYTES
    gu_q = flat_u8[off0:off1].view(GU_Q_SHAPE)
    gu_s = flat_u8[off1:off2].view(torch.float8_e4m3fn).view(GU_S_SHAPE)
    dn_q = flat_u8[off2:off3].view(DN_Q_SHAPE)
    dn_s = flat_u8[off3:off4].view(torch.float8_e4m3fn).view(DN_S_SHAPE)
    return gu_q, gu_s, dn_q, dn_s


@dataclass(frozen=True)
class HeadLocation:
    drive_idx: int
    file_path: str
    file_offset: int
    nbytes: int = HEAD_BYTES_NVFP4


@dataclass
class NVMeStoreManifest:
    """Maps every (layer_idx, head_idx) to its drive, file path, and 4 KiB-aligned byte offset."""

    drive_dirs: List[str]
    head_bytes: int
    global_gain: float
    # Keyed by (layer_idx, head_idx)
    locations: Dict[Tuple[int, int], HeadLocation]

    @property
    def num_drives(self) -> int:
        return len(self.drive_dirs)

    def validate(self, *, strict_paths: bool = True) -> None:
        if not self.drive_dirs or len(self.drive_dirs) > 8:
            raise ValueError(f"Invalid drive_dirs count: {len(self.drive_dirs)} (expected 1..8)")
        if self.head_bytes <= 0 or (self.head_bytes % 4096) != 0:
            raise ValueError(f"Invalid head_bytes={self.head_bytes} (must be positive and 4 KiB aligned)")
        if not math.isfinite(self.global_gain) or self.global_gain <= 0.0:
            raise ValueError(f"Invalid global_gain={self.global_gain}")
        resolved_drives = [Path(d).resolve() for d in self.drive_dirs]
        for (layer_idx, head_idx), loc in self.locations.items():
            if not (0 <= loc.drive_idx < len(self.drive_dirs)):
                raise ValueError(f"Head ({layer_idx},{head_idx}) invalid drive_idx={loc.drive_idx}")
            if loc.nbytes != self.head_bytes:
                raise ValueError(
                    f"Head ({layer_idx},{head_idx}) nbytes={loc.nbytes} != manifest head_bytes={self.head_bytes}"
                )
            if loc.file_offset < 0 or (loc.file_offset % 4096) != 0:
                raise ValueError(f"Head ({layer_idx},{head_idx}) invalid file_offset={loc.file_offset}")
            if strict_paths:
                resolved_file = Path(loc.file_path).resolve()
                allowed_dir = resolved_drives[loc.drive_idx]
                if not resolved_file.is_relative_to(allowed_dir):
                    raise ValueError(
                        f"Head ({layer_idx},{head_idx}) file_path '{loc.file_path}' escapes drive dir '{allowed_dir}'"
                    )

    def save(self, path: str | Path) -> None:
        self.validate(strict_paths=False)
        payload = {
            "drive_dirs": self.drive_dirs,
            "head_bytes": self.head_bytes,
            "global_gain": self.global_gain,
            "locations": {
                f"{layer}:{head}": {
                    "drive_idx": loc.drive_idx,
                    "file_path": loc.file_path,
                    "file_offset": loc.file_offset,
                    "nbytes": loc.nbytes,
                }
                for (layer, head), loc in self.locations.items()
            },
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NVMeStoreManifest":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        locs: Dict[Tuple[int, int], HeadLocation] = {}
        for key, entry in payload["locations"].items():
            layer_s, head_s = key.split(":")
            locs[(int(layer_s), int(head_s))] = HeadLocation(
                drive_idx=int(entry["drive_idx"]),
                file_path=str(entry["file_path"]),
                file_offset=int(entry["file_offset"]),
                nbytes=int(entry["nbytes"]),
            )
        manifest = cls(
            drive_dirs=list(payload["drive_dirs"]),
            head_bytes=int(payload["head_bytes"]),
            global_gain=float(payload.get("global_gain", 1024.0)),
            locations=locs,
        )
        manifest.validate(strict_paths=True)
        return manifest

    @classmethod
    def build_striped_layout(
        cls,
        drive_dirs: List[str],
        moe_layers: List[int],
        num_heads: int = NUM_MOE_HEADS,
        head_bytes: int = HEAD_BYTES_NVFP4,
        global_gain: float = 1024.0,
    ) -> "NVMeStoreManifest":
        """Standard striped layout: 1 file per (layer, drive) holding that drive's heads."""
        num_drives = len(drive_dirs)
        if num_drives < 1:
            raise ValueError("drive_dirs must contain at least 1 directory")
        locs: Dict[Tuple[int, int], HeadLocation] = {}
        for layer in moe_layers:
            drive_slot_counts = [0] * num_drives
            for head in range(num_heads):
                d = head % num_drives
                slot = drive_slot_counts[d]
                drive_slot_counts[d] += 1
                fpath = str(Path(drive_dirs[d]) / f"layer_{layer:02d}_d{d}.m2nvme")
                locs[(layer, head)] = HeadLocation(
                    drive_idx=d,
                    file_path=fpath,
                    file_offset=slot * head_bytes,
                    nbytes=head_bytes,
                )
        return cls(
            drive_dirs=list(drive_dirs),
            head_bytes=head_bytes,
            global_gain=global_gain,
            locations=locs,
        )
