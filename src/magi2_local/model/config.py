"""Configuration dataclasses for MAGI-2 architecture and RTX 4090 runtime."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class MHCConfig:
    num_stream: int = 4


@dataclass
class MoEConfig:
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    num_heads: int = 16
    moe_layers: List[int] = field(default_factory=lambda: list(range(2, 38)))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    split_merge_intermediate_size: Optional[int] = 8192


@dataclass
class Magi2ModelConfig:
    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    intermediate_size: int = 16384
    mm_layers: List[int] = field(default_factory=lambda: [0, 1, 38, 39])
    use_multimodal_rope: bool = True
    mhc_config: MHCConfig = field(default_factory=MHCConfig)
    moe_config: MoEConfig = field(default_factory=MoEConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "Magi2ModelConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if "arch_config" in raw:
            raw = raw["arch_config"]
        mhc = MHCConfig(**raw.get("mhc_config", {}))
        moe = MoEConfig(**raw.get("moe_config", {}))
        return cls(
            num_layers=raw["num_layers"],
            hidden_size=raw["hidden_size"],
            head_dim=raw["head_dim"],
            num_heads_q=raw["num_heads_q"],
            num_heads_kv=raw["num_heads_kv"],
            video_in_channels=raw["video_in_channels"],
            audio_in_channels=raw["audio_in_channels"],
            text_in_channels=raw["text_in_channels"],
            intermediate_size=raw["intermediate_size"],
            mm_layers=list(raw["mm_layers"]),
            use_multimodal_rope=bool(raw.get("use_multimodal_rope", True)),
            mhc_config=mhc,
            moe_config=moe,
        )
