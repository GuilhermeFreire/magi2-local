"""SM89 Triton kernels for MAGI-2 (NVFP4 unpack, fused ops, grouped MoE, Sol-Attn)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def ensure_writable_triton_cache() -> None:
    """Use Triton's default ~/.triton cache unless unwritable (e.g. sandbox), falling back to a 0700 user temp dir."""
    if os.environ.get("TRITON_CACHE_DIR"):
        return
    default_dir = Path.home() / ".triton" / "cache"
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        probe = default_dir / f".probe_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
        return
    except OSError:
        pass
    fallback = Path(tempfile.gettempdir()) / f"triton_cache_{os.getuid()}"
    fallback.mkdir(parents=True, exist_ok=True)
    os.chmod(fallback, 0o700)
    os.environ["TRITON_CACHE_DIR"] = str(fallback)


ensure_writable_triton_cache()
