"""Checkpoint on disk: `ckpt: {source: local, path: runs/ckpts/<name>}` (a dir under runs/, which the containers mount)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ...core.errors import EvalError
from ...core.interfaces import CkptSource, ResolvedCkpt
from ...core.registry import REGISTRY


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def origin_of(ckpt: Path, root: Path, **extra) -> dict:
    """What identifies a checkpoint dir in results.json: its path, the config.json hash and the weights' size and hash (a
    retrain of the same architecture keeps config.json and the size; about 1 s per GB to hash)."""
    weights = ckpt / "model.safetensors"
    return {**extra, "path": str(ckpt.relative_to(root)), "config_sha256": sha256(ckpt / "config.json"),
            "model_bytes": weights.stat().st_size if weights.is_file() else None,
            "model_sha256": sha256(weights) if weights.is_file() else None}


@REGISTRY.register("ckpt", "local")
class LocalCkpt(CkptSource):
    def __init__(self, spec, params):
        if "path" not in params:
            raise EvalError("ckpt local: needs `path`")
        self.spec, self.path = spec, Path(params["path"])

    def resolve(self):
        root = self.spec.root
        ckpt = (self.path if self.path.is_absolute() else root / self.path).resolve()
        if not ckpt.is_relative_to(root / "runs"):          # the containers see the repo (ro) and runs/ (rw) only
            raise EvalError(f"ckpt {self.path}: not under {root / 'runs'}")
        if not (ckpt / "config.json").is_file():
            raise EvalError(f"ckpt {self.path}: no config.json in {ckpt}")
        return ResolvedCkpt(str(ckpt), origin_of(ckpt, root, source="local"))
