"""ComfyUI path resolver for vendored Apache-2.0 HairDeck inference assets."""

from __future__ import annotations

import os
from pathlib import Path

import folder_paths


def root(*parts: str) -> str:
    base = Path(os.path.abspath(folder_paths.models_dir)) / "worldbuilding" / "hairdeck"
    return str(base.joinpath(*parts))


def data(*parts: str) -> str:
    return root("data", *parts)


def ckpt(*parts: str) -> str:
    return root("ckpt", *parts)


def weights(*parts: str) -> str:
    return root(*parts)
