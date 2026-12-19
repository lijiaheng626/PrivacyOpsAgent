from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

from app.config import WORKSPACES_DIR

Box = Tuple[int, int, int, int]


def assert_workspace_path(path: Path) -> Path:
    resolved = path.resolve()
    root = WORKSPACES_DIR.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("路径越界：工具只能访问项目 workspaces 目录")
    return resolved


def file_sha256(path: Path) -> str:
    resolved = assert_workspace_path(Path(path))
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
