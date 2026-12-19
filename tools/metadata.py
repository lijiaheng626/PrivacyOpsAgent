from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from PIL import Image

from .common import assert_workspace_path, file_sha256


def prepare_private_copy(source: Path, destination: Path) -> Dict[str, Any]:
    source = assert_workspace_path(Path(source))
    destination = assert_workspace_path(Path(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        clean = image.convert("RGB")
        clean.save(destination, format="PNG", optimize=True)
    return {
        "source_path": str(source),
        "source_sha256": file_sha256(source),
        "output_path": str(destination),
        "output_sha256": file_sha256(destination),
        "metadata_removed": True,
        "output_format": "PNG",
    }


def strip_metadata(source: Path, destination: Path) -> Dict[str, Any]:
    """Alias for prepare_private_copy used by the Agent tool registry."""
    return prepare_private_copy(source, destination)
