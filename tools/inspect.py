from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from PIL import ExifTags, Image

from app.config import ALLOWED_FORMATS, MAX_IMAGE_PIXELS
from .common import assert_workspace_path


def inspect_media(path: Path) -> Dict[str, Any]:
    path = assert_workspace_path(Path(path))
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        if image.format not in ALLOWED_FORMATS:
            raise ValueError(f"不支持的图片格式：{image.format}")
        width, height = image.size
        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError(f"图片像素过大：{width}x{height}")
        exif = image.getexif()
        named = {ExifTags.TAGS.get(key, str(key)): value for key, value in exif.items()}
        has_gps = "GPSInfo" in named
        return {
            "format": image.format,
            "mode": image.mode,
            "width": width,
            "height": height,
            "megapixels": round(width * height / 1_000_000, 3),
            "metadata": {
                "exif_count": len(exif),
                "has_gps": has_gps,
                "sensitive_fields": sorted(
                    key for key in named if key in {"GPSInfo", "Make", "Model", "DateTime", "DateTimeOriginal", "Software", "Artist"}
                ),
            },
        }
