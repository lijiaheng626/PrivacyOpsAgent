from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

from PIL import Image, ImageDraw, ImageFilter

from .common import Box, assert_workspace_path, file_sha256


def _expanded_box(box: Sequence[int], width: int, height: int, scale: float = 1.18) -> Box:
    x, y, bw, bh = map(int, box)
    cx, cy = x + bw / 2, y + bh / 2
    nw, nh = bw * scale, bh * scale
    x1, y1 = max(0, int(cx - nw / 2)), max(0, int(cy - nh / 2))
    x2, y2 = min(width, int(cx + nw / 2)), min(height, int(cy + nh / 2))
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def apply_face_protection(
    source: Path,
    destination: Path,
    boxes: Sequence[Sequence[int]],
    mode: str,
    strength: int,
) -> Dict[str, Any]:
    source = assert_workspace_path(Path(source))
    destination = assert_workspace_path(Path(destination))
    if mode not in {"blur", "pixelate", "solid"}:
        raise ValueError("非法保护方式")
    if not (5 <= int(strength) <= 61):
        raise ValueError("保护强度必须在 5 到 61 之间")
    if len(boxes) > 100:
        raise ValueError("单张图片最多处理 100 个人脸区域")

    with Image.open(source) as loaded:
        image = loaded.convert("RGB")
    width, height = image.size
    processed: List[List[int]] = []

    for raw_box in boxes:
        x, y, bw, bh = _expanded_box(raw_box, width, height)
        region = image.crop((x, y, x + bw, y + bh))
        if mode == "blur":
            radius = max(3, int(strength) // 2)
            protected = region.filter(ImageFilter.GaussianBlur(radius=radius))
        elif mode == "pixelate":
            block = max(4, int(strength) // 2)
            small_w, small_h = max(1, bw // block), max(1, bh // block)
            protected = region.resize((small_w, small_h), Image.Resampling.BILINEAR).resize(
                (bw, bh), Image.Resampling.NEAREST
            )
        else:
            protected = Image.new("RGB", (bw, bh), color=(17, 24, 39))

        mask = Image.new("L", (bw, bh), 0)
        draw = ImageDraw.Draw(mask)
        draw.ellipse((0, 0, bw - 1, bh - 1), fill=255)
        if mode != "solid":
            mask = mask.filter(ImageFilter.GaussianBlur(radius=max(2, min(bw, bh) // 20)))
        image.paste(protected, (x, y), mask)
        processed.append([x, y, bw, bh])

    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=True)
    protected_area = sum(bw * bh for _, _, bw, bh in processed)
    return {
        "source_path": str(source),
        "source_sha256": file_sha256(source),
        "output_path": str(destination),
        "output_sha256": file_sha256(destination),
        "processed_faces": len(processed),
        "boxes": processed,
        "mode": mode,
        "strength": int(strength),
        "protected_area_ratio": round(min(1.0, protected_area / max(1, width * height)), 5),
    }
