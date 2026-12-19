from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List

import cv2

from .common import Box, assert_workspace_path


def _iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _deduplicate_boxes(boxes: Iterable[Box], threshold: float = 0.35) -> List[Box]:
    result: List[Box] = []
    for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
        if all(_iou(box, existing) < threshold for existing in result):
            result.append(box)
    return sorted(result, key=lambda item: (item[1], item[0]))


def detect_faces(path: Path) -> Dict[str, Any]:
    path = assert_workspace_path(Path(path))
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("OpenCV 无法读取图片")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    h, w = gray.shape[:2]
    min_side = max(24, min(w, h) // 20)

    cascade_root = Path(cv2.data.haarcascades)
    frontal = cv2.CascadeClassifier(str(cascade_root / "haarcascade_frontalface_default.xml"))
    profile = cv2.CascadeClassifier(str(cascade_root / "haarcascade_profileface.xml"))
    if frontal.empty() or profile.empty():
        raise RuntimeError("OpenCV 内置人脸检测器不可用")

    boxes: List[Box] = [
        tuple(map(int, box))
        for box in frontal.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    ]
    boxes.extend(
        tuple(map(int, box))
        for box in profile.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(min_side, min_side))
    )
    flipped = cv2.flip(gray, 1)
    for x, y, bw, bh in profile.detectMultiScale(flipped, scaleFactor=1.12, minNeighbors=5, minSize=(min_side, min_side)):
        boxes.append((w - int(x) - int(bw), int(y), int(bw), int(bh)))

    boxes = _deduplicate_boxes(boxes)
    return {
        "count": len(boxes),
        "boxes": [list(box) for box in boxes],
        "detector": "OpenCV Haar frontal+profile",
        "image_size": [w, h],
    }
