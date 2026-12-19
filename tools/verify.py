from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from .common import assert_workspace_path, file_sha256
from .detect import detect_faces
from .inspect import inspect_media


def verify_privacy(original: Path, protected: Path, original_face_count: int) -> Dict[str, Any]:
    original = assert_workspace_path(Path(original))
    protected = assert_workspace_path(Path(protected))
    before = cv2.imread(str(original))
    after = cv2.imread(str(protected))
    if before is None or after is None:
        raise ValueError("无法读取验证图片")
    if before.shape != after.shape:
        after = cv2.resize(after, (before.shape[1], before.shape[0]))
    mean_change = float(np.mean(cv2.absdiff(before, after))) / 255.0
    redetection = detect_faces(protected)
    after_count = int(redetection["count"])
    if original_face_count:
        detection_reduction = max(0.0, 1.0 - after_count / original_face_count)
    else:
        detection_reduction = 0.0
    return {
        "original_path": str(original),
        "original_sha256": file_sha256(original),
        "protected_path": str(protected),
        "protected_sha256": file_sha256(protected),
        "original_face_count": int(original_face_count),
        "metadata_clean": inspect_media(protected)["metadata"]["exif_count"] == 0,
        "redetected_face_count": after_count,
        "face_detectability_reduction": round(detection_reduction, 4),
        "mean_visual_change": round(mean_change, 5),
        "proxy_only": True,
        "claim_boundary": "该指标仅反映 OpenCV 检测变化，不代表对任意身份识别模型的防护率。",
    }
