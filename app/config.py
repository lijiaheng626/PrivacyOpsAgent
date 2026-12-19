from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WORKSPACES_DIR = BASE_DIR / "workspaces"
BENCHMARKS_DIR = BASE_DIR / "benchmarks"
STATIC_DIR = BASE_DIR / "app" / "static"
DB_PATH = DATA_DIR / "privacyops.db"
LOG_PATH = DATA_DIR / "privacyops.log"
PID_PATH = DATA_DIR / "privacyops.pid"

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
DEFAULT_TOOL_BUDGET = 8
AGENT_TOOL_BUDGET = 15
TOOL_TIMEOUT_SECONDS = 30

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def ensure_directories() -> None:
    for path in (DATA_DIR, WORKSPACES_DIR, BENCHMARKS_DIR, STATIC_DIR):
        path.mkdir(parents=True, exist_ok=True)
