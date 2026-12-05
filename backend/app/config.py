import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def data_dir() -> Path:
    path = Path(env("MARGINALIA_DATA", str(ROOT / "data" / "store")))
    path.mkdir(parents=True, exist_ok=True)
    return path


SAMPLE_DIR = ROOT / "data" / "sample"
FRONTEND_DIST = ROOT / "frontend" / "dist"
MAX_UPLOAD_MB = int(env("MAX_UPLOAD_MB", "30"))
