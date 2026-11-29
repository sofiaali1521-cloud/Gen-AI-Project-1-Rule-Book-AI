"""Runtime configuration for StudyMate AI loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


class Settings:
    """Centralized settings for StudyMate AI."""

    APP_NAME: str = "StudyMate AI"
    APP_VERSION: str = "1.0.0"

    BASE_DIR: Path = BASE_DIR
    BACKEND_DIR: Path = BASE_DIR / "backend"
    FRONTEND_DIR: Path = BASE_DIR / "frontend"
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    VECTOR_DB_DIR: Path = BASE_DIR / "vector_db"

    # Gemini API configuration (kept strictly server-side)
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    GEMINI_FALLBACK_MODEL: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    GEMINI_EMBEDDING_MODEL: str = (
        os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"
    )
    EMBEDDING_DIMENSION: int = _int_env("EMBEDDING_DIMENSION", 768)
    GEMINI_TIMEOUT_MS: int = _int_env("GEMINI_TIMEOUT_MS", 45000)

    # Server & upload limits
    HOST: str = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
    PORT: int = _int_env("PORT", 8000)
    MAX_FILE_SIZE_MB: int = _int_env("MAX_FILE_SIZE_MB", 15)
    MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
    ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt"})

    # RAG chunking & retrieval tuning
    CHUNK_SIZE: int = _int_env("CHUNK_SIZE", 900)
    CHUNK_OVERLAP: int = _int_env("CHUNK_OVERLAP", 180)
    TOP_K_RESULTS: int = _int_env("TOP_K_RESULTS", 6)
    MIN_RELEVANCE_SCORE: float = 0.28

    # Sliding-window rate limiting
    RATE_LIMIT_REQUESTS: int = _int_env("RATE_LIMIT_REQUESTS", 30)
    RATE_LIMIT_WINDOW_SECONDS: int = _int_env("RATE_LIMIT_WINDOW_SECONDS", 60)

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required storage directories if missing."""
        cls.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        cls.VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
