"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for OCR, Vision LM, workflow registry, and database."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(default="sqlite:///./digitization.db")

    ocr_engine: Literal["auto", "tesseract", "paddle", "rapidocr", "pdftext"] = Field(
        default="auto"
    )
    ocr_languages: str = Field(default="en")

    llm_provider: Literal["auto", "gemini", "openai", "ollama", "heuristic"] = Field(
        default="auto"
    )

    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash")

    openai_api_key: str | None = Field(default=None)
    openai_base_url: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")

    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="qwen2.5vl:7b")

    lm_studio_base_url: str = Field(default="http://127.0.0.1:1234/v1")
    lm_studio_chat_model: str = Field(default="")
    lm_studio_embedding_model: str = Field(default="")
    assistant_index_path: Path = Field(default=Path("data/assistant_index.sqlite3"))

    max_extraction_retries: int = Field(default=2, ge=0, le=5)
    min_classification_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    min_extraction_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    allow_general_fallback: bool = Field(default=True)

    workflows_dir: Path = Field(default=Path("workflows"))
    upload_dir: Path = Field(default=Path("data/uploads"))
    auto_export_excel: bool = Field(default=True)
    auto_export_files: bool = Field(default=True)
    excel_export_path: Path = Field(default=Path("data/exports/digitized_documents.xlsx"))
    files_export_dir: Path = Field(default=Path("data/exports/files"))
    excel_store_dir: Path = Field(default=Path("data/excel_store"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
