import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, SecretStr

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    gemini_api_key: SecretStr
    gemini_model: str


def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite",
    ).strip()

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured")

    if not model:
        raise ValueError("GEMINI_MODEL is not configured")

    return Settings(
        gemini_api_key=SecretStr(api_key),
        gemini_model=model,
    )
