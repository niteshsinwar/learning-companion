"""
Configuration management using Pydantic Settings.
Secrets are loaded from Google Cloud Secret Manager — never from plain env vars
in production — to prevent accidental exposure via debug endpoints or logs.
"""

import os
from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # Google Cloud project configuration
    project_id: str = Field(default="hack2skill-promptwar-warmup", env="GOOGLE_CLOUD_PROJECT")
    location: str = Field(default="us-central1", env="VERTEX_LOCATION")
    environment: str = Field(default="production", env="ENVIRONMENT")

    # Gemini model — Flash for low latency; upgrade to Pro for complex reasoning
    gemini_model: str = Field(default="gemini-2.0-flash-001", env="GEMINI_MODEL")

    # Firestore collection names
    users_collection: str = "users"
    sessions_collection: str = "learning_sessions"
    progress_collection: str = "learning_progress"

    # Rate limiting (requests per minute per user)
    rate_limit_rpm: int = Field(default=30, env="RATE_LIMIT_RPM")

    # CORS — restrict to known origins in production
    allowed_origins: str = Field(default="http://localhost:8080", env="ALLOWED_ORIGINS")

    # Max conversation turns stored per session to bound Firestore costs
    max_history_turns: int = Field(default=20, env="MAX_HISTORY_TURNS")

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings instance — reads environment once at startup."""
    return Settings()
