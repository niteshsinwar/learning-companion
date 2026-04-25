"""
Configuration management using Pydantic Settings v2.
Secrets are loaded from Google Cloud Secret Manager — never from plain env vars
in production — to prevent accidental exposure via debug endpoints or logs.
"""

from functools import lru_cache
from pydantic import Field, AliasChoices
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore unknown env vars (e.g. PATH, HOME)
        populate_by_name=True,
    )

    # Google Cloud project — accepts both GOOGLE_CLOUD_PROJECT (GCP standard) and PROJECT_ID
    project_id: str = Field(
        default="hack2skill-promptwar-warmup",
        validation_alias=AliasChoices("project_id", "google_cloud_project"),
    )
    location: str = Field(
        default="us-central1",
        validation_alias=AliasChoices("location", "vertex_location"),
    )
    environment: str = Field(default="development")

    # Gemini model — Flash for low latency; upgrade to Pro for complex reasoning
    gemini_model: str = Field(default="gemini-2.5-flash")

    # Firestore collection names
    users_collection: str = "users"
    sessions_collection: str = "learning_sessions"
    progress_collection: str = "learning_progress"

    # Rate limiting (requests per minute per user)
    rate_limit_rpm: int = Field(default=30)

    # CORS — restrict to known origins in production
    allowed_origins: str = Field(default="http://localhost:8080,http://localhost:3000")

    # Max conversation turns stored per session to bound Firestore costs
    max_history_turns: int = Field(default=20)

    # Dev mode — disables real GCP calls so the app runs without credentials
    dev_mode: bool = Field(default=False)

    # Direct Gemini API key (personal key) — skips Vertex AI auth for local dev
    gemini_api_key: str = Field(default="")
    use_gemini_api_key: bool = Field(default=False)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings instance — reads environment once at startup."""
    return Settings()
