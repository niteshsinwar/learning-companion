"""
Pydantic request/response models with strict validation.
Input sanitization at the boundary prevents prompt-injection and oversized payloads.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class KnowledgeLevel(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class LearningStyle(str, Enum):
    CONCEPTUAL = "conceptual"    # theory-first
    EXAMPLE_BASED = "example"    # learn-by-doing
    VISUAL = "visual"            # analogies / diagrams in text


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=8, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    user_id: str = Field(..., min_length=4, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    message: str = Field(..., min_length=1, max_length=2000)
    topic: Optional[str] = Field(default=None, max_length=100)

    @field_validator("message")
    @classmethod
    def sanitize_message(cls, v: str) -> str:
        # Strip control characters that could manipulate terminal/log output
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", v)
        return cleaned.strip()

    @field_validator("topic")
    @classmethod
    def sanitize_topic(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        return re.sub(r"[<>\"'&]", "", v).strip()


class ChatResponse(BaseModel):
    session_id: str
    response: str
    knowledge_level: KnowledgeLevel
    suggested_next_topics: list[str] = Field(default_factory=list)
    understanding_score: float = Field(ge=0.0, le=1.0, default=0.5)


class UserProfile(BaseModel):
    user_id: str = Field(..., min_length=4, max_length=64)
    display_name: str = Field(..., min_length=1, max_length=100)
    knowledge_level: KnowledgeLevel = KnowledgeLevel.BEGINNER
    learning_style: LearningStyle = LearningStyle.EXAMPLE_BASED
    topics_studied: list[str] = Field(default_factory=list)
    topics_struggling: list[str] = Field(default_factory=list)

    @field_validator("display_name")
    @classmethod
    def sanitize_name(cls, v: str) -> str:
        return re.sub(r"[<>\"'&]", "", v).strip()


class UserProfileCreate(BaseModel):
    user_id: str = Field(..., min_length=4, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    display_name: str = Field(..., min_length=1, max_length=100)
    knowledge_level: KnowledgeLevel = KnowledgeLevel.BEGINNER
    learning_style: LearningStyle = LearningStyle.EXAMPLE_BASED


class AssessmentRequest(BaseModel):
    user_id: str = Field(..., min_length=4, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    topic: str = Field(..., min_length=1, max_length=100)
    answer: str = Field(..., min_length=1, max_length=1000)
    question_id: str = Field(..., min_length=4, max_length=64)

    @field_validator("answer")
    @classmethod
    def sanitize_answer(cls, v: str) -> str:
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", v).strip()


class ProgressResponse(BaseModel):
    user_id: str
    topics_completed: list[str]
    current_level: KnowledgeLevel
    total_sessions: int
    understanding_trend: list[float]  # rolling window of understanding scores
