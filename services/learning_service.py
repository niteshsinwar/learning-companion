"""
Adaptive learning orchestration layer.

Sits between the API routes and the AI/persistence services.
Owns the business logic for personalization: scoring understanding,
detecting confusion, escalating/de-escalating difficulty, and
suggesting next topics.
"""

from __future__ import annotations

import logging
from typing import AsyncGenerator

from typing import TYPE_CHECKING
from models import KnowledgeLevel, ChatResponse
from services.gemini_service import GeminiService
from services.firestore_service import FirestoreService
from services.rag_service import RAGService
from services.analytics_service import AnalyticsService

logger = logging.getLogger(__name__)

# Topic dependency graph — determines sensible "next topic" suggestions.
# Kept simple and flat; extend per-domain as needed.
_TOPIC_GRAPH: dict[str, list[str]] = {
    "variables": ["data types", "operators", "functions"],
    "data types": ["type conversion", "operators"],
    "functions": ["recursion", "closures", "higher-order functions"],
    "loops": ["recursion", "list comprehensions", "generators"],
    "classes": ["inheritance", "polymorphism", "design patterns"],
    "recursion": ["dynamic programming", "divide and conquer"],
    "algorithms": ["sorting", "searching", "graph traversal"],
    "sorting": ["time complexity", "space complexity"],
    "machine learning": ["neural networks", "feature engineering", "model evaluation"],
}

# Phrases that signal the user is confused — used for understanding score heuristics
_CONFUSION_SIGNALS = [
    "i don't understand",
    "confused",
    "not clear",
    "can you explain again",
    "what do you mean",
    "i'm lost",
    "doesn't make sense",
    "clarify",
]

# Signals that understanding is high
_CONFIDENCE_SIGNALS = [
    "i understand",
    "that makes sense",
    "got it",
    "clear now",
    "i see",
    "makes sense",
    "thanks",
]


def _estimate_understanding(message: str) -> float:
    """
    Heuristic understanding score [0, 1] derived from the user's message text.
    Complements model-based assessment without requiring an extra API call.
    """
    lower = message.lower()
    confusion_hits = sum(1 for s in _CONFUSION_SIGNALS if s in lower)
    confidence_hits = sum(1 for s in _CONFIDENCE_SIGNALS if s in lower)

    if confusion_hits > 0 and confidence_hits == 0:
        return max(0.2, 0.5 - (confusion_hits * 0.1))
    if confidence_hits > 0 and confusion_hits == 0:
        return min(0.95, 0.6 + (confidence_hits * 0.1))
    return 0.5  # Neutral — no strong signal


def _suggest_next_topics(current_topic: str, studied: list[str]) -> list[str]:
    """Return up to 3 logical follow-on topics the user hasn't studied yet."""
    candidates = _TOPIC_GRAPH.get(current_topic.lower(), [])
    unseen = [t for t in candidates if t not in studied]
    return unseen[:3]


def _should_advance_level(scores: list[float]) -> bool:
    """Advance level when the last 5 understanding scores average above 0.8."""
    recent = scores[-5:] if len(scores) >= 5 else scores
    return len(recent) >= 3 and (sum(recent) / len(recent)) > 0.8


def _should_regress_level(scores: list[float]) -> bool:
    """Step back level when the last 5 scores average below 0.35 — user is overwhelmed."""
    recent = scores[-5:] if len(scores) >= 5 else scores
    return len(recent) >= 3 and (sum(recent) / len(recent)) < 0.35


_LEVEL_ORDER = [KnowledgeLevel.BEGINNER, KnowledgeLevel.INTERMEDIATE, KnowledgeLevel.ADVANCED]


class LearningService:
    """Coordinates AI responses with adaptive personalization, RAG grounding, and analytics."""

    def __init__(
        self,
        gemini: GeminiService,
        firestore: FirestoreService,
        rag: RAGService | None = None,
        analytics: AnalyticsService | None = None,
        bigquery=None,
        language=None,
    ) -> None:
        self._gemini = gemini
        self._firestore = firestore
        self._rag = rag
        self._analytics = analytics
        self._bigquery = bigquery
        self._language = language

    async def process_message_stream(
        self,
        session_id: str,
        user_id: str,
        message: str,
        topic: str | None,
    ) -> AsyncGenerator[str, None]:
        """
        Stream tokens back to the client while asynchronously updating
        the user profile and progress in Firestore after the response completes.
        RAG context is prepended to the message so Gemini answers from verified material.
        """
        profile = await self._firestore.get_user_profile(user_id)
        if profile is None:
            # Graceful degradation: unknown users get a default beginner profile
            from models import UserProfile
            profile = UserProfile(user_id=user_id, display_name="Learner")

        history = await self._firestore.get_history(session_id)

        # Use Cloud Natural Language sentiment analysis when available (richer signal)
        # Falls back to keyword heuristics so the service is never blocked on NLP failures
        if self._language:
            try:
                sentiment = self._language.analyse_sentiment(message)
                understanding_score = self._language.sentiment_to_understanding(sentiment)
            except Exception:
                understanding_score = _estimate_understanding(message)
        else:
            understanding_score = _estimate_understanding(message)

        # Augment message with retrieved reference context (RAG)
        rag_context = ""
        if self._rag:
            rag_context = await self._rag.retrieve_context(message)

        augmented_message = f"{rag_context}{message}" if rag_context else message

        full_response_parts: list[str] = []

        async for token in self._gemini.send_message_stream(
            session_id=session_id,
            message=augmented_message,
            knowledge_level=profile.knowledge_level,
            learning_style=profile.learning_style,
            topics_struggling=profile.topics_struggling,
            history=history,
        ):
            full_response_parts.append(token)
            yield token

        full_response = "".join(full_response_parts)

        # Stream event to BigQuery for longitudinal analytics (non-blocking)
        if self._bigquery:
            self._bigquery.stream_event(
                event_type="CHAT_MESSAGE",
                user_id=user_id,
                session_id=session_id,
                topic=topic,
                knowledge_level=profile.knowledge_level.value,
                understanding_score=understanding_score,
                message_length=len(message),
            )

        # Emit analytics event (non-blocking — Pub/Sub publish is fire-and-forget)
        if self._analytics:
            self._analytics.track_message(
                user_id=user_id,
                session_id=session_id,
                topic=topic,
                message_length=len(message),
                understanding_score=understanding_score,
                knowledge_level=profile.knowledge_level.value,
            )

        # Fire-and-forget persistence — do not await to avoid blocking the stream
        await self._persist_and_adapt(
            user_id=user_id,
            session_id=session_id,
            user_msg=message,
            model_msg=full_response,
            topic=topic,
            profile=profile,
            understanding_score=understanding_score,
        )

    async def _persist_and_adapt(
        self,
        user_id: str,
        session_id: str,
        user_msg: str,
        model_msg: str,
        topic: str | None,
        profile,
        understanding_score: float,
    ) -> None:
        """Persist the turn and adjust the learner profile based on understanding signals."""
        await self._firestore.append_turn(session_id, user_msg, model_msg)
        await self._firestore.record_understanding_score(user_id, understanding_score)

        if topic:
            if understanding_score >= 0.7:
                await self._firestore.mark_topic_studied(user_id, topic)
            elif understanding_score < 0.4:
                await self._firestore.add_struggling_topic(user_id, topic)

        # Adaptive level adjustment based on rolling understanding trend
        progress = await self._firestore.get_progress(user_id)
        scores = progress.get("scores", [])
        current_idx = _LEVEL_ORDER.index(profile.knowledge_level)

        if _should_advance_level(scores) and current_idx < len(_LEVEL_ORDER) - 1:
            new_level = _LEVEL_ORDER[current_idx + 1]
            await self._firestore.update_knowledge_level(user_id, new_level)
            logger.info("Level advanced", extra={"user_id": user_id, "level": new_level.value})

        elif _should_regress_level(scores) and current_idx > 0:
            new_level = _LEVEL_ORDER[current_idx - 1]
            await self._firestore.update_knowledge_level(user_id, new_level)
            logger.info("Level regressed", extra={"user_id": user_id, "level": new_level.value})

    async def get_chat_response(
        self,
        session_id: str,
        user_id: str,
        message: str,
        topic: str | None,
    ) -> ChatResponse:
        """Non-streaming chat — used when the client does not support SSE."""
        profile = await self._firestore.get_user_profile(user_id)
        if profile is None:
            from models import UserProfile
            profile = UserProfile(user_id=user_id, display_name="Learner")

        history = await self._firestore.get_history(session_id)
        understanding_score = _estimate_understanding(message)

        rag_context = ""
        if self._rag:
            rag_context = await self._rag.retrieve_context(message)
        augmented_message = f"{rag_context}{message}" if rag_context else message

        response_text = await self._gemini.send_message(
            session_id=session_id,
            message=augmented_message,
            knowledge_level=profile.knowledge_level,
            learning_style=profile.learning_style,
            topics_struggling=profile.topics_struggling,
            history=history,
        )

        await self._persist_and_adapt(
            user_id=user_id,
            session_id=session_id,
            user_msg=message,
            model_msg=response_text,
            topic=topic,
            profile=profile,
            understanding_score=understanding_score,
        )

        suggestions = _suggest_next_topics(topic or "", profile.topics_studied)

        return ChatResponse(
            session_id=session_id,
            response=response_text,
            knowledge_level=profile.knowledge_level,
            suggested_next_topics=suggestions,
            understanding_score=understanding_score,
        )
