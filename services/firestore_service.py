"""
Firestore persistence layer for user profiles, session history, and learning progress.

All reads/writes go through this service so the rest of the app remains
database-agnostic and testable with mocks.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from google.cloud import firestore
from google.cloud.firestore_v1.async_client import AsyncClient

from config import Settings
from models import KnowledgeLevel, LearningStyle, UserProfile

logger = logging.getLogger(__name__)


class FirestoreService:
    """Async Firestore wrapper for all Learning Companion data."""

    def __init__(self, settings: Settings) -> None:
        # Async client reuses a single gRPC connection — important for Cloud Run
        # where cold-start latency must be minimised
        self._db: AsyncClient = firestore.AsyncClient(project=settings.project_id)
        self._users = settings.users_collection
        self._sessions = settings.sessions_collection
        self._progress = settings.progress_collection
        self._max_turns = settings.max_history_turns
        logger.info("FirestoreService initialised")

    # ── User profile ──────────────────────────────────────────────────────────

    async def get_user_profile(self, user_id: str) -> Optional[UserProfile]:
        doc = await self._db.collection(self._users).document(user_id).get()
        if not doc.exists:
            return None
        data = doc.to_dict()
        return UserProfile(**data)

    async def create_user_profile(self, profile: UserProfile) -> None:
        await self._db.collection(self._users).document(profile.user_id).set(
            profile.model_dump(),
            merge=False,
        )
        logger.info("User profile created", extra={"user_id": profile.user_id})

    async def update_user_profile(self, user_id: str, updates: dict) -> None:
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        await self._db.collection(self._users).document(user_id).update(updates)

    async def update_knowledge_level(self, user_id: str, level: KnowledgeLevel) -> None:
        await self.update_user_profile(user_id, {"knowledge_level": level.value})
        logger.info("Knowledge level updated", extra={"user_id": user_id, "level": level.value})

    async def add_struggling_topic(self, user_id: str, topic: str) -> None:
        await self._db.collection(self._users).document(user_id).update(
            {"topics_struggling": firestore.ArrayUnion([topic])}
        )

    async def mark_topic_studied(self, user_id: str, topic: str) -> None:
        await self._db.collection(self._users).document(user_id).update(
            {
                "topics_studied": firestore.ArrayUnion([topic]),
                # Remove from struggling once mastered
                "topics_struggling": firestore.ArrayRemove([topic]),
            }
        )

    # ── Conversation history ──────────────────────────────────────────────────

    async def append_turn(self, session_id: str, user_msg: str, model_msg: str) -> None:
        """
        Append a conversation turn using Firestore array union.
        Bounded to max_history_turns by a separate compaction write to prevent
        unbounded document growth (Firestore document limit is 1 MiB).
        """
        ref = self._db.collection(self._sessions).document(session_id)
        turn = {
            "user": user_msg,
            "model": model_msg,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        await ref.set(
            {"turns": firestore.ArrayUnion([turn]), "updated_at": turn["ts"]},
            merge=True,
        )
        await self._compact_if_needed(ref)

    async def _compact_if_needed(self, ref) -> None:
        """Trim history to the last max_history_turns turns to keep documents small."""
        doc = await ref.get()
        if not doc.exists:
            return
        turns = doc.to_dict().get("turns", [])
        if len(turns) > self._max_turns:
            await ref.update({"turns": turns[-self._max_turns :]})

    async def get_history(self, session_id: str) -> list[dict]:
        doc = await self._db.collection(self._sessions).document(session_id).get()
        if not doc.exists:
            return []
        return doc.to_dict().get("turns", [])

    # ── Learning progress ─────────────────────────────────────────────────────

    async def record_understanding_score(self, user_id: str, score: float) -> None:
        """Append understanding score for trend analysis (rolling window)."""
        ref = self._db.collection(self._progress).document(user_id)
        await ref.set(
            {
                "scores": firestore.ArrayUnion([round(score, 3)]),
                "total_sessions": firestore.Increment(1),
                "last_updated": datetime.now(timezone.utc).isoformat(),
            },
            merge=True,
        )

    async def get_progress(self, user_id: str) -> dict:
        doc = await self._db.collection(self._progress).document(user_id).get()
        if not doc.exists:
            return {"scores": [], "total_sessions": 0}
        return doc.to_dict()
