"""
In-memory stubs for local development — replace GCP services so the app
runs without any Google Cloud credentials.

These are swapped in when DEV_MODE=true. Never used in production.
"""

from __future__ import annotations

import logging
from typing import Optional, AsyncGenerator
from models import KnowledgeLevel, LearningStyle, UserProfile

logger = logging.getLogger(__name__)


class DevFirestoreService:
    """In-memory Firestore replacement for local dev."""

    def __init__(self) -> None:
        self._users: dict = {}
        self._sessions: dict = {}
        self._progress: dict = {}
        self._curricula: dict = {}
        # Expose a fake _db for the onboarding endpoint
        self._db = _FakeDB(self._curricula)
        logger.info("DevFirestoreService: using in-memory store")

    async def get_user_profile(self, user_id: str) -> Optional[UserProfile]:
        data = self._users.get(user_id)
        return UserProfile(**data) if data else None

    async def create_user_profile(self, profile: UserProfile) -> None:
        self._users[profile.user_id] = profile.model_dump()

    async def update_user_profile(self, user_id: str, updates: dict) -> None:
        if user_id in self._users:
            self._users[user_id].update(updates)

    async def update_knowledge_level(self, user_id: str, level: KnowledgeLevel) -> None:
        await self.update_user_profile(user_id, {"knowledge_level": level.value})

    async def add_struggling_topic(self, user_id: str, topic: str) -> None:
        if user_id in self._users:
            lst = self._users[user_id].setdefault("topics_struggling", [])
            if topic not in lst:
                lst.append(topic)

    async def mark_topic_studied(self, user_id: str, topic: str) -> None:
        if user_id in self._users:
            studied = self._users[user_id].setdefault("topics_studied", [])
            struggling = self._users[user_id].setdefault("topics_struggling", [])
            if topic not in studied:
                studied.append(topic)
            if topic in struggling:
                struggling.remove(topic)

    async def append_turn(self, session_id: str, user_msg: str, model_msg: str) -> None:
        turns = self._sessions.setdefault(session_id, [])
        turns.append({"user": user_msg, "model": model_msg})
        if len(turns) > 20:
            self._sessions[session_id] = turns[-20:]

    async def get_history(self, session_id: str) -> list[dict]:
        return self._sessions.get(session_id, [])

    async def record_understanding_score(self, user_id: str, score: float) -> None:
        p = self._progress.setdefault(user_id, {"scores": [], "total_sessions": 0})
        p["scores"].append(round(score, 3))
        p["total_sessions"] += 1

    async def get_progress(self, user_id: str) -> dict:
        return self._progress.get(user_id, {"scores": [], "total_sessions": 0})


class _FakeDoc:
    def __init__(self, data, exists):
        self._data = data
        self.exists = exists

    def to_dict(self):
        return self._data


class _FakeCollection:
    def __init__(self, store: dict, name: str):
        self._store = store
        self._name = name

    def document(self, doc_id: str):
        return _FakeDocRef(self._store, doc_id)

    def limit(self, n):
        return self

    async def get(self):
        return []


class _FakeDocRef:
    def __init__(self, store: dict, doc_id: str):
        self._store = store
        self._doc_id = doc_id

    async def get(self):
        data = self._store.get(self._doc_id)
        return _FakeDoc(data, data is not None)

    async def set(self, data: dict, merge=False):
        if merge and self._doc_id in self._store:
            self._store[self._doc_id].update(data)
        else:
            self._store[self._doc_id] = dict(data)

    async def update(self, data: dict):
        if self._doc_id in self._store:
            self._store[self._doc_id].update(data)


class _FakeDB:
    def __init__(self, curricula_store: dict):
        self._stores: dict[str, dict] = {"curricula": curricula_store}

    def collection(self, name: str):
        store = self._stores.setdefault(name, {})
        return _FakeCollection(store, name)


class DevGeminiService:
    """Gemini stub that returns canned responses — no API key needed."""

    def __init__(self) -> None:
        self._sessions: dict = {}
        logger.info("DevGeminiService: using canned responses (no Vertex AI)")

    async def send_message_stream(self, session_id, message, knowledge_level,
                                   learning_style, topics_struggling, history) -> AsyncGenerator[str, None]:
        response = self._generate_response(message, knowledge_level)
        # Yield word by word to simulate streaming
        for word in response.split(" "):
            yield word + " "

    async def send_message(self, session_id, message, knowledge_level,
                            learning_style, topics_struggling, history) -> str:
        return self._generate_response(message, knowledge_level)

    def evict_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _generate_response(self, message: str, level) -> str:
        msg = message.lower()
        if "variable" in msg:
            return (
                "A **variable** is a named storage location in memory. "
                "Think of it like a labelled box: `x = 10` creates a box named `x` containing 10. "
                "In Python, variables are dynamically typed — the type adjusts to the value automatically.\n\n"
                "Quick check: what do you think `type(x)` returns if `x = 3.14`?"
            )
        if "function" in msg:
            return (
                "A **function** is a reusable block of code. "
                "`def greet(name): return f'Hello {name}'` defines one. "
                "Functions follow the DRY principle (Don't Repeat Yourself).\n\n"
                "Quick check: how would you call this function with the name 'Alice'?"
            )
        if "loop" in msg:
            return (
                "A **loop** repeats code. `for i in range(5): print(i)` prints 0 to 4. "
                "A `while` loop runs as long as a condition is True.\n\n"
                "Quick check: what would `for i in range(2, 6): print(i)` output?"
            )
        # Default response
        level_name = level.value if hasattr(level, 'value') else str(level)
        return (
            f"Great question! I'm in **development mode** (no live Gemini connection). "
            f"Your level is **{level_name}**. "
            f"In production on Cloud Run, Google Vertex AI Gemini 2.0 Flash will answer this fully.\n\n"
            f"What you asked: *{message[:100]}*\n\n"
            "Want to test a specific topic? Try asking about 'variables', 'functions', or 'loops'."
        )


class DevRAGService:
    async def seed_knowledge_base(self) -> None:
        logger.info("DevRAGService: skipping knowledge base seed")

    async def retrieve_context(self, query: str, top_k: int = 2) -> str:
        return ""  # No RAG context in dev mode


class DevAnalyticsService:
    def track_message(self, **kwargs) -> None:
        pass  # No-op in dev mode

    def track_level_change(self, **kwargs) -> None:
        pass

    def track_topic_mastered(self, **kwargs) -> None:
        pass


class DevBigQueryService:
    def stream_event(self, **kwargs) -> None:
        pass

    def stream_session_summary(self, **kwargs) -> None:
        pass

    def query_user_trend(self, user_id: str, limit: int = 10) -> list:
        return []


class DevLanguageService:
    def analyse_sentiment(self, text: str) -> dict:
        return {"score": 0.0, "magnitude": 0.0}

    def sentiment_to_understanding(self, sentiment: dict) -> float:
        return 0.5

    def detect_language(self, text: str) -> str:
        return "en"

    def translate_to_english(self, text: str, source_language: str) -> str:
        return text

    def translate_from_english(self, text: str, target_language: str) -> str:
        return text
