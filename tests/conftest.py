"""
Shared pytest fixtures.
Services are mocked at the module level so unit tests run without
any Google Cloud credentials or network access.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture()
def mock_firestore():
    """In-memory Firestore stub that records writes and returns preset reads."""
    svc = MagicMock()
    svc.get_user_profile = AsyncMock(return_value=None)
    svc.create_user_profile = AsyncMock()
    svc.update_user_profile = AsyncMock()
    svc.update_knowledge_level = AsyncMock()
    svc.add_struggling_topic = AsyncMock()
    svc.mark_topic_studied = AsyncMock()
    svc.append_turn = AsyncMock()
    svc.get_history = AsyncMock(return_value=[])
    svc.record_understanding_score = AsyncMock()
    svc.get_progress = AsyncMock(return_value={"scores": [0.5, 0.6, 0.7], "total_sessions": 3})
    svc._db = MagicMock()
    return svc


@pytest.fixture()
def mock_gemini():
    svc = MagicMock()
    svc.send_message = AsyncMock(return_value="Great question! Here is the explanation.")

    async def fake_stream(*args, **kwargs):
        for token in ["Great ", "question! ", "Here ", "is ", "the ", "explanation."]:
            yield token

    svc.send_message_stream = fake_stream
    svc.evict_session = MagicMock()
    return svc


@pytest.fixture()
def app_client(mock_gemini, mock_firestore):
    """TestClient with mocked Google Cloud services injected."""
    from main import app
    from services.learning_service import LearningService

    learning_svc = LearningService(mock_gemini, mock_firestore)

    app.state.gemini = mock_gemini
    app.state.firestore = mock_firestore
    app.state.learning = learning_svc

    with TestClient(app, raise_server_exceptions=True) as client:
        yield client
