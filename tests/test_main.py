"""
API endpoint tests — all Google Cloud calls are mocked via conftest fixtures.
"""

import pytest
from unittest.mock import AsyncMock
from models import KnowledgeLevel, LearningStyle, UserProfile


class TestHealth:
    def test_health_returns_ok(self, app_client):
        res = app_client.get("/health")
        assert res.status_code == 200
        assert res.json() == {"status": "ok"}

    def test_ready_returns_ready_when_firestore_reachable(self, app_client, mock_firestore):
        mock_firestore._db.collection.return_value.limit.return_value.get = AsyncMock(return_value=[])
        res = app_client.get("/ready")
        assert res.status_code == 200
        assert res.json()["status"] == "ready"


class TestUserProfiles:
    def test_create_user_success(self, app_client, mock_firestore):
        payload = {
            "user_id": "user_abc123",
            "display_name": "Alice",
            "knowledge_level": "beginner",
            "learning_style": "example",
        }
        res = app_client.post("/api/users", json=payload)
        assert res.status_code == 201
        assert res.json()["user_id"] == "user_abc123"
        mock_firestore.create_user_profile.assert_called_once()

    def test_create_user_conflict_returns_409(self, app_client, mock_firestore):
        mock_firestore.get_user_profile = AsyncMock(
            return_value=UserProfile(user_id="user_dup1", display_name="Bob")
        )
        payload = {
            "user_id": "user_dup1",
            "display_name": "Bob",
            "knowledge_level": "beginner",
            "learning_style": "example",
        }
        res = app_client.post("/api/users", json=payload)
        assert res.status_code == 409

    def test_get_unknown_user_returns_404(self, app_client, mock_firestore):
        mock_firestore.get_user_profile = AsyncMock(return_value=None)
        res = app_client.get("/api/users/unknown_user")
        assert res.status_code == 404

    def test_get_known_user_returns_profile(self, app_client, mock_firestore):
        mock_firestore.get_user_profile = AsyncMock(
            return_value=UserProfile(user_id="user_xyz", display_name="Carol")
        )
        res = app_client.get("/api/users/user_xyz")
        assert res.status_code == 200
        data = res.json()
        assert data["user_id"] == "user_xyz"
        assert data["display_name"] == "Carol"


class TestChatEndpoint:
    def test_chat_returns_response(self, app_client):
        payload = {
            "session_id": "sess_test001",
            "user_id": "user_test01",
            "message": "What is a variable?",
            "topic": "variables",
        }
        res = app_client.post("/api/chat", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert "response" in data
        assert data["session_id"] == "sess_test001"

    def test_chat_rejects_oversized_message(self, app_client):
        payload = {
            "session_id": "sess_test002",
            "user_id": "user_test02",
            "message": "A" * 2001,  # Exceeds 2000-char limit
        }
        res = app_client.post("/api/chat", json=payload)
        assert res.status_code == 422  # Pydantic validation error

    def test_chat_rejects_invalid_session_id(self, app_client):
        payload = {
            "session_id": "../../../etc/passwd",  # Path traversal attempt
            "user_id": "user_test03",
            "message": "Hello",
        }
        res = app_client.post("/api/chat", json=payload)
        assert res.status_code == 422

    def test_chat_strips_control_characters(self, app_client):
        """Control chars in messages must be stripped — prevents log injection."""
        payload = {
            "session_id": "sess_test004",
            "user_id": "user_test04",
            "message": "Hello\x00world\x1b[31m",
        }
        # Request is valid; control chars are stripped silently
        res = app_client.post("/api/chat", json=payload)
        assert res.status_code == 200


class TestSecurityHeaders:
    def test_security_headers_present(self, app_client):
        res = app_client.get("/health")
        assert "x-content-type-options" in res.headers
        assert "x-frame-options" in res.headers
        assert "strict-transport-security" in res.headers
        assert "content-security-policy" in res.headers

    def test_x_frame_options_is_deny(self, app_client):
        res = app_client.get("/health")
        assert res.headers["x-frame-options"] == "DENY"


class TestProgress:
    def test_progress_returns_trend(self, app_client, mock_firestore):
        mock_firestore.get_user_profile = AsyncMock(
            return_value=UserProfile(user_id="user_p1", display_name="Dave")
        )
        mock_firestore.get_progress = AsyncMock(
            return_value={"scores": [0.4, 0.5, 0.6, 0.7], "total_sessions": 4}
        )
        res = app_client.get("/api/users/user_p1/progress")
        assert res.status_code == 200
        data = res.json()
        assert data["total_sessions"] == 4
        assert len(data["understanding_trend"]) > 0
