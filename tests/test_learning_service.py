"""
Unit tests for the adaptive learning logic — no Google Cloud calls needed.
"""

import pytest
from services.learning_service import (
    _estimate_understanding,
    _suggest_next_topics,
    _should_advance_level,
    _should_regress_level,
)


class TestUnderstandingEstimation:
    def test_confusion_signal_lowers_score(self):
        score = _estimate_understanding("I don't understand this at all")
        assert score < 0.5

    def test_confidence_signal_raises_score(self):
        score = _estimate_understanding("That makes sense, I understand now!")
        assert score > 0.5

    def test_neutral_message_returns_midpoint(self):
        score = _estimate_understanding("What is the next step?")
        assert score == 0.5

    def test_score_is_clamped(self):
        score = _estimate_understanding(
            "confused confused confused confused confused confused"
        )
        assert 0.0 <= score <= 1.0

    def test_empty_message_returns_midpoint(self):
        score = _estimate_understanding("")
        assert score == 0.5


class TestTopicSuggestions:
    def test_returns_unvisited_prerequisites(self):
        suggestions = _suggest_next_topics("variables", studied=[])
        assert len(suggestions) > 0
        assert all(isinstance(s, str) for s in suggestions)

    def test_excludes_already_studied(self):
        already_studied = ["data types", "operators", "functions"]
        suggestions = _suggest_next_topics("variables", studied=already_studied)
        for s in suggestions:
            assert s not in already_studied

    def test_unknown_topic_returns_empty(self):
        suggestions = _suggest_next_topics("quantum_entanglement_xyz", studied=[])
        assert suggestions == []

    def test_max_three_suggestions(self):
        suggestions = _suggest_next_topics("variables", studied=[])
        assert len(suggestions) <= 3


class TestLevelAdaptation:
    def test_advance_when_consistently_high(self):
        scores = [0.85, 0.90, 0.88, 0.92, 0.87]
        assert _should_advance_level(scores) is True

    def test_no_advance_when_insufficient_data(self):
        assert _should_advance_level([0.95, 0.95]) is False

    def test_regress_when_consistently_low(self):
        scores = [0.20, 0.30, 0.25, 0.28, 0.22]
        assert _should_regress_level(scores) is True

    def test_no_regress_with_mixed_scores(self):
        scores = [0.3, 0.7, 0.5, 0.8, 0.4]
        assert _should_regress_level(scores) is False

    def test_advance_uses_only_recent_five(self):
        # Old poor scores followed by excellent recent ones — should advance
        old_bad = [0.1] * 20
        recent_good = [0.9, 0.9, 0.9, 0.9, 0.9]
        scores = old_bad + recent_good
        assert _should_advance_level(scores) is True
