"""
Google Cloud Natural Language API + Translation API integration.

Natural Language API: analyses user messages for sentiment and entity recognition
to produce a richer understanding signal than keyword heuristics alone.

Translation API: detects the user's language and translates non-English messages
before sending to Gemini — making the Learning Companion multilingual.

Both APIs are called only when needed (language detection first, translation only
if the message is non-English) to minimise latency and cost.
"""

from __future__ import annotations

import logging
from typing import Optional

from google.cloud import language_v2
from google.cloud import translate_v2 as translate

from config import Settings

logger = logging.getLogger(__name__)


class LanguageService:
    """
    Wraps Cloud Natural Language and Cloud Translation APIs.
    Provides: sentiment scoring, entity extraction, language detection, translation.
    """

    def __init__(self, settings: Settings) -> None:
        self._nl_client = language_v2.LanguageServiceClient()
        self._translate_client = translate.Client()
        logger.info("LanguageService initialised (Natural Language + Translation)")

    def analyse_sentiment(self, text: str) -> dict:
        """
        Run sentiment analysis on user message text.
        Returns score [-1, 1] and magnitude [0, ∞].

        A confused or frustrated learner typically shows negative sentiment —
        this is a stronger signal than keyword matching and handles paraphrasing.
        """
        if not text or len(text.strip()) < 5:
            return {"score": 0.0, "magnitude": 0.0}

        try:
            document = language_v2.Document(
                content=text,
                type_=language_v2.Document.Type.PLAIN_TEXT,
            )
            sentiment = self._nl_client.analyze_sentiment(
                request={"document": document}
            ).document_sentiment

            return {
                "score": round(sentiment.score, 3),       # -1 (negative) to 1 (positive)
                "magnitude": round(sentiment.magnitude, 3),  # strength of sentiment
            }
        except Exception as exc:
            logger.debug("Sentiment analysis failed (non-critical)", extra={"error": str(exc)})
            return {"score": 0.0, "magnitude": 0.0}

    def sentiment_to_understanding(self, sentiment: dict) -> float:
        """
        Map sentiment score to an understanding score in [0, 1].

        Positive sentiment with high magnitude → user is engaged and understanding.
        Negative sentiment → user is frustrated or confused.
        Near-zero → neutral, uncertain.
        """
        score = sentiment.get("score", 0.0)
        magnitude = sentiment.get("magnitude", 0.0)

        # Map [-1, 1] → [0.2, 0.9] with magnitude as confidence weight
        base = (score + 1) / 2          # [0, 1]
        weighted = 0.2 + (base * 0.7)   # [0.2, 0.9]

        # Low magnitude means weak signal — pull toward neutral
        if magnitude < 0.3:
            weighted = 0.3 + (weighted - 0.3) * (magnitude / 0.3)

        return round(max(0.1, min(0.95, weighted)), 3)

    def detect_language(self, text: str) -> str:
        """Return BCP-47 language code of the input text (e.g. 'en', 'hi', 'es')."""
        try:
            result = self._translate_client.detect_language(text)
            return result.get("language", "en")
        except Exception as exc:
            logger.debug("Language detection failed", extra={"error": str(exc)})
            return "en"

    def translate_to_english(self, text: str, source_language: str) -> str:
        """
        Translate text to English so Gemini can process it uniformly.
        Returns the original text unchanged if already English or on API error.
        """
        if source_language == "en":
            return text
        try:
            result = self._translate_client.translate(
                text,
                source_language=source_language,
                target_language="en",
            )
            translated = result.get("translatedText", text)
            logger.info(
                "Message translated",
                extra={"from": source_language, "length": len(text)},
            )
            return translated
        except Exception as exc:
            logger.warning("Translation failed", extra={"error": str(exc)})
            return text  # Graceful degradation — send original to Gemini

    def translate_from_english(self, text: str, target_language: str) -> str:
        """Translate Gemini's English response back to the user's language."""
        if target_language == "en":
            return text
        try:
            result = self._translate_client.translate(
                text,
                source_language="en",
                target_language=target_language,
            )
            return result.get("translatedText", text)
        except Exception as exc:
            logger.warning("Response translation failed", extra={"error": str(exc)})
            return text
