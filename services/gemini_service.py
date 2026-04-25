"""
Gemini integration for the Learning Companion.

Supports two auth modes:
  - API key (USE_GEMINI_API_KEY=true) — for local dev / personal keys via google-genai SDK
  - Vertex AI (default) — for production Cloud Run using the service account

Safety settings are explicitly configured to ensure consistent content moderation
across model updates.
"""

from __future__ import annotations

import logging
from typing import AsyncGenerator

from config import Settings
from models import KnowledgeLevel, LearningStyle

logger = logging.getLogger(__name__)


def _build_system_prompt(
    knowledge_level: KnowledgeLevel,
    learning_style: LearningStyle,
    topics_struggling: list[str],
) -> str:
    level_guidance = {
        KnowledgeLevel.BEGINNER: (
            "Use simple vocabulary. Avoid jargon. Explain every new term. "
            "Give one idea at a time. Use relatable real-world analogies."
        ),
        KnowledgeLevel.INTERMEDIATE: (
            "Assume familiarity with basic concepts. Introduce technical terms "
            "with brief definitions. Encourage deeper thinking with 'why' questions."
        ),
        KnowledgeLevel.ADVANCED: (
            "Engage as a peer. Use precise technical language. Discuss edge cases, "
            "trade-offs, and nuances. Challenge the user with thought experiments."
        ),
    }
    style_guidance = {
        LearningStyle.CONCEPTUAL: "Lead with the theory and mental model, then illustrate.",
        LearningStyle.EXAMPLE_BASED: "Lead with a concrete example or analogy, then derive the concept.",
        LearningStyle.VISUAL: "Use ASCII diagrams, bullet-point structures, and visual metaphors where helpful.",
    }
    struggling_section = ""
    if topics_struggling:
        topics = ", ".join(topics_struggling)
        struggling_section = (
            f"\nThe user has previously struggled with: {topics}. "
            "When these topics arise, be especially patient and approach from a different angle."
        )
    return (
        "You are an intelligent, empathetic learning companion. "
        "Your sole purpose is to help the user understand concepts clearly and deeply.\n\n"
        f"Knowledge level: {knowledge_level.value}\n"
        f"Instruction style: {level_guidance[knowledge_level]}\n"
        f"Presentation style: {style_guidance[learning_style]}"
        f"{struggling_section}\n\n"
        "After every explanation, end with ONE concise comprehension question "
        "to check understanding — never more than one. "
        "If the user seems confused, rephrase using a different approach rather than repeating. "
        "Do not go off-topic. Politely redirect if the user asks unrelated questions."
    )


class GeminiService:
    """Manages Gemini model interactions. Works with both API key and Vertex AI auth."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model_name = settings.gemini_model
        self._use_api_key = settings.use_gemini_api_key and bool(settings.gemini_api_key)

        if self._use_api_key:
            # Direct API key mode — no GCP project auth needed
            from google import genai
            self._client = genai.Client(api_key=settings.gemini_api_key)
            logger.info("GeminiService: using direct API key", extra={"model": self._model_name})
        else:
            # Vertex AI mode — uses service account / ADC credentials
            import vertexai
            vertexai.init(project=settings.project_id, location=settings.location)
            logger.info("GeminiService: using Vertex AI", extra={"model": self._model_name})

        # In-memory chat sessions keyed by session_id
        self._sessions: dict = {}

    def _get_system_prompt(
        self,
        knowledge_level: KnowledgeLevel,
        learning_style: LearningStyle,
        topics_struggling: list[str],
    ) -> str:
        return _build_system_prompt(knowledge_level, learning_style, topics_struggling)

    async def send_message_stream(
        self,
        session_id: str,
        message: str,
        knowledge_level: KnowledgeLevel,
        learning_style: LearningStyle,
        topics_struggling: list[str],
        history: list[dict],
    ) -> AsyncGenerator[str, None]:
        if self._use_api_key:
            async for token in self._stream_api_key(
                session_id, message, knowledge_level, learning_style, topics_struggling, history
            ):
                yield token
        else:
            async for token in self._stream_vertex(
                session_id, message, knowledge_level, learning_style, topics_struggling, history
            ):
                yield token

    async def _stream_api_key(
        self, session_id, message, knowledge_level, learning_style, topics_struggling, history
    ) -> AsyncGenerator[str, None]:
        from google import genai
        from google.genai import types

        system_prompt = self._get_system_prompt(knowledge_level, learning_style, topics_struggling)

        # Build contents array from history + current message
        contents = []
        for turn in history:
            contents.append(types.Content(role="user", parts=[types.Part(text=turn["user"])]))
            contents.append(types.Content(role="model", parts=[types.Part(text=turn["model"])]))
        contents.append(types.Content(role="user", parts=[types.Part(text=message)]))

        try:
            response = self._client.models.generate_content_stream(
                model=self._model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                    max_output_tokens=1024,
                    safety_settings=[
                        types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_MEDIUM_AND_ABOVE"),
                        types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_MEDIUM_AND_ABOVE"),
                        types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_MEDIUM_AND_ABOVE"),
                        types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_MEDIUM_AND_ABOVE"),
                    ],
                ),
            )
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            logger.error("Gemini API key stream error", extra={"session_id": session_id, "error": str(exc)})
            yield "I encountered an issue. Please try again."

    async def _stream_vertex(
        self, session_id, message, knowledge_level, learning_style, topics_struggling, history
    ) -> AsyncGenerator[str, None]:
        from vertexai.generative_models import (
            GenerativeModel, GenerationConfig, HarmCategory, HarmBlockThreshold, Content, Part
        )
        safety = {
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        }
        model = GenerativeModel(
            model_name=self._model_name,
            system_instruction=self._get_system_prompt(knowledge_level, learning_style, topics_struggling),
            safety_settings=safety,
            generation_config=GenerationConfig(temperature=0.7, max_output_tokens=1024),
        )
        reconstructed = []
        for turn in history:
            reconstructed.append(Content(role="user", parts=[Part.from_text(turn["user"])]))
            reconstructed.append(Content(role="model", parts=[Part.from_text(turn["model"])]))

        session = model.start_chat(history=reconstructed)
        try:
            responses = session.send_message(message, stream=True)
            for chunk in responses:
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            logger.error("Vertex AI stream error", extra={"session_id": session_id, "error": str(exc)})
            yield "I encountered an issue. Please try again."

    async def send_message(
        self,
        session_id: str,
        message: str,
        knowledge_level: KnowledgeLevel,
        learning_style: LearningStyle,
        topics_struggling: list[str],
        history: list[dict],
    ) -> str:
        parts = []
        async for token in self.send_message_stream(
            session_id, message, knowledge_level, learning_style, topics_struggling, history
        ):
            parts.append(token)
        return "".join(parts)

    def evict_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
