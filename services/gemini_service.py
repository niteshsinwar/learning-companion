"""
Vertex AI Gemini integration for the Learning Companion.

Safety settings are explicitly configured (not left at defaults) to block
harmful content while keeping educational discussions open — this ensures
consistent behaviour across model updates.
"""

from __future__ import annotations

import logging
from typing import AsyncGenerator

import vertexai
from vertexai.generative_models import (
    GenerativeModel,
    ChatSession,
    GenerationConfig,
    HarmCategory,
    HarmBlockThreshold,
    Content,
    Part,
)

from config import Settings
from models import KnowledgeLevel, LearningStyle

logger = logging.getLogger(__name__)

# Explicit safety settings — required for predictable educational content moderation
_SAFETY_SETTINGS = {
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
}

_GENERATION_CONFIG = GenerationConfig(
    temperature=0.7,       # Balanced creativity for explanations
    top_p=0.9,
    max_output_tokens=1024,
    candidate_count=1,
)


def _build_system_prompt(
    knowledge_level: KnowledgeLevel,
    learning_style: LearningStyle,
    topics_struggling: list[str],
) -> str:
    """
    Construct a personalized system prompt based on the user's current profile.
    Called on every session start so the model always reflects the latest profile.
    """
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
        "Track the user's understanding signals (hesitations, wrong answers, requests to repeat) "
        "and adjust complexity accordingly. "
        "Do not go off-topic. Politely redirect if the user asks unrelated questions."
    )


class GeminiService:
    """Manages Vertex AI Gemini model interactions with per-session chat history."""

    def __init__(self, settings: Settings) -> None:
        vertexai.init(project=settings.project_id, location=settings.location)
        self._model_name = settings.gemini_model
        self._sessions: dict[str, ChatSession] = {}
        logger.info("GeminiService initialised", extra={"model": self._model_name})

    def _get_or_create_session(
        self,
        session_id: str,
        knowledge_level: KnowledgeLevel,
        learning_style: LearningStyle,
        topics_struggling: list[str],
        history: list[dict],
    ) -> ChatSession:
        """
        Return an existing in-memory session or rebuild one from Firestore history.
        Rebuilding from history ensures continuity after a Cloud Run cold start.
        """
        if session_id in self._sessions:
            return self._sessions[session_id]

        system_prompt = _build_system_prompt(knowledge_level, learning_style, topics_struggling)
        model = GenerativeModel(
            model_name=self._model_name,
            system_instruction=system_prompt,
            safety_settings=_SAFETY_SETTINGS,
            generation_config=_GENERATION_CONFIG,
        )

        # Reconstruct conversation history from Firestore so context survives restarts
        reconstructed: list[Content] = []
        for turn in history:
            reconstructed.append(Content(role="user", parts=[Part.from_text(turn["user"])]))
            reconstructed.append(Content(role="model", parts=[Part.from_text(turn["model"])]))

        session = model.start_chat(history=reconstructed)
        self._sessions[session_id] = session
        return session

    async def send_message_stream(
        self,
        session_id: str,
        message: str,
        knowledge_level: KnowledgeLevel,
        learning_style: LearningStyle,
        topics_struggling: list[str],
        history: list[dict],
    ) -> AsyncGenerator[str, None]:
        """Stream Gemini response tokens for low perceived latency."""
        session = self._get_or_create_session(
            session_id, knowledge_level, learning_style, topics_struggling, history
        )

        try:
            responses = session.send_message(message, stream=True)
            for chunk in responses:
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            logger.error("Gemini stream error", extra={"session_id": session_id, "error": str(exc)})
            # Yield a safe fallback rather than exposing internal error details to the client
            yield "I encountered an issue generating a response. Please try again."

    async def send_message(
        self,
        session_id: str,
        message: str,
        knowledge_level: KnowledgeLevel,
        learning_style: LearningStyle,
        topics_struggling: list[str],
        history: list[dict],
    ) -> str:
        """Non-streaming send — used by assessment and internal scoring logic."""
        session = self._get_or_create_session(
            session_id, knowledge_level, learning_style, topics_struggling, history
        )
        try:
            response = session.send_message(message)
            return response.text
        except Exception as exc:
            logger.error("Gemini send error", extra={"session_id": session_id, "error": str(exc)})
            return "Unable to process response. Please try again."

    def evict_session(self, session_id: str) -> None:
        """Remove session from memory when user ends conversation."""
        self._sessions.pop(session_id, None)
