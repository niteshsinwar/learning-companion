"""
Retrieval-Augmented Generation (RAG) service using:
  - Vertex AI text-embedding-004 to vectorize learning content
  - Firestore vector search (native, no separate Matching Engine needed)
    for sub-100ms similarity retrieval at hackathon scale

RAG grounds Gemini responses in factual reference material, reducing hallucinations
on technical topics — critical for a learning platform where accuracy matters.
"""

from __future__ import annotations

import logging
from typing import Optional

from google.cloud import firestore
from vertexai.language_models import TextEmbeddingInput, TextEmbeddingModel

from config import Settings

logger = logging.getLogger(__name__)

# Pre-seeded reference content — production would ingest from Cloud Storage or a CMS
_SEED_CONTENT: list[dict] = [
    {
        "id": "vars-001",
        "topic": "variables",
        "content": (
            "A variable is a named container that stores a value in memory. "
            "In Python: x = 10 creates an integer variable. "
            "Variables are dynamically typed — the type is inferred from the value."
        ),
    },
    {
        "id": "funcs-001",
        "topic": "functions",
        "content": (
            "A function is a reusable block of code that performs a specific task. "
            "def greet(name): return f'Hello {name}' defines a function. "
            "Functions reduce repetition (DRY principle) and improve readability."
        ),
    },
    {
        "id": "loops-001",
        "topic": "loops",
        "content": (
            "A for loop iterates over a sequence: for i in range(5): print(i). "
            "A while loop repeats while a condition is True. "
            "Use break to exit early, continue to skip to the next iteration."
        ),
    },
    {
        "id": "recursion-001",
        "topic": "recursion",
        "content": (
            "Recursion is when a function calls itself to solve a smaller version of the problem. "
            "Every recursive function needs a base case (stopping condition) to prevent infinite loops. "
            "Example: factorial(n) = n * factorial(n-1), base case factorial(0) = 1."
        ),
    },
    {
        "id": "ml-001",
        "topic": "machine learning",
        "content": (
            "Machine learning is a subset of AI where models learn patterns from data. "
            "Supervised learning uses labelled examples. "
            "Unsupervised learning finds hidden patterns in unlabelled data. "
            "Key metrics: accuracy, precision, recall, F1-score."
        ),
    },
]


class RAGService:
    """
    Embeds reference content into Firestore vectors and retrieves
    relevant context chunks at query time to augment Gemini prompts.
    """

    def __init__(self, settings: Settings) -> None:
        self._db = firestore.AsyncClient(project=settings.project_id)
        self._collection = "knowledge_base"
        self._embed_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
        self._seeded = False
        logger.info("RAGService initialised")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Call Vertex AI Embeddings API; returns list of float vectors."""
        inputs = [TextEmbeddingInput(t, task_type="RETRIEVAL_DOCUMENT") for t in texts]
        embeddings = self._embed_model.get_embeddings(inputs)
        return [e.values for e in embeddings]

    async def seed_knowledge_base(self) -> None:
        """
        Write seed content with embeddings into Firestore on first startup.
        Idempotent — skips documents that already exist.
        """
        if self._seeded:
            return

        vectors = self._embed([item["content"] for item in _SEED_CONTENT])

        for item, vector in zip(_SEED_CONTENT, vectors):
            ref = self._db.collection(self._collection).document(item["id"])
            doc = await ref.get()
            if not doc.exists:
                await ref.set({
                    **item,
                    "embedding": vector,
                })

        self._seeded = True
        logger.info("Knowledge base seeded", extra={"count": len(_SEED_CONTENT)})

    async def retrieve_context(self, query: str, top_k: int = 2) -> str:
        """
        Embed the user query, then find the closest knowledge-base documents
        using Firestore vector distance query.
        Returns a formatted context string to inject into the Gemini prompt.
        """
        try:
            query_vector = self._embed([query])[0]

            # Firestore native vector search — no separate infrastructure required
            results = (
                self._db.collection(self._collection)
                .find_nearest(
                    vector_field="embedding",
                    query_vector=query_vector,
                    distance_measure=firestore.DistanceMeasure.COSINE,
                    limit=top_k,
                )
            )

            docs = await results.get()
            if not docs:
                return ""

            chunks = [doc.to_dict()["content"] for doc in docs]
            context = "\n\n".join(f"[Reference {i+1}]: {c}" for i, c in enumerate(chunks))
            return f"Relevant reference material:\n{context}\n"

        except Exception as exc:
            # RAG failure is non-fatal — Gemini can still answer from parametric knowledge
            logger.warning("RAG retrieval failed", extra={"error": str(exc)})
            return ""
