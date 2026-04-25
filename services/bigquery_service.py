"""
BigQuery analytics warehouse for the Learning Companion.

Pub/Sub events from the learning service are streamed here for longitudinal
analysis — session trends, topic completion rates, cohort understanding scores.

BigQuery is used (over Firestore) for analytics because:
  - SQL querying across all users at scale
  - Time-partitioned tables for cost-efficient historical queries
  - Native integration with Looker Studio for dashboards
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from google.cloud import bigquery

from config import Settings

logger = logging.getLogger(__name__)

_DATASET = "learning_analytics"
_TABLE_EVENTS = "learning_events"
_TABLE_SESSIONS = "session_summaries"

# Schema for the learning_events table
_EVENTS_SCHEMA = [
    bigquery.SchemaField("event_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("event_type", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("user_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("session_id", "STRING"),
    bigquery.SchemaField("topic", "STRING"),
    bigquery.SchemaField("knowledge_level", "STRING"),
    bigquery.SchemaField("understanding_score", "FLOAT"),
    bigquery.SchemaField("message_length", "INTEGER"),
    bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
]

_SESSION_SCHEMA = [
    bigquery.SchemaField("session_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("user_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("concept", "STRING"),
    bigquery.SchemaField("avg_understanding", "FLOAT"),
    bigquery.SchemaField("total_messages", "INTEGER"),
    bigquery.SchemaField("level_at_end", "STRING"),
    bigquery.SchemaField("created_at", "TIMESTAMP", mode="REQUIRED"),
]


class BigQueryService:
    """
    Streams learning events and session summaries to BigQuery.
    Uses streaming inserts (insertAll) for real-time availability —
    data appears in queries within seconds of being written.
    """

    def __init__(self, settings: Settings) -> None:
        self._client = bigquery.Client(project=settings.project_id)
        self._project = settings.project_id
        self._dataset_ref = f"{self._project}.{_DATASET}"
        self._events_ref = f"{self._dataset_ref}.{_TABLE_EVENTS}"
        self._sessions_ref = f"{self._dataset_ref}.{_TABLE_SESSIONS}"
        self._ready = False
        logger.info("BigQueryService initialised")

    def _ensure_dataset(self) -> None:
        """Create dataset and tables if they don't exist (idempotent)."""
        if self._ready:
            return
        try:
            dataset = bigquery.Dataset(self._dataset_ref)
            dataset.location = "US"
            self._client.create_dataset(dataset, exists_ok=True)

            # Time-partitioned by day — reduces query cost on date-range scans
            events_table = bigquery.Table(self._events_ref, schema=_EVENTS_SCHEMA)
            events_table.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY, field="timestamp"
            )
            self._client.create_table(events_table, exists_ok=True)

            sessions_table = bigquery.Table(self._sessions_ref, schema=_SESSION_SCHEMA)
            sessions_table.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY, field="created_at"
            )
            self._client.create_table(sessions_table, exists_ok=True)

            self._ready = True
            logger.info("BigQuery dataset and tables ready")
        except Exception as exc:
            logger.warning("BigQuery setup failed (non-critical)", extra={"error": str(exc)})

    def stream_event(
        self,
        event_type: str,
        user_id: str,
        session_id: str = "",
        topic: Optional[str] = None,
        knowledge_level: str = "beginner",
        understanding_score: float = 0.5,
        message_length: int = 0,
    ) -> None:
        """
        Stream a single learning event to BigQuery using insertAll.
        Fire-and-forget — errors are logged but never surfaced to the user.
        """
        self._ensure_dataset()
        import uuid
        row = {
            "event_id": str(uuid.uuid4()),
            "event_type": event_type,
            "user_id": user_id,
            "session_id": session_id,
            "topic": topic or "",
            "knowledge_level": knowledge_level,
            "understanding_score": understanding_score,
            "message_length": message_length,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            errors = self._client.insert_rows_json(self._events_ref, [row])
            if errors:
                logger.warning("BigQuery insert errors", extra={"errors": errors})
        except Exception as exc:
            logger.debug("BigQuery stream failed (non-critical)", extra={"error": str(exc)})

    def stream_session_summary(
        self,
        session_id: str,
        user_id: str,
        concept: str,
        avg_understanding: float,
        total_messages: int,
        level_at_end: str,
    ) -> None:
        """Write session summary row — used for cohort-level dashboard analysis."""
        self._ensure_dataset()
        row = {
            "session_id": session_id,
            "user_id": user_id,
            "concept": concept,
            "avg_understanding": avg_understanding,
            "total_messages": total_messages,
            "level_at_end": level_at_end,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self._client.insert_rows_json(self._sessions_ref, [row])
        except Exception as exc:
            logger.debug("BigQuery session summary failed (non-critical)", extra={"error": str(exc)})

    def query_user_trend(self, user_id: str, limit: int = 10) -> list[dict]:
        """
        Run a parameterised SQL query to fetch the user's recent understanding trend.
        Parameterised queries prevent SQL injection — required for any user-supplied input.
        """
        query = """
            SELECT
                timestamp,
                topic,
                understanding_score,
                knowledge_level
            FROM `{table}`
            WHERE user_id = @user_id
              AND event_type = 'CHAT_MESSAGE'
            ORDER BY timestamp DESC
            LIMIT @limit
        """.format(table=self._events_ref)

        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("user_id", "STRING", user_id),
                bigquery.ScalarQueryParameter("limit", "INT64", limit),
            ]
        )
        try:
            rows = self._client.query(query, job_config=job_config).result()
            return [dict(row) for row in rows]
        except Exception as exc:
            logger.warning("BigQuery query failed", extra={"error": str(exc)})
            return []
