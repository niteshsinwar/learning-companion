"""
Learning Analytics Service — publishes behavioral events to Cloud Pub/Sub so a
separate analytics microservice can consume them independently of the chat flow.

Architecture benefit: the main learning service never blocks on analytics writes.
The Pub/Sub topic decouples the two services and makes the analytics pipeline
independently scalable and testable.

Google services used here:
  - Cloud Pub/Sub   →  async event streaming
  - BigQuery        →  long-term analytics warehouse (consumed by subscriber)
  - Cloud Monitoring →  custom metrics for understanding trends
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Optional

from google.cloud import pubsub_v1
from google.cloud import monitoring_v3
from google.api import metric_pb2, label_pb2

from config import Settings

logger = logging.getLogger(__name__)

# Pub/Sub topic — receives all learning events
_TOPIC_ID = "learning-events"

# Custom Cloud Monitoring metric descriptor
_METRIC_TYPE = "custom.googleapis.com/learning_companion/understanding_score"


class AnalyticsService:
    """
    Publishes learning events to Pub/Sub and emits custom Cloud Monitoring metrics.

    A separate Cloud Run service (or Cloud Function) subscribes to the Pub/Sub topic,
    transforms events, and writes them to BigQuery for dashboards and longitudinal analysis.
    """

    def __init__(self, settings: Settings) -> None:
        self._project = settings.project_id
        self._publisher = pubsub_v1.PublisherClient()
        self._topic_path = self._publisher.topic_path(self._project, _TOPIC_ID)
        self._monitoring = monitoring_v3.MetricServiceClient()
        self._project_name = f"projects/{self._project}"
        logger.info("AnalyticsService initialised")

    def _publish(self, event_type: str, payload: dict) -> None:
        """
        Publish a JSON event to Pub/Sub.
        Uses fire-and-forget (add_done_callback) to avoid blocking the chat response.
        """
        event = {
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        data = json.dumps(event).encode("utf-8")
        future = self._publisher.publish(self._topic_path, data=data)
        future.add_done_callback(self._on_publish_done)

    @staticmethod
    def _on_publish_done(future) -> None:
        try:
            future.result()
        except Exception as exc:
            # Analytics failure must never surface to the user
            logger.warning("Pub/Sub publish failed", extra={"error": str(exc)})

    def track_message(
        self,
        user_id: str,
        session_id: str,
        topic: Optional[str],
        message_length: int,
        understanding_score: float,
        knowledge_level: str,
    ) -> None:
        """Emit a CHAT_MESSAGE event with learning context."""
        self._publish(
            "CHAT_MESSAGE",
            {
                "user_id": user_id,
                "session_id": session_id,
                "topic": topic,
                "message_length": message_length,
                "understanding_score": understanding_score,
                "knowledge_level": knowledge_level,
            },
        )
        self._write_understanding_metric(user_id, understanding_score)

    def track_level_change(
        self, user_id: str, old_level: str, new_level: str, direction: str
    ) -> None:
        """Emit a LEVEL_CHANGE event for cohort analysis."""
        self._publish(
            "LEVEL_CHANGE",
            {
                "user_id": user_id,
                "old_level": old_level,
                "new_level": new_level,
                "direction": direction,  # "advance" | "regress"
            },
        )

    def track_topic_mastered(self, user_id: str, topic: str) -> None:
        """Emit a TOPIC_MASTERED event for curriculum effectiveness analysis."""
        self._publish("TOPIC_MASTERED", {"user_id": user_id, "topic": topic})

    def _write_understanding_metric(self, user_id: str, score: float) -> None:
        """
        Write a custom Cloud Monitoring time-series data point.
        These appear in Cloud Monitoring dashboards and can trigger alerts
        (e.g., alert ops team if average understanding drops below 0.3).
        """
        try:
            series = monitoring_v3.TimeSeries()
            series.metric.type = _METRIC_TYPE
            series.metric.labels["user_id"] = user_id[:32]  # Label value length limit

            series.resource.type = "global"

            now = datetime.now(timezone.utc)
            interval = monitoring_v3.TimeInterval(
                end_time={"seconds": int(now.timestamp())}
            )
            point = monitoring_v3.Point(
                interval=interval,
                value=monitoring_v3.TypedValue(double_value=score),
            )
            series.points = [point]

            self._monitoring.create_time_series(
                name=self._project_name, time_series=[series]
            )
        except Exception as exc:
            logger.debug("Monitoring metric write failed (non-critical)", extra={"error": str(exc)})
