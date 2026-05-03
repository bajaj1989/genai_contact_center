"""
Track 7 - Reporting & Insights
Metrics collection for dashboards (Power BI / equivalent).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Metric:
    name: str
    value: float
    unit: str = ""
    tags: dict[str, str] = field(default_factory=dict)
    timestamp: str = ""


class MetricsCollector:
    """
    Collects metrics across the platform for dashboard reporting.

    Covers:
    - Usage and adoption metrics
    - Response quality and confidence scoring
    - Latency and failure trends
    - Data pipeline health and SLA adherence
    - AI operational insights
    """

    def __init__(self, output_dir: str = "data/metrics"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._events: list[dict[str, Any]] = []
        self._metrics: list[Metric] = []
        self._counters: dict[str, int] = {}
        self._timers: dict[str, float] = {}

    # ── Event Recording ─────────────────────────────────────────────

    def record_event(self, event_name: str, data: dict[str, Any] | None = None) -> None:
        """Record a pipeline event."""
        self._events.append({
            "event": event_name,
            "data": data or {},
            "timestamp": datetime.now().isoformat(),
        })

    def increment(self, counter_name: str, value: int = 1) -> None:
        self._counters[counter_name] = self._counters.get(counter_name, 0) + value

    def record_metric(self, name: str, value: float, unit: str = "", **tags: str) -> None:
        self._metrics.append(Metric(
            name=name, value=value, unit=unit,
            tags=tags, timestamp=datetime.now().isoformat(),
        ))

    # ── Dashboard-Ready Summaries ───────────────────────────────────

    def get_summary(self) -> dict[str, Any]:
        """Get a summary suitable for dashboard consumption."""
        return {
            "total_events": len(self._events),
            "counters": dict(self._counters),
            "metrics_count": len(self._metrics),
            "latest_events": self._events[-10:] if self._events else [],
        }

    def get_pipeline_health(self) -> dict[str, Any]:
        """Pipeline health metrics for SLA monitoring."""
        success_events = [e for e in self._events if "complete" in e["event"]]
        error_events = [e for e in self._events if "error" in e["event"]]

        return {
            "total_runs": len(success_events) + len(error_events),
            "successful": len(success_events),
            "failed": len(error_events),
            "success_rate": (
                len(success_events) / (len(success_events) + len(error_events))
                if (success_events or error_events) else 0.0
            ),
            "error_events": error_events[-5:],
        }

    def get_ai_insights(self) -> dict[str, Any]:
        """AI operational insights for reporting."""
        confidence_metrics = [
            m for m in self._metrics if m.name == "confidence"
        ]
        quality_metrics = [
            m for m in self._metrics if m.name == "quality_score"
        ]

        return {
            "avg_confidence": (
                sum(m.value for m in confidence_metrics) / len(confidence_metrics)
                if confidence_metrics else 0.0
            ),
            "avg_quality": (
                sum(m.value for m in quality_metrics) / len(quality_metrics)
                if quality_metrics else 0.0
            ),
            "total_predictions": len(confidence_metrics),
        }

    # ── Persistence ─────────────────────────────────────────────────

    def flush(self) -> str:
        """Write all collected metrics to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.output_dir, f"metrics_{timestamp}.json")

        data = {
            "timestamp": datetime.now().isoformat(),
            "summary": self.get_summary(),
            "pipeline_health": self.get_pipeline_health(),
            "ai_insights": self.get_ai_insights(),
            "events": self._events,
            "metrics": [
                {
                    "name": m.name,
                    "value": m.value,
                    "unit": m.unit,
                    "tags": m.tags,
                    "timestamp": m.timestamp,
                }
                for m in self._metrics
            ],
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        return filepath
