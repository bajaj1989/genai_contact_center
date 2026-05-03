"""
Track 5 - LLMOps: Logging, Monitoring, and Cost Tracking
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineRun:
    """Record of a single pipeline execution."""
    run_id: str
    start_time: float
    end_time: float = 0.0
    status: str = "running"
    steps: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        if self.end_time:
            return round(self.end_time - self.start_time, 3)
        return round(time.time() - self.start_time, 3)


class PipelineMonitor:
    """
    Monitors pipeline execution with:
    - Step-level timing
    - Error tracking
    - Cost estimation
    - Performance metrics
    """

    # Simulated cost per operation
    COST_TABLE = {
        "embedding": 0.0001,    # per text
        "llm_call": 0.003,      # per call
        "retrieval": 0.0005,    # per query
        "validation": 0.001,    # per check
    }

    def __init__(self, log_dir: str = "data/monitoring"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self._runs: dict[str, PipelineRun] = {}
        self._cost_accumulator: float = 0.0

    def start_run(self, run_id: str) -> PipelineRun:
        run = PipelineRun(run_id=run_id, start_time=time.time())
        self._runs[run_id] = run
        return run

    def record_step(
        self,
        run_id: str,
        step_name: str,
        duration_ms: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        run = self._runs.get(run_id)
        if not run:
            return
        run.steps.append({
            "step": step_name,
            "duration_ms": round(duration_ms, 2),
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {},
        })

    def record_error(self, run_id: str, error: str) -> None:
        run = self._runs.get(run_id)
        if run:
            run.errors.append(error)

    def end_run(self, run_id: str, status: str = "success") -> PipelineRun | None:
        run = self._runs.get(run_id)
        if not run:
            return None
        run.end_time = time.time()
        run.status = status
        self._persist_run(run)
        return run

    def track_cost(self, operation: str, count: int = 1) -> float:
        """Track estimated cost for an operation."""
        unit_cost = self.COST_TABLE.get(operation, 0.0)
        cost = unit_cost * count
        self._cost_accumulator += cost
        return cost

    def get_total_cost(self) -> float:
        return round(self._cost_accumulator, 6)

    def get_run_summary(self, run_id: str) -> dict[str, Any] | None:
        run = self._runs.get(run_id)
        if not run:
            return None
        return {
            "run_id": run.run_id,
            "status": run.status,
            "duration_seconds": run.duration_seconds,
            "steps": len(run.steps),
            "errors": len(run.errors),
            "total_cost": self.get_total_cost(),
        }

    def _persist_run(self, run: PipelineRun) -> None:
        """Save run data to disk for analysis."""
        filepath = os.path.join(
            self.log_dir,
            f"run_{run.run_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        )
        data = {
            "run_id": run.run_id,
            "status": run.status,
            "duration_seconds": run.duration_seconds,
            "start_time": datetime.fromtimestamp(run.start_time).isoformat(),
            "end_time": datetime.fromtimestamp(run.end_time).isoformat() if run.end_time else None,
            "steps": run.steps,
            "errors": run.errors,
            "metrics": run.metrics,
            "total_cost": self.get_total_cost(),
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)


class FailureHandler:
    """Handles pipeline failures with retry logic and alerting."""

    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
        self._failure_log: list[dict[str, Any]] = []

    def handle_failure(
        self,
        step_name: str,
        error: Exception,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record and classify a failure."""
        entry = {
            "step": step_name,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "timestamp": datetime.now().isoformat(),
            "context": context or {},
            "severity": self._classify_severity(error),
        }
        self._failure_log.append(entry)
        return entry

    def _classify_severity(self, error: Exception) -> str:
        """Classify error severity for alerting."""
        if isinstance(error, (ConnectionError, TimeoutError)):
            return "high"
        if isinstance(error, ValueError):
            return "medium"
        return "low"

    def get_failure_summary(self) -> dict[str, Any]:
        return {
            "total_failures": len(self._failure_log),
            "by_severity": {
                sev: sum(1 for f in self._failure_log if f["severity"] == sev)
                for sev in ["high", "medium", "low"]
            },
            "recent": self._failure_log[-5:] if self._failure_log else [],
        }
