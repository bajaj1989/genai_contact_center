"""
Track 5 - LLMOps: Prompt Versioning & Configuration Management
"""

from __future__ import annotations

import os
import json
import hashlib
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PromptVersion:
    """A versioned prompt template."""
    name: str
    version: str
    template: str
    hash: str
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


class PromptManager:
    """
    Manages versioned prompt templates.
    Supports loading from disk, version tracking, and A/B testing.
    """

    def __init__(self, prompts_dir: str = "config/prompts"):
        self.prompts_dir = prompts_dir
        self._registry: dict[str, dict[str, PromptVersion]] = {}
        self._load_prompts()

    def _load_prompts(self) -> None:
        """Load all prompt versions from disk."""
        if not os.path.exists(self.prompts_dir):
            return

        for version_dir in sorted(os.listdir(self.prompts_dir)):
            version_path = os.path.join(self.prompts_dir, version_dir)
            if not os.path.isdir(version_path):
                continue

            for filename in os.listdir(version_path):
                if not filename.endswith(".txt"):
                    continue

                filepath = os.path.join(version_path, filename)
                with open(filepath) as f:
                    template = f.read()

                name = filename.replace(".txt", "")
                prompt_hash = hashlib.sha256(template.encode()).hexdigest()[:12]

                pv = PromptVersion(
                    name=name,
                    version=version_dir,
                    template=template,
                    hash=prompt_hash,
                    created_at=datetime.now().isoformat(),
                    metadata={"source_file": filepath},
                )

                if name not in self._registry:
                    self._registry[name] = {}
                self._registry[name][version_dir] = pv

    def get_prompt(self, name: str, version: str = "latest") -> PromptVersion | None:
        """Get a prompt by name and version."""
        versions = self._registry.get(name)
        if not versions:
            return None
        if version == "latest":
            latest_key = max(versions.keys())
            return versions[latest_key]
        return versions.get(version)

    def render(self, name: str, variables: dict[str, str], version: str = "latest") -> str:
        """Render a prompt template with variables."""
        pv = self.get_prompt(name, version)
        if not pv:
            raise ValueError(f"Prompt '{name}' version '{version}' not found")
        return pv.template.format(**variables)

    def list_prompts(self) -> dict[str, list[str]]:
        """List all prompts and their versions."""
        return {name: list(versions.keys()) for name, versions in self._registry.items()}

    def register_prompt(self, name: str, version: str, template: str) -> PromptVersion:
        """Register a new prompt version programmatically."""
        prompt_hash = hashlib.sha256(template.encode()).hexdigest()[:12]
        pv = PromptVersion(
            name=name,
            version=version,
            template=template,
            hash=prompt_hash,
            created_at=datetime.now().isoformat(),
        )
        if name not in self._registry:
            self._registry[name] = {}
        self._registry[name][version] = pv
        return pv


# ── Evaluation Framework ────────────────────────────────────────────

@dataclass
class EvalResult:
    """Result of evaluating a single response."""
    metric: str
    score: float
    details: str = ""


class ResponseEvaluator:
    """
    Evaluation framework for measuring response quality.
    Tracks retrieval accuracy, response quality, and other metrics.
    """

    def evaluate_retrieval(
        self,
        query: str,
        retrieved_ids: list[str],
        relevant_ids: list[str],
    ) -> dict[str, EvalResult]:
        """Evaluate retrieval quality with precision, recall, MRR."""
        retrieved_set = set(retrieved_ids)
        relevant_set = set(relevant_ids)

        # Precision
        true_positives = len(retrieved_set & relevant_set)
        precision = true_positives / len(retrieved_set) if retrieved_set else 0.0

        # Recall
        recall = true_positives / len(relevant_set) if relevant_set else 0.0

        # F1
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        # MRR (Mean Reciprocal Rank)
        mrr = 0.0
        for i, rid in enumerate(retrieved_ids):
            if rid in relevant_set:
                mrr = 1.0 / (i + 1)
                break

        return {
            "precision": EvalResult("precision", round(precision, 4)),
            "recall": EvalResult("recall", round(recall, 4)),
            "f1": EvalResult("f1", round(f1, 4)),
            "mrr": EvalResult("mrr", round(mrr, 4)),
        }

    def evaluate_response(
        self,
        response: str,
        reference: str | None = None,
    ) -> dict[str, EvalResult]:
        """Evaluate response quality metrics."""
        results = {}

        # Length check
        word_count = len(response.split())
        length_score = min(word_count / 50, 1.0)  # Expect at least 50 words
        results["length"] = EvalResult("length", round(length_score, 4),
                                       f"{word_count} words")

        # Readability (simple metric: avg words per sentence)
        sentences = [s.strip() for s in response.split('.') if s.strip()]
        avg_sentence_len = (
            sum(len(s.split()) for s in sentences) / len(sentences)
            if sentences else 0
        )
        readability = 1.0 - min(abs(avg_sentence_len - 15) / 30, 1.0)
        results["readability"] = EvalResult("readability", round(readability, 4),
                                            f"Avg sentence length: {avg_sentence_len:.1f}")

        # Reference overlap (if reference provided)
        if reference:
            ref_words = set(reference.lower().split())
            resp_words = set(response.lower().split())
            overlap = len(ref_words & resp_words) / len(ref_words) if ref_words else 0.0
            results["reference_overlap"] = EvalResult(
                "reference_overlap", round(overlap, 4),
            )

        return results
