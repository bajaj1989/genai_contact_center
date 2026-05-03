"""
Track 1 & 2 - Retriever Agent
Finds relevant knowledge base articles using simulated vector search.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any

from src.agents.base import BaseAgent, AgentContext, AgentStatus


class RetrieverAgent(BaseAgent):
    """Retrieves relevant KB articles for a given ticket."""

    def __init__(self, config: dict, kb_path: str = "data/raw/knowledge_base.json"):
        super().__init__("RetrieverAgent", config)
        self.top_k = config.get("top_k", 5)
        self.rerank = config.get("rerank", True)
        self.rerank_top_n = config.get("rerank_top_n", 3)
        self.similarity_threshold = config.get("similarity_threshold", 0.7)
        self.kb_articles = self._load_kb(kb_path)

    def _load_kb(self, path: str) -> list[dict]:
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return json.load(f)

    def execute(self, context: AgentContext) -> AgentContext:
        self.status = AgentStatus.RUNNING
        self._log(f"Retrieving context for ticket: {context.ticket_id}")
        context.add_trace(self.name, "retrieval_start")

        try:
            # Step 1: Compute similarity scores
            scored = self._compute_similarity(context.ticket_text, context.category)

            # Step 2: Filter by threshold and take top-k
            filtered = [
                s for s in scored if s["score"] >= self.similarity_threshold
            ][:self.top_k]

            # Step 3: Re-rank if enabled
            if self.rerank and filtered:
                filtered = self._rerank(context.ticket_text, filtered)[:self.rerank_top_n]

            context.retrieved_context = filtered
            context.metadata["retrieval"] = {
                "total_articles": len(self.kb_articles),
                "candidates": len(scored),
                "above_threshold": len(filtered),
                "returned": len(filtered),
            }

            self.status = AgentStatus.SUCCESS
            context.add_trace(self.name, "retrieval_complete", {
                "articles_returned": len(filtered),
            })
            self._log(f"Retrieved {len(filtered)} relevant articles")

        except Exception as e:
            self.status = AgentStatus.FAILED
            context.add_trace(self.name, "retrieval_error", str(e))
            self._log(f"Retrieval failed: {e}")
            raise

        return context

    def _compute_similarity(
        self, query: str, category: str,
    ) -> list[dict[str, Any]]:
        """
        Compute similarity between query and KB articles.
        Uses TF-based scoring (simulates embedding cosine similarity).
        In production, this would use actual vector embeddings.
        """
        query_terms = set(re.findall(r'\w+', query.lower()))
        scored = []

        for article in self.kb_articles:
            article_terms = set(re.findall(r'\w+', article["content"].lower()))
            title_terms = set(re.findall(r'\w+', article["title"].lower()))

            # Term overlap score
            if not query_terms:
                overlap_score = 0.0
            else:
                content_overlap = len(query_terms & article_terms) / len(query_terms)
                title_overlap = len(query_terms & title_terms) / len(query_terms)
                overlap_score = 0.7 * content_overlap + 0.3 * title_overlap

            # Category boost
            category_boost = 0.3 if article.get("category") == category else 0.0

            score = min(overlap_score + category_boost, 1.0)

            scored.append({
                "article_id": article["id"],
                "title": article["title"],
                "content": article["content"],
                "category": article.get("category", ""),
                "score": round(score, 4),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored

    def _rerank(
        self, query: str, candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Re-rank candidates using a more detailed scoring pass.
        Simulates a cross-encoder re-ranker.
        """
        query_lower = query.lower()

        for candidate in candidates:
            content_lower = candidate["content"].lower()
            # Boost for exact phrase matches
            phrase_bonus = 0.0
            words = query_lower.split()
            for i in range(len(words) - 1):
                bigram = f"{words[i]} {words[i+1]}"
                if bigram in content_lower:
                    phrase_bonus += 0.05

            candidate["rerank_score"] = round(
                candidate["score"] + phrase_bonus, 4,
            )

        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates
