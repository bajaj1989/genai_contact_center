"""
Track 2 - Document Chunking Strategies
Implements multiple chunking approaches for RAG pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Chunk:
    """A single chunk of text with metadata."""
    chunk_id: str
    document_id: str
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any]
    token_count: int = 0


class FixedSizeChunker:
    """Chunk documents into fixed-size windows with overlap."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document_id: str, text: str, metadata: dict | None = None) -> list[Chunk]:
        metadata = metadata or {}
        chunks = []
        start = 0
        chunk_idx = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            # Try to break at sentence boundary
            if end < len(text):
                last_period = text.rfind('.', start, end)
                if last_period > start + self.chunk_size // 2:
                    end = last_period + 1

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Chunk(
                    chunk_id=f"{document_id}_chunk_{chunk_idx:03d}",
                    document_id=document_id,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                    metadata={**metadata, "chunk_index": chunk_idx},
                    token_count=len(chunk_text.split()),
                ))
                chunk_idx += 1

            start = end - self.overlap if end < len(text) else end

        return chunks
