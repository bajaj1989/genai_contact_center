"""
Track 2 - Embedding Generation
Supports three providers via config:
  - "local"     : sentence-transformers model downloaded to disk
  - "api"       : OpenAI embedding API
  - "simulated" : deterministic hash-based (for testing, no deps)
"""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from src.rag.chunker import Chunk


# ── Abstract Interface ──────────────────────────────────────────────

class EmbeddingModel(ABC):
    """Common interface every embedding provider must implement."""

    model_name: str
    dimension: int

    @abstractmethod
    def embed_text(self, text: str) -> np.ndarray:
        """Return a 1-D float32 numpy vector for a single text."""
        ...

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed multiple texts. Override for providers that support batching natively."""
        return np.array([self.embed_text(t) for t in texts])

    def embed_chunks(self, chunks: list[Chunk]) -> list[dict[str, Any]]:
        """Embed Chunk objects and return dicts ready for the vector store."""
        results = []
        for chunk in chunks:
            embedding = self.embed_text(chunk.text)
            results.append({
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "text": chunk.text,
                "embedding": embedding.tolist(),
                "metadata": chunk.metadata,
            })
        return results


# ── Provider 1: Local (sentence-transformers) ───────────────────────

class LocalEmbeddingModel(EmbeddingModel):
    """
    Runs a HuggingFace sentence-transformers model locally.

    First call downloads the weights to `cache_dir`.
    After that, no internet is needed.

    Install:  pip install sentence-transformers
    Popular models (all free, Apache-2 / MIT):
      - all-MiniLM-L6-v2          (384-dim, 80 MB, fast)
      - all-mpnet-base-v2         (768-dim, 420 MB, higher quality)
      - paraphrase-MiniLM-L3-v2   (384-dim, 60 MB, fastest)
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        cache_dir: str = "models/",
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for local embeddings.\n"
                "Install it with:  pip install sentence-transformers"
            )

        os.makedirs(cache_dir, exist_ok=True)
        self.model_name = model_name
        self._model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=cache_dir,
        )
        self.dimension = self._model.get_sentence_embedding_dimension()
        self._device = device

    def embed_text(self, text: str) -> np.ndarray:
        vec = self._model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        return vec.astype(np.float32)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """sentence-transformers handles batching efficiently on GPU/CPU."""
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vecs.astype(np.float32)


# ── Provider 2: API (OpenAI) ────────────────────────────────────────

class ApiEmbeddingModel(EmbeddingModel):
    """
    Calls the OpenAI embeddings API.

    Requires:
      - pip install openai
      - OPENAI_API_KEY environment variable set

    Models:
      - text-embedding-3-small   (1536-dim, cheapest)
      - text-embedding-3-large   (3072-dim, highest quality)
      - text-embedding-ada-002   (1536-dim, legacy)
    """

    # Dimension lookup for known models
    _DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(self, model_name: str = "text-embedding-3-small", api_key: str | None = None):
        try:
            import openai
        except ImportError:
            raise ImportError(
                "openai is required for API embeddings.\n"
                "Install it with:  pip install openai"
            )

        self.model_name = model_name
        self.dimension = self._DIMENSIONS.get(model_name, 1536)
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not resolved_key:
            raise ValueError(
                "OpenAI API key not found. Set the OPENAI_API_KEY environment variable "
                "or pass api_key= to ApiEmbeddingModel."
            )
        self._client = openai.OpenAI(api_key=resolved_key)

    def embed_text(self, text: str) -> np.ndarray:
        response = self._client.embeddings.create(input=[text], model=self.model_name)
        vec = np.array(response.data[0].embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """OpenAI supports up to 2048 texts per request."""
        response = self._client.embeddings.create(input=texts, model=self.model_name)
        vecs = np.array([d.embedding for d in response.data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


# ── Provider 3: Simulated (testing) ─────────────────────────────────

class SimulatedEmbeddingModel(EmbeddingModel):
    """
    Deterministic hash-based embeddings for testing.
    No external dependencies, no GPU, no API key.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.model_name = "simulated-embedding-v1"

    def embed_text(self, text: str) -> np.ndarray:
        text_hash = hashlib.sha256(text.lower().encode()).hexdigest()
        seed = int(text_hash[:8], 16)
        rng = np.random.RandomState(seed)
        vec = rng.randn(self.dimension).astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec


# ── Factory ─────────────────────────────────────────────────────────

def create_embedding_model(config: dict | None = None) -> EmbeddingModel:
    """
    Build the right embedding model from config.

    Usage:
        import yaml
        with open("config/pipeline_config.yaml") as f:
            cfg = yaml.safe_load(f)
        model = create_embedding_model(cfg["embedding"])

    Or override at runtime:
        model = create_embedding_model({"provider": "local", "local": {"model_name": "all-MiniLM-L6-v2"}})
    """
    if config is None:
        return SimulatedEmbeddingModel()

    provider = config.get("provider", "simulated")

    if provider == "local":
        local_cfg = config.get("local", {})
        return LocalEmbeddingModel(
            model_name=local_cfg.get("model_name", "all-MiniLM-L6-v2"),
            device=local_cfg.get("device", "cpu"),
            cache_dir=local_cfg.get("cache_dir", "models/"),
        )

    elif provider == "api":
        api_cfg = config.get("api", {})
        return ApiEmbeddingModel(
            model_name=api_cfg.get("model_name", "text-embedding-3-small"),
            api_key=api_cfg.get("api_key"),
        )

    elif provider == "simulated":
        sim_cfg = config.get("simulated", {})
        return SimulatedEmbeddingModel(
            dimension=sim_cfg.get("dimension", 384),
        )

    else:
        raise ValueError(
            f"Unknown embedding provider: '{provider}'. "
            f"Use 'local', 'api', or 'simulated'."
        )
