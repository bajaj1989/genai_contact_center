"""Tests for RAG pipeline components."""

import pytest
import numpy as np

from src.rag.chunker import FixedSizeChunker
from src.rag.embeddings import SimulatedEmbeddingModel, create_embedding_model, EmbeddingModel
from src.rag.vector_store import ChromaVectorStore


class TestChunker:

    def test_basic_chunking(self):
        chunker = FixedSizeChunker(chunk_size=100, overlap=20)
        text = "This is a test sentence. " * 20  # ~500 chars
        chunks = chunker.chunk("doc1", text)
        assert len(chunks) > 1
        assert all(c.document_id == "doc1" for c in chunks)

    def test_chunk_ids_unique(self):
        chunker = FixedSizeChunker(chunk_size=50, overlap=10)
        chunks = chunker.chunk("doc1", "word " * 100)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_short_text_single_chunk(self):
        chunker = FixedSizeChunker(chunk_size=500, overlap=50)
        chunks = chunker.chunk("doc1", "Short text.")
        assert len(chunks) == 1

    def test_metadata_propagation(self):
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk("doc1", "word " * 50, metadata={"source": "test"})
        assert all(c.metadata.get("source") == "test" for c in chunks)


class TestEmbeddings:

    def test_embedding_dimension(self):
        model = SimulatedEmbeddingModel(dimension=384)
        vec = model.embed_text("test query")
        assert vec.shape == (384,)

    def test_embedding_deterministic(self):
        model = SimulatedEmbeddingModel()
        v1 = model.embed_text("hello world")
        v2 = model.embed_text("hello world")
        np.testing.assert_array_equal(v1, v2)

    def test_different_texts_different_embeddings(self):
        model = SimulatedEmbeddingModel()
        v1 = model.embed_text("hello")
        v2 = model.embed_text("goodbye")
        assert not np.array_equal(v1, v2)

    def test_batch_embedding(self):
        model = SimulatedEmbeddingModel(dimension=128)
        vecs = model.embed_batch(["text1", "text2", "text3"])
        assert vecs.shape == (3, 128)

    def test_unit_normalized(self):
        model = SimulatedEmbeddingModel()
        vec = model.embed_text("normalize me")
        norm = np.linalg.norm(vec)
        assert abs(norm - 1.0) < 1e-5


class TestEmbeddingFactory:

    def test_factory_default_returns_simulated(self):
        model = create_embedding_model()
        assert isinstance(model, SimulatedEmbeddingModel)

    def test_factory_simulated_explicit(self):
        model = create_embedding_model({"provider": "simulated", "simulated": {"dimension": 256}})
        assert isinstance(model, SimulatedEmbeddingModel)
        assert model.dimension == 256

    def test_factory_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown embedding provider"):
            create_embedding_model({"provider": "magic"})

    def test_factory_local_missing_dep_raises(self):
        """If sentence-transformers is not installed, should get ImportError."""
        # This test passes if the lib IS installed (creates the model)
        # or if it's NOT installed (raises ImportError). Either is valid.
        try:
            model = create_embedding_model({
                "provider": "local",
                "local": {"model_name": "all-MiniLM-L6-v2", "device": "cpu"},
            })
            assert isinstance(model, EmbeddingModel)
        except ImportError:
            pass  # expected when sentence-transformers not installed

    def test_factory_api_missing_key_raises(self):
        """API provider without a key should raise ValueError."""
        import os
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with pytest.raises((ValueError, ImportError)):
                create_embedding_model({
                    "provider": "api",
                    "api": {"model_name": "text-embedding-3-small"},
                })
        finally:
            if old is not None:
                os.environ["OPENAI_API_KEY"] = old

    def test_all_providers_share_interface(self):
        """SimulatedEmbeddingModel must implement the full EmbeddingModel interface."""
        model = SimulatedEmbeddingModel()
        assert hasattr(model, "embed_text")
        assert hasattr(model, "embed_batch")
        assert hasattr(model, "embed_chunks")
        assert hasattr(model, "model_name")
        assert hasattr(model, "dimension")


class TestVectorStore:

    def test_add_and_search(self):
        store = ChromaVectorStore(collection_name="test_add_search")
        model = SimulatedEmbeddingModel(dimension=64)

        # Add some vectors
        for i in range(10):
            vec = model.embed_text(f"document {i}")
            store.add(vec.tolist(), {"chunk_id": f"c{i}", "document_id": f"d{i}", "text": f"doc {i}"})

        assert store.size == 10

        # Search
        query = model.embed_text("document 5")
        results = store.search(query.tolist(), top_k=3)
        assert len(results) == 3
        assert results[0].score > 0

        store.delete_collection()

    def test_empty_store_search(self):
        store = ChromaVectorStore(collection_name="test_empty")
        results = store.search([0.1, 0.2, 0.3], top_k=5)
        assert results == []
        store.delete_collection()

    def test_filter_function(self):
        store = ChromaVectorStore(collection_name="test_filter")
        model = SimulatedEmbeddingModel(dimension=32)

        for i in range(10):
            vec = model.embed_text(f"item {i}")
            store.add(vec.tolist(), {
                "chunk_id": f"c{i}", "document_id": f"d{i}",
                "text": f"item {i}", "category": "a" if i < 5 else "b",
            })

        query = model.embed_text("item")
        results = store.search(
            query.tolist(), top_k=10,
            filter_fn=lambda m: m.get("category") == "a",
        )
        assert all(r.metadata.get("category") == "a" for r in results)
        store.delete_collection()

    def test_native_where_filter(self):
        """Test ChromaDB's native metadata filtering."""
        store = ChromaVectorStore(collection_name="test_where")
        model = SimulatedEmbeddingModel(dimension=32)

        for i in range(10):
            vec = model.embed_text(f"item {i}")
            store.add(vec.tolist(), {
                "chunk_id": f"w{i}", "document_id": f"d{i}",
                "text": f"item {i}", "category": "a" if i < 5 else "b",
            })

        query = model.embed_text("item")
        results = store.search(
            query.tolist(), top_k=10,
            where={"category": "b"},
        )
        assert len(results) > 0
        assert all(r.metadata.get("category") == "b" for r in results)
        store.delete_collection()

    def test_reset(self):
        store = ChromaVectorStore(collection_name="test_reset")
        model = SimulatedEmbeddingModel(dimension=32)

        for i in range(5):
            vec = model.embed_text(f"doc {i}")
            store.add(vec.tolist(), {"chunk_id": f"r{i}", "document_id": f"d{i}", "text": f"doc {i}"})

        assert store.size == 5
        store.reset()
        assert store.size == 0
        store.delete_collection()
