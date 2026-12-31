"""The backend must fit Render Free (512 MB): nothing heavy at startup, one model, bounded inference."""

import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import settings
from app.core.errors import DocumentProcessingError
from app.ingestion.parser import DocumentParser
from app.main import app, lifespan
from app.rag.embeddings import EmbeddingModelUnavailableError, EmbeddingService, ONNXEmbeddingEngine, embedding_service

HEAVY = ["torch", "transformers", "sentence_transformers", "onnxruntime", "pandas", "pymupdf", "groq", "google.genai", "streamlit"]


def test_importing_the_app_loads_no_heavy_library():
    code = f"import sys, app.main; print([m for m in {HEAVY} if m in sys.modules])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ.copy())
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]"


async def _start_in_production(monkeypatch, cached):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(embedding_service, "_is_model_cached", lambda name: cached)
    monkeypatch.setattr(embedding_service, "_get_model", lambda: pytest.fail("model loaded at startup"))
    async with lifespan(app):
        pass


@pytest.mark.asyncio
async def test_production_startup_does_not_load_the_model(monkeypatch):
    await _start_in_production(monkeypatch, cached=True)


@pytest.mark.asyncio
async def test_production_startup_fails_when_model_files_are_missing(monkeypatch):
    with pytest.raises(EmbeddingModelUnavailableError):
        await _start_in_production(monkeypatch, cached=False)


def test_simultaneous_first_requests_share_one_model(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_ALLOW_HASH_FALLBACK", False)  # as in production
    service = EmbeddingService()
    loads = []

    def slow_loader(model_dir):
        loads.append(model_dir)
        time.sleep(0.2)
        return SimpleNamespace(
            get_embedding_dimension=lambda: 384,
            encode=lambda texts, **kwargs: np.ones((len(texts), 384), dtype=np.float32),
        )

    service._onnx_loader = slow_loader
    monkeypatch.setattr(service, "_resolve_snapshot_dir", lambda name: "/model")
    results = []
    threads = [threading.Thread(target=lambda: results.append(service.embed_text("x"))) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(loads) == 1
    assert len(results) == 5  # none failed while another thread was still loading


def _real_engine():
    snapshot = embedding_service._resolve_snapshot_dir("BAAI/bge-small-en-v1.5")
    if not snapshot:
        pytest.skip("embedding model is not downloaded")
    return ONNXEmbeddingEngine(snapshot)


def test_padding_to_the_text_keeps_the_same_vectors():
    """Vectors already stored were made with padding to 512; new ones must match them."""
    engine = _real_engine()
    texts = ["short", "The supplier must confirm every delivery date in writing. " * 8, "word " * 700]
    new = engine.encode(texts)
    engine.tokenizer.enable_padding(length=512)
    old = engine.encode(texts, batch_size=8)
    np.testing.assert_allclose(new, old, atol=1e-5)


def test_short_text_is_not_padded_to_512():
    engine = _real_engine()
    assert len(engine.tokenizer.encode_batch(["short"])[0].ids) < 10


def test_csv_over_the_limit_stops_early(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CHUNKS_PER_DOCUMENT", 3)
    header = b"id,name\n"
    assert len(DocumentParser.parse("ok.csv", header + b"1,a\n" * 3).sections) == 3
    with pytest.raises(DocumentProcessingError, match="too long"):
        DocumentParser.parse("big.csv", header + b"1,a\n" * 4)
