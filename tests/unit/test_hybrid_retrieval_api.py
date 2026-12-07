"""API tests for the server-side RETRIEVAL_MODE setting (search and ask endpoints).

Real: upload pipeline, PDF extraction, chunking, EmbeddingService,
QdrantVectorStore (in memory), VectorStoreProvider, SemanticRetriever,
HybridRetriever, BM25 and RRF. Fake: the embedding model (keyword counts) and
the LLM. No network access, no model download.

The fake model only "understands" fruit words, so semantic search cannot see
the identifier "8443"; keyword search can. For the query "apple port 8443"
with top_k=2:
  semantic order: page 1 (apple apple), page 2 (apple banana), page 3 (port 8443)
  keyword order:  page 3, page 1, page 2
  hybrid (RRF):   page 1, page 3, page 2
"""

from unittest.mock import patch

import httpx
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.routes import documents as routes
from app.api.routes.documents import get_llm_provider_factory, get_vector_store_provider
from app.core.config import get_settings
from app.llm.base.base_provider import BaseLLMProvider, LLMResponse
from app.main import app
from app.services.retrieval import hybrid_retriever
from app.services.retrieval.hybrid_retriever import (
    DocumentChunkCountMismatchError,
    HybridRetrievalError,
    HybridRetriever,
)
from app.services.retrieval.semantic_retriever import SemanticRetriever
from app.vector_store.provider import VectorStoreProvider, VectorStoreUnavailableError
from app.vector_store.qdrant_vector_store import QdrantVectorStore


UPLOAD_URL = "/api/v1/documents/upload"
COLLECTION = "hybrid-api-chunks"
KEYWORDS = ("apple", "banana", "cherry")
PAGES = ("apple apple orchard", "apple banana smoothie", "port 8443 settings")
QUERY = "apple port 8443"
NO_INFO = "I couldn't find relevant information in this document to answer your question."
SECRET_DETAIL = "chunk 3 of /srv/qdrant/secret-path"


class KeywordEmbeddingModel:
    def __init__(self, provider_ref: dict) -> None:
        self.provider_ref = provider_ref
        self.query_encodes = 0
        self.lock_states: list[bool] = []

    def encode(self, texts, **kwargs):
        if list(texts) == [QUERY] or (len(texts) == 1 and texts[0] in {QUERY, "zebra"}):
            self.query_encodes += 1
            self.lock_states.append(self.provider_ref["provider"]._lock.locked())
        vectors = np.array([[text.lower().count(word) for word in KEYWORDS] + [0.1] for text in texts], dtype=float)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class RecordingLLM(BaseLLMProvider):
    prompts: list[str] = []

    def _generate(self, prompt: str, system_prompt: str | None) -> LLMResponse:
        RecordingLLM.prompts.append(prompt)
        return LLMResponse(content="Port 8443.", provider="recording", model="rec-1")


@pytest.fixture(autouse=True)
def block_real_network():
    with patch.object(httpx.HTTPTransport, "handle_request", side_effect=AssertionError("network blocked")):
        yield


@pytest.fixture
def mode(tmp_path, monkeypatch):
    """Set RETRIEVAL_MODE for one test; returns a setter."""

    monkeypatch.setenv("QDRANT_LOCAL_STORAGE_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("QDRANT_COLLECTION_NAME", COLLECTION)
    monkeypatch.delenv("HYBRID_CANDIDATE_K", raising=False)
    monkeypatch.delenv("RRF_K", raising=False)

    def set_mode(value: str | None) -> None:
        if value is None:
            monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
        else:
            monkeypatch.setenv("RETRIEVAL_MODE", value)
        get_settings.cache_clear()

    set_mode(None)
    yield set_mode
    get_settings.cache_clear()


@pytest.fixture
def provider_ref():
    return {}


@pytest.fixture(autouse=True)
def model(provider_ref):
    fake = KeywordEmbeddingModel(provider_ref)
    with patch("app.services.embeddings.embedding_service.get_embedding_model", return_value=fake):
        yield fake


@pytest.fixture(autouse=True)
def provider(provider_ref):
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name=COLLECTION)
    vector_store_provider = VectorStoreProvider(store=store)
    provider_ref["provider"] = vector_store_provider
    app.dependency_overrides[get_vector_store_provider] = lambda: vector_store_provider
    RecordingLLM.prompts.clear()
    app.dependency_overrides[get_llm_provider_factory] = lambda: RecordingLLM
    yield vector_store_provider
    app.dependency_overrides.pop(get_vector_store_provider, None)
    app.dependency_overrides.pop(get_llm_provider_factory, None)
    vector_store_provider.close()
    client.close()


@pytest.fixture
def client(mode):
    with TestClient(app) as test_client:
        yield test_client


def build_pdf(page_texts) -> bytes:
    document = pymupdf.open()
    try:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        return document.tobytes()
    finally:
        document.close()


def upload(client, page_texts=PAGES) -> str:
    response = client.post(UPLOAD_URL, files={"file": ("doc.pdf", build_pdf(page_texts), "application/pdf")})
    assert response.status_code == 201, response.text
    return response.json()["document_id"]


def search(client, document_id, query=QUERY, top_k=2):
    return client.post(f"/api/v1/documents/{document_id}/search", json={"query": query, "top_k": top_k})


def ask(client, document_id, question=QUERY, top_k=2):
    return client.post(f"/api/v1/documents/{document_id}/ask", json={"question": question, "top_k": top_k})


# ---------------------------------------------------------------- mode selection


def test_default_mode_is_hybrid(client) -> None:
    document_id = upload(client)
    with patch.object(routes, "hybrid_search_chunks", wraps=routes.hybrid_search_chunks) as hybrid:
        response = search(client, document_id)

    assert get_settings().retrieval_mode == "hybrid"
    assert response.status_code == 200
    hybrid.assert_called_once()


def test_explicit_semantic_mode_never_uses_hybrid(client, mode) -> None:
    mode("semantic")
    document_id = upload(client)
    with patch.object(routes, "hybrid_search_chunks", side_effect=AssertionError("hybrid used")) as hybrid:
        response = search(client, document_id)

    assert get_settings().retrieval_mode == "semantic"
    assert response.status_code == 200
    assert [r["page_number"] for r in response.json()["results"]] == [1, 2]
    hybrid.assert_not_called()


def test_explicit_hybrid_mode_matches_the_default(client, mode) -> None:
    document_id = upload(client)
    default = search(client, document_id).json()
    mode("hybrid")

    assert search(client, document_id).json() == default


def test_hybrid_mode_search_uses_the_hybrid_retriever(client, mode) -> None:
    document_id = upload(client)
    mode("semantic")
    semantic = search(client, document_id).json()
    mode("hybrid")

    with patch.object(routes, "search_chunks", side_effect=AssertionError("semantic path used")):
        response = search(client, document_id)

    body = response.json()
    assert response.status_code == 200
    assert [r["page_number"] for r in body["results"]] == [1, 3]
    assert [r["page_number"] for r in semantic["results"]] == [1, 2]
    assert {r["metadata"]["page_number"] for r in body["results"]} == {1, 3}


def test_hybrid_response_schema_is_unchanged(client, mode) -> None:
    document_id = upload(client)
    semantic = search(client, document_id).json()
    mode("hybrid")
    hybrid = search(client, document_id).json()

    assert hybrid.keys() == semantic.keys() == {"document_id", "query", "result_count", "results"}
    for result in hybrid["results"]:
        assert result.keys() == {"text", "chunk_index", "page_number", "similarity_score", "metadata"}
        assert result["metadata"].keys() == {"original_filename", "page_number"}  # no fusion details


def test_hybrid_keyword_only_result_reports_its_cosine_similarity(client, mode) -> None:
    document_id = upload(client)
    semantic_scores = {r["page_number"]: r["similarity_score"] for r in search(client, document_id, top_k=3).json()["results"]}
    mode("hybrid")

    results = search(client, document_id).json()["results"]

    by_page = {r["page_number"]: r["similarity_score"] for r in results}
    assert by_page[3] == pytest.approx(semantic_scores[3], abs=1e-6)
    # Ordered by fusion, not by similarity: page 3 ranks above a chunk with a higher cosine.
    assert by_page[3] < semantic_scores[2]


def test_hybrid_ask_uses_hybrid_chunks_for_prompt_and_sources(client, mode) -> None:
    document_id = upload(client)
    mode("hybrid")

    response = ask(client, document_id)

    body = response.json()
    assert response.status_code == 200
    assert set(body) == {"document_id", "question", "answer", "provider", "model", "source_count", "sources"}
    assert [source["page_number"] for source in body["sources"]] == [1, 3]
    assert "port 8443 settings" in RecordingLLM.prompts[-1]
    assert "banana" not in RecordingLLM.prompts[-1]


def test_hybrid_settings_are_passed_to_the_retriever(client, mode, monkeypatch) -> None:
    document_id = upload(client)
    monkeypatch.setenv("HYBRID_CANDIDATE_K", "7")
    monkeypatch.setenv("RRF_K", "15")
    mode("hybrid")
    seen = {}
    original_fuse = routes.fuse_candidates

    def spy_fuse(query, candidates, *, candidate_k, rrf_k):
        seen.update(candidate_k=candidate_k, rrf_k=rrf_k, top_k=candidates.top_k)
        return original_fuse(query, candidates, candidate_k=candidate_k, rrf_k=rrf_k)

    with patch.object(routes, "fuse_candidates", spy_fuse), patch.object(
        HybridRetriever, "__init__", autospec=True, side_effect=HybridRetriever.__init__
    ) as init:
        search(client, document_id)

    assert seen == {"candidate_k": 7, "rrf_k": 15, "top_k": 2}
    assert init.call_args.kwargs["candidate_k"] == 7 and init.call_args.kwargs["rrf_k"] == 15


# ---------------------------------------------------------------- locking and embedding


def test_hybrid_lock_state_at_every_step(client, mode, provider, model) -> None:
    document_id = upload(client)
    mode("hybrid")
    states: dict[str, list[bool]] = {}

    def record(name, original):
        def wrapper(*args, **kwargs):
            states.setdefault(name, []).append(provider._lock.locked())
            return original(*args, **kwargs)

        return wrapper

    with patch.object(provider, "get_document_record", record("record", provider.get_document_record)), patch.object(
        SemanticRetriever, "search", record("semantic_search", SemanticRetriever.search)
    ), patch.object(
        QdrantVectorStore, "get_document_chunks", record("scroll", QdrantVectorStore.get_document_chunks)
    ), patch.object(
        hybrid_retriever, "bm25_scores", record("bm25", hybrid_retriever.bm25_scores)
    ), patch.object(
        hybrid_retriever, "reciprocal_rank_fusion", record("rrf", hybrid_retriever.reciprocal_rank_fusion)
    ):
        model.lock_states.clear()
        response = search(client, document_id)

    assert response.status_code == 200
    # record lookup: inside get_document_record the provider takes the lock itself,
    # so the call is made unlocked and the lookup then runs under the lock.
    assert states["record"] == [False]
    assert states["semantic_search"] == [True]
    assert states["scroll"] == [True]
    assert states["bm25"] == [False]
    assert states["rrf"] == [False]
    assert model.lock_states == [False]  # query embedding outside the lock


def test_record_lookup_runs_under_the_lock(client, mode, provider) -> None:
    document_id = upload(client)
    mode("hybrid")
    states = []
    original = QdrantVectorStore.get_document_record

    def spy(self, *args, **kwargs):
        states.append(provider._lock.locked())
        return original(self, *args, **kwargs)

    with patch.object(QdrantVectorStore, "get_document_record", spy):
        search(client, document_id)

    assert states == [True]


@pytest.mark.parametrize("endpoint", [search, ask])
@pytest.mark.parametrize("retrieval_mode", ["semantic", "hybrid"])
def test_query_is_embedded_exactly_once(client, mode, model, endpoint, retrieval_mode) -> None:
    document_id = upload(client)
    mode(retrieval_mode)
    model.query_encodes = 0

    assert endpoint(client, document_id).status_code == 200
    assert model.query_encodes == 1


# ---------------------------------------------------------------- errors and empty documents


def test_unknown_document_is_404_without_embedding(client, mode, model) -> None:
    mode("hybrid")
    model.query_encodes = 0

    assert search(client, "no-such-document").status_code == 404
    assert ask(client, "no-such-document").status_code == 404
    assert model.query_encodes == 0


def test_empty_document_returns_no_results_and_fixed_answer_in_hybrid_mode(client, mode, model) -> None:
    document_id = upload(client, ("", ""))
    mode("hybrid")
    model.query_encodes = 0

    with patch.object(routes, "hybrid_search_chunks", side_effect=AssertionError("retrieval ran")):
        search_response = search(client, document_id)
        ask_response = ask(client, document_id)

    assert search_response.json()["results"] == []
    assert ask_response.json()["answer"] == NO_INFO
    assert ask_response.json()["sources"] == []
    assert RecordingLLM.prompts == []
    assert model.query_encodes == 0


def test_real_chunk_count_mismatch_maps_to_safe_503(client, mode, provider) -> None:
    document_id = upload(client)
    # Remove one stored chunk behind the record's back.
    provider.run(
        lambda store: store.client.delete(
            collection_name=store.collection_name,
            points_selector=[store.point_id(document_id, 2)],
            wait=True,
        )
    )
    mode("hybrid")

    response = search(client, document_id)

    assert response.status_code == 503
    assert response.json() == {"detail": "Vector store is currently unavailable"}
    assert ask(client, document_id).status_code == 503
    assert RecordingLLM.prompts == []


@pytest.mark.parametrize(
    ("target", "error", "status", "detail"),
    [
        ("fetch", DocumentChunkCountMismatchError(SECRET_DETAIL), 503, "Vector store is currently unavailable"),
        ("fetch", hybrid_retriever.RetrievalOperationError(SECRET_DETAIL), 503, "Vector store is currently unavailable"),
        ("fetch", VectorStoreUnavailableError(SECRET_DETAIL), 503, "Vector store is currently unavailable"),
        ("fetch", hybrid_retriever.InvalidRetrievalInputError(SECRET_DETAIL), 500, "Retrieval is misconfigured on the server"),
        ("fetch", RuntimeError(SECRET_DETAIL), 500, "Unexpected retrieval failure"),
        ("fuse", HybridRetrievalError(SECRET_DETAIL), 503, "Vector store is currently unavailable"),
        ("fuse", RuntimeError(SECRET_DETAIL), 500, "Unexpected retrieval failure"),
    ],
)
def test_hybrid_errors_map_to_safe_responses(client, mode, target, error, status, detail) -> None:
    document_id = upload(client)
    mode("hybrid")
    patch_target = (
        patch.object(HybridRetriever, "fetch_candidates", side_effect=error)
        if target == "fetch"
        else patch.object(routes, "fuse_candidates", side_effect=error)
    )

    with patch_target:
        search_response = search(client, document_id)
        ask_response = ask(client, document_id)

    for response in (search_response, ask_response):
        assert response.status_code == status
        assert response.json() == {"detail": detail}
        assert "secret" not in response.text
    assert RecordingLLM.prompts == []


def test_provider_closed_maps_to_503_in_hybrid_mode(client, mode, provider) -> None:
    document_id = upload(client)
    mode("hybrid")
    with patch.object(provider, "run", side_effect=VectorStoreUnavailableError("closed")):
        response = search(client, document_id)

    assert response.status_code == 503


def test_hybrid_results_stay_inside_the_requested_document(client, mode) -> None:
    first = upload(client)
    second = upload(client, ("port 8443 settings port 8443", "cherry tart"))
    mode("hybrid")

    results = search(client, first, top_k=3).json()["results"]

    assert len(results) == 3
    assert all(r["metadata"]["original_filename"] == "doc.pdf" for r in results)
    texts = {r["text"] for r in results}
    assert texts == set(PAGES)
    assert {r["text"] for r in search(client, second, top_k=3).json()["results"]} == {
        "port 8443 settings port 8443",
        "cherry tart",
    }
