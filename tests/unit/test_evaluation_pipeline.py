"""Unit tests for evaluation configuration, storage isolation and per-case evaluation."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.api.routes.documents import NO_RELEVANT_INFORMATION_ANSWER
from app.core.config import get_settings
from app.llm.base.base_provider import LLMConnectionError, LLMTimeoutError
from app.services.rag.answer_prompt import ANSWER_SYSTEM_PROMPT
from app.services.retrieval.semantic_retriever import RetrievedChunk
from evaluation.dataset import load_dataset
from evaluation.pipeline import (
    EvaluationConfig,
    ModeRetrieval,
    EvaluationSetupError,
    evaluate_case,
    isolated_vector_store,
)
from tests.evaluation_fakes import ScriptedLLM


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("QDRANT_LOCAL_STORAGE_PATH", str(tmp_path / "production-qdrant"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def case():
    return next(case for case in load_dataset().cases if case.case_id == "GW-003")


@pytest.fixture
def unanswerable_case():
    return next(case for case in load_dataset().cases if case.case_id == "GW-005")


def chunk(text: str, index: int = 0, page: int = 2, document_id: str = "eval-gateway_guide") -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        document_id=document_id,
        chunk_index=index,
        page_number=page,
        similarity_score=0.9 - index / 100,
        metadata={},
    )


EVIDENCE_CHUNK = chunk("When the uplink is lost, the LG-400 keeps collecting readings and stores up to 72 hours of readings in its offline buffer.", 3)
OTHER_CHUNK = chunk("The LG-300 buffers 24 hours of readings when offline.", 1, page=1)


# ---------------------------------------------------------------- config


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"k_values": ()}, "at least one K"),
        ({"k_values": (0,)}, "K values"),
        ({"k_values": (51,)}, "K values"),
        ({"answer_top_k": 0}, "K values"),
        ({"llm_judge": True}, "needs generated answers"),
        ({"retrieval_mode": "keyword"}, "retrieval mode must be one of"),
        ({"retrieval_mode": "both", "generate_answers": True}, "single retrieval mode"),
        ({"output_dir": Path("evaluation/datasets/documents/out")}, "dataset directories"),
        ({"output_dir": Path("evaluation/datasets")}, "dataset directories"),
    ],
)
def test_invalid_configuration_is_rejected(overrides, message) -> None:
    with pytest.raises(EvaluationSetupError, match=message):
        EvaluationConfig(**overrides).validate()


def test_retrieval_depth_covers_k_values_and_answer_top_k() -> None:
    assert EvaluationConfig(k_values=(1, 3)).retrieval_depth() == 3
    assert EvaluationConfig(k_values=(1, 3), generate_answers=True, answer_top_k=8).retrieval_depth() == 8
    assert EvaluationConfig(k_values=(10,), generate_answers=True, answer_top_k=2).retrieval_depth() == 10


@pytest.mark.parametrize(
    ("mode", "modes"), [("semantic", ("semantic",)), ("hybrid", ("hybrid",)), ("both", ("semantic", "hybrid"))]
)
def test_retrieval_mode_selects_the_modes_to_evaluate(mode, modes) -> None:
    config = EvaluationConfig(retrieval_mode=mode)
    config.validate()
    assert config.modes() == modes


def test_default_retrieval_mode_is_semantic() -> None:
    assert EvaluationConfig().retrieval_mode == "semantic"


def test_answer_top_k_defaults_to_retrieval_top_k() -> None:
    assert EvaluationConfig().effective_answer_top_k() == get_settings().retrieval_top_k


# ---------------------------------------------------------------- storage isolation


def test_isolated_store_uses_a_new_temporary_directory_and_removes_it(tmp_path) -> None:
    with isolated_vector_store(tmp_path) as store:
        path = store.storage_path
        assert path.parent == tmp_path.resolve()
        assert path.name.startswith("rag-eval-qdrant-")
        assert store.collection_name == "rag_evaluation_chunks"
        store.provider.run(lambda qdrant: qdrant.client.get_collections())
        assert path.exists()

    assert not path.exists()
    assert not (tmp_path / "production-qdrant").exists()


def test_isolated_store_is_cleaned_up_when_evaluation_fails(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with isolated_vector_store(tmp_path) as store:
            store.provider.run(lambda qdrant: qdrant.client.get_collections())
            path = store.storage_path
            raise RuntimeError("boom")

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_isolated_store_provider_is_closed_after_use(tmp_path) -> None:
    with isolated_vector_store(tmp_path) as store:
        provider = store.provider

    with pytest.raises(Exception):
        provider.get_document_record("anything")


def test_each_isolated_store_is_independent(tmp_path) -> None:
    with isolated_vector_store(tmp_path) as first, isolated_vector_store(tmp_path) as second:
        assert first.storage_path != second.storage_path


def test_store_overlapping_the_production_path_is_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QDRANT_LOCAL_STORAGE_PATH", str(tmp_path))
    get_settings.cache_clear()

    with pytest.raises(EvaluationSetupError, match="overlaps"):
        with isolated_vector_store(tmp_path):
            pass  # pragma: no cover

    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- evaluate_case


def run_case(case, retrieved=None, *, error=None, config=None, answer_factory=None, judge_factory=None):
    async def fake_retrieve(provider, service, document_id, question, depth, modes):
        return {mode: ModeRetrieval(chunks=list(retrieved or []), error=error) for mode in modes}

    mock = AsyncMock(side_effect=fake_retrieve)
    with patch("evaluation.pipeline.retrieve_for_modes", mock):
        result = asyncio.run(
            evaluate_case(
                case,
                "eval-gateway_guide",
                provider=object(),
                embedding_service=object(),
                config=config or EvaluationConfig(k_values=(1, 3)),
                answer_factory=answer_factory,
                judge_factory=judge_factory,
            )
        )
    return result, mock


def test_retrieval_uses_the_shared_endpoint_function_with_the_retrieval_depth(case) -> None:
    result, mock = run_case(case, [OTHER_CHUNK, EVIDENCE_CHUNK])

    provider, service, document_id, question, depth, modes = mock.await_args.args
    assert (document_id, question, depth, modes) == ("eval-gateway_guide", case.question, 3, ("semantic",))
    assert result.evidence_matches == [set(), {"GW-003-E1"}]
    assert result.metrics[1].reciprocal_rank == 0.0
    assert result.metrics[3].reciprocal_rank == 0.5
    assert result.answer is None and result.answer_check is None


def test_no_llm_is_used_unless_answers_are_enabled(case) -> None:
    with patch("evaluation.pipeline.create_llm_provider", side_effect=AssertionError("LLM called")):
        result, _ = run_case(case, [EVIDENCE_CHUNK])

    assert result.answer is None


def test_retrieval_error_is_recorded_and_scored_as_empty(case) -> None:
    result, _ = run_case(case, error="HTTP 503: Vector store is currently unavailable")

    assert result.retrieval_error == "HTTP 503: Vector store is currently unavailable"
    assert result.metrics[3].recall == 0.0


def test_answer_follows_the_ask_endpoint(case) -> None:
    ScriptedLLM.calls.clear()
    factory = lambda: ScriptedLLM(lambda prompt, system: "  Up to 72 hours.  ", provider="p", model="m")

    result, _ = run_case(
        case,
        [EVIDENCE_CHUNK, OTHER_CHUNK],
        config=EvaluationConfig(k_values=(1,), generate_answers=True, answer_top_k=1),
        answer_factory=factory,
    )

    prompt, system_prompt = ScriptedLLM.calls[-1]
    assert system_prompt == ANSWER_SYSTEM_PROMPT
    assert "72 hours of readings" in prompt and "LG-300" not in prompt  # only answer_top_k chunks
    assert result.answer == "Up to 72 hours."
    assert (result.answer_provider, result.answer_model) == ("p", "m")
    assert result.answer_sources == [EVIDENCE_CHUNK]
    assert result.answer_check.passed


def test_empty_retrieval_returns_fixed_answer_without_calling_the_llm(unanswerable_case) -> None:
    factory = lambda: (_ for _ in ()).throw(AssertionError("LLM called"))

    result, _ = run_case(
        unanswerable_case, [], config=EvaluationConfig(generate_answers=True), answer_factory=factory
    )

    assert result.answer == NO_RELEVANT_INFORMATION_ANSWER
    assert result.answer_provider is None
    assert result.answer_check.abstained and result.answer_check.passed


def test_llm_failure_is_recorded_with_the_safe_endpoint_message(case) -> None:
    class Down(ScriptedLLM):
        def _generate(self, prompt, system_prompt):
            raise LLMConnectionError("http://secret-host:11434 refused")

    result, _ = run_case(
        case,
        [EVIDENCE_CHUNK],
        config=EvaluationConfig(generate_answers=True),
        answer_factory=lambda: Down(lambda p, s: ""),
    )

    assert result.answer_error == "HTTP 503: LLM provider is currently unavailable"
    assert "secret-host" not in result.answer_error
    assert result.answer is None and result.answer_check is None


def test_llm_timeout_is_recorded_as_504(case) -> None:
    class Slow(ScriptedLLM):
        def _generate(self, prompt, system_prompt):
            raise LLMTimeoutError("http://secret-host:11434 timed out")

    result, _ = run_case(
        case,
        [EVIDENCE_CHUNK],
        config=EvaluationConfig(generate_answers=True),
        answer_factory=lambda: Slow(lambda p, s: ""),
    )

    assert result.answer_error == "HTTP 504: LLM provider timed out while generating an answer"
    assert "secret-host" not in result.answer_error
    assert result.answer is None and result.answer_check is None


def test_judge_runs_only_when_given_a_factory(case) -> None:
    answer = lambda: ScriptedLLM(lambda p, s: "72 hours")
    judge = lambda: ScriptedLLM(lambda p, s: "not json")
    config = EvaluationConfig(generate_answers=True, llm_judge=True)

    without, _ = run_case(case, [EVIDENCE_CHUNK], config=config, answer_factory=answer)
    with_judge, _ = run_case(case, [EVIDENCE_CHUNK], config=config, answer_factory=answer, judge_factory=judge)

    assert without.judge is None
    assert with_judge.judge.status == "invalid"
