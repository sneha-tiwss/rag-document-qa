"""Unit tests for retrieval-mode comparison and baseline loading."""

import hashlib
import json

import pytest

from app.core.config import DEFAULT_EMBEDDING_MODEL_REVISION
from app.services.retrieval.semantic_retriever import RetrievedChunk
from evaluation.comparison import (
    DEFAULT_BASELINE_PATH,
    BaselineError,
    compare_modes,
    compare_with_baseline,
    first_relevant_rank,
    load_baseline,
    rank_status,
)
from evaluation.dataset import load_dataset
from evaluation.metrics import compute_retrieval_metrics
from evaluation.pipeline import CaseResult


STAGE20_BASELINE_SHA256 = "50314fbef94633d5cd3fc815351bfda6564d919261a290cdf97ffafee3669b1d"
K_VALUES = (1, 3, 5)
DATASET = load_dataset()
CASES = {case.case_id: case for case in DATASET.cases}


def result(case_id: str, first_rank: int | None, depth: int = 5) -> CaseResult:
    """A result whose first relevant chunk is at ``first_rank`` (None = not retrieved)."""

    case = CASES[case_id]
    evidence_ids = [item.evidence_id for item in case.evidence]
    matches = [set() for _ in range(depth)]
    if first_rank is not None:
        matches[first_rank - 1] = set(evidence_ids)
    chunks = [
        RetrievedChunk(text=f"t{i}", document_id=f"eval-{case.document_key}", chunk_index=i, page_number=1,
                       similarity_score=0.9 - i / 10, metadata={})
        for i in range(depth)
    ]
    out = CaseResult(case=case, document_id=f"eval-{case.document_key}", retrieved=chunks, evidence_matches=matches)
    out.metrics = {k: compute_retrieval_metrics(matches, evidence_ids, k) for k in K_VALUES}
    return out


def results(ranks: dict[str, int | None]) -> list[CaseResult]:
    return [result(case_id, rank) for case_id, rank in ranks.items()]


# ---------------------------------------------------------------- rank status


@pytest.mark.parametrize(
    ("before", "after", "status"),
    [(1, 1, "unchanged"), (3, 1, "improved"), (1, 2, "regressed"), (None, 3, "improved"),
     (2, None, "regressed"), (None, None, "unchanged")],
)
def test_rank_status_treats_missing_as_worst(before, after, status) -> None:
    assert rank_status(before, after) == status


def test_first_relevant_rank_uses_evidence_matches() -> None:
    assert first_relevant_rank(result("GW-001", 3)) == 3
    assert first_relevant_rank(result("GW-001", None)) is None


# ---------------------------------------------------------------- compare_modes


BASE = {"GW-001": None, "TRV-001": 1, "HB-003": 2, "ATL-002": 1, "GW-005": None}


def test_side_by_side_metrics_and_deltas() -> None:
    semantic = results(BASE)
    hybrid = results({**BASE, "GW-001": 3, "HB-003": 1})

    comparison = compare_modes(semantic, hybrid, K_VALUES)

    k5 = comparison["overall"]["k=5"]
    # 4 answerable questions. Semantic RR@5: 0, 1, 0.5, 1 -> 0.625. Hybrid: 1/3, 1, 1, 1 -> 0.8333.
    assert k5["semantic"]["mrr"] == 0.625
    assert k5["hybrid"]["mrr"] == pytest.approx(0.8333, abs=1e-4)
    assert k5["delta"]["mrr"] == pytest.approx(0.2083, abs=1e-4)
    assert k5["semantic"]["questions_evaluated"] == 4
    assert k5["semantic"]["questions_without_evidence"] == 1
    # Precision keeps the fixed denominator: one relevant chunk in the top 5 -> 0.2 each.
    assert k5["semantic"]["precision"] == pytest.approx(0.15)  # (0 + 0.2 + 0.2 + 0.2) / 4
    assert k5["hybrid"]["precision"] == 0.2
    assert comparison["overall"]["k=1"]["semantic"]["recall"] == 0.5


def test_rank_changes_are_classified_and_regressions_reported() -> None:
    semantic = results(BASE)
    hybrid = results({**BASE, "GW-001": 4, "TRV-001": 2})

    comparison = compare_modes(semantic, hybrid, K_VALUES)

    assert comparison["rank_changes"] == {
        "improved": ["GW-001"],
        "unchanged": ["HB-003", "ATL-002"],
        "regressed": ["TRV-001"],
    }
    by_id = {item["case_id"]: item for item in comparison["per_question"]}
    assert by_id["TRV-001"]["first_relevant_rank"] == {"semantic": 1, "hybrid": 2}
    assert comparison["acceptance"]["regressions"] == ["TRV-001"]
    criteria = {criterion["id"]: criterion for criterion in comparison["acceptance"]["criteria"]}
    assert criteria["no_rank_regressions"]["passed"] is False
    assert "TRV-001" in criteria["no_rank_regressions"]["details"]
    assert criteria["recall_and_mrr_do_not_decrease"]["passed"] is False  # MRR@1 drops
    assert comparison["acceptance"]["all_passed"] is False


def test_unanswerable_questions_are_listed_separately_and_excluded() -> None:
    comparison = compare_modes(results(BASE), results(BASE), K_VALUES)

    assert [item["case_id"] for item in comparison["per_question"]] == ["GW-001", "TRV-001", "HB-003", "ATL-002"]
    (unanswerable,) = comparison["unanswerable"]
    assert unanswerable["case_id"] == "GW-005"
    assert unanswerable["top_similarity"] == {"semantic": 0.9, "hybrid": 0.9}
    assert unanswerable["retrieved_chunk_indexes"]["hybrid"] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    ("rank", "passed", "target"),
    [(3, True, True), (1, True, True), (5, True, False), (None, False, False)],
)
def test_focus_case_gw001_acceptance(rank, passed, target) -> None:
    comparison = compare_modes(results(BASE), results({**BASE, "GW-001": rank}), K_VALUES)

    focus = comparison["focus_cases"]["GW-001"]
    criterion = comparison["acceptance"]["criteria"][0]
    assert criterion["id"] == "focus:GW-001"
    assert (criterion["passed"], criterion["target_met"]) == (passed, target)
    assert (focus["in_top_5"], focus["in_top_3"]) == (passed, target)


def test_all_criteria_pass_when_only_improvements() -> None:
    comparison = compare_modes(results(BASE), results({**BASE, "GW-001": 2}), K_VALUES)

    assert comparison["acceptance"]["all_passed"] is True
    assert comparison["rank_change_counts"] == {"improved": 1, "unchanged": 3, "regressed": 0}


def test_missing_focus_case_is_not_evaluated() -> None:
    comparison = compare_modes(results({"TRV-001": 1}), results({"TRV-001": 1}), K_VALUES)

    criterion = comparison["acceptance"]["criteria"][0]
    assert criterion["passed"] is None
    assert comparison["acceptance"]["all_passed"] is True


def test_per_document_comparison() -> None:
    comparison = compare_modes(results(BASE), results({**BASE, "GW-001": 1}), K_VALUES)

    gateway = comparison["per_document"]["gateway_guide"]["k=5"]
    assert gateway["semantic"]["recall"] == 0.0 and gateway["semantic"]["questions_evaluated"] == 1
    assert gateway["hybrid"]["recall"] == 1.0
    assert comparison["per_document"]["travel_policy"]["k=1"]["semantic"]["mrr"] == 1.0


def test_modes_must_cover_the_same_cases() -> None:
    with pytest.raises(ValueError, match="same cases"):
        compare_modes(results({"TRV-001": 1}), results({"HB-003": 1}), K_VALUES)


# ---------------------------------------------------------------- baseline


def test_stage20_baseline_file_is_the_unmodified_original() -> None:
    assert hashlib.sha256(DEFAULT_BASELINE_PATH.read_bytes()).hexdigest() == STAGE20_BASELINE_SHA256


def test_load_baseline_reads_the_stage20_report_without_changing_it() -> None:
    before = DEFAULT_BASELINE_PATH.read_bytes()

    baseline = load_baseline()

    assert DEFAULT_BASELINE_PATH.read_bytes() == before
    assert baseline["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert baseline["retrieval_mode"] == "semantic"  # the Stage 20 report predates the field
    assert baseline["dataset_version"] == "1.0.0"
    assert baseline["overall"]["k=5"]["recall"] == 0.9444
    assert baseline["first_relevant_rank"]["GW-001"] is None
    assert len(baseline["first_relevant_rank"]) == 18  # answerable questions only
    assert baseline["embedding_model_revision"] is None  # the Stage 20 report predates the field


def test_baseline_load_errors(tmp_path) -> None:
    with pytest.raises(BaselineError, match="not found"):
        load_baseline(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(BaselineError, match="valid JSON"):
        load_baseline(bad)
    bad.write_text(json.dumps({"deterministic": {}}), encoding="utf-8")
    with pytest.raises(BaselineError, match="structure"):
        load_baseline(bad)


REVISION = "1" * 40


def baseline_dict(**overrides):
    baseline = {
        "path": "b.json", "started_at": "t", "dataset_sha256": "abc", "embedding_model": "m",
        "embedding_model_revision": REVISION,
        "chunk_size": 1000, "chunk_overlap": 200, "retrieval_mode": "semantic",
        "overall": {"k=1": {"precision": 0.75, "recall": 0.75, "mrr": 0.75, "hit_rate": 0.75}},
        "first_relevant_rank": {"GW-001": None, "TRV-001": 1, "HB-003": 1, "ATL-002": 1},
    }
    baseline.update(overrides)
    return baseline


def check(baseline, ranks, revision=REVISION):
    return compare_with_baseline(
        baseline,
        results(ranks),
        (1,),
        dataset_sha256="abc",
        embedding_model="m",
        chunk_size=1000,
        chunk_overlap=200,
        embedding_model_revision=revision,
    )


def test_baseline_reproduced() -> None:
    outcome = check(baseline_dict(), {"GW-001": None, "TRV-001": 1, "HB-003": 1, "ATL-002": 1, "GW-005": None})

    assert outcome == {
        "baseline_file": "b.json",
        "baseline_started_at": "t",
        "baseline_mode": "semantic",
        "comparable": True,
        "reproduced": True,
        "differences": [],
        "notes": [],
    }


def test_baseline_differences_are_listed() -> None:
    outcome = check(baseline_dict(), {"GW-001": None, "TRV-001": 2, "HB-003": 1, "ATL-002": 1})

    assert outcome["reproduced"] is False
    assert "TRV-001 first relevant rank: baseline 1, now 2" in outcome["differences"]
    assert any(diff.startswith("mrr@1") for diff in outcome["differences"])


def test_baseline_with_different_dataset_or_model_is_not_comparable() -> None:
    outcome = check(baseline_dict(dataset_sha256="other", embedding_model="x"), {"TRV-001": 1})

    assert outcome["comparable"] is False and outcome["reproduced"] is False
    assert "dataset file differs from the baseline's" in outcome["differences"]


REPRODUCING_RANKS = {"GW-001": None, "TRV-001": 1, "HB-003": 1, "ATL-002": 1}


def test_baseline_with_a_different_revision_is_not_comparable() -> None:
    outcome = check(baseline_dict(), REPRODUCING_RANKS, revision="2" * 40)

    assert outcome["comparable"] is False and outcome["reproduced"] is False
    assert outcome["differences"] == [f"embedding model revision differs: {REVISION} vs {'2' * 40}"]


@pytest.mark.parametrize("missing", ["baseline", "run"])
def test_unrecorded_revision_is_noted_not_assumed_equal(missing) -> None:
    baseline = baseline_dict(embedding_model_revision=None) if missing == "baseline" else baseline_dict()
    outcome = check(baseline, REPRODUCING_RANKS, revision=None if missing == "run" else REVISION)

    # Older reports stay comparable on what they did record ...
    assert outcome["comparable"] is True and outcome["reproduced"] is True
    assert outcome["differences"] == []
    # ... but the check says the revision itself was not compared.
    assert len(outcome["notes"]) == 1
    assert "revisions were not compared" in outcome["notes"][0]
    assert outcome["notes"][0].startswith("the baseline report" if missing == "baseline" else "this run")


# The three reports archived before the revision field existed (format 1.0).
# Named explicitly so that baselines archived later, in format 1.1, are not
# expected to match these assertions.
ARCHIVED_1_0_REPORTS = tuple(
    DEFAULT_BASELINE_PATH.parent / name
    for name in (
        "stage20_semantic_minilm.json",
        "stage21d_dev_semantic_vs_hybrid.json",
        "stage21e_heldout_semantic_vs_hybrid.json",
    )
)


def test_archived_reports_are_format_1_0() -> None:
    for path in ARCHIVED_1_0_REPORTS:
        assert json.loads(path.read_bytes())["report_format_version"] == "1.0"


def stage20_check(baseline, revision):
    """Compare the Stage 20 ranks with themselves, so only the metadata rules decide the outcome."""

    return compare_with_baseline(
        baseline,
        results(baseline["first_relevant_rank"]),
        (),
        dataset_sha256=baseline["dataset_sha256"],
        embedding_model=baseline["embedding_model"],
        chunk_size=baseline["chunk_size"],
        chunk_overlap=baseline["chunk_overlap"],
        embedding_model_revision=revision,
    )


def test_format_1_0_baseline_against_a_1_1_run_is_comparable_but_revision_is_not_verified() -> None:
    outcome = stage20_check(load_baseline(), DEFAULT_EMBEDDING_MODEL_REVISION)

    assert outcome["comparable"] is True and outcome["reproduced"] is True
    assert outcome["differences"] == []
    assert outcome["notes"] == [
        "the baseline report does not record an embedding model revision, so the revisions were not compared"
    ]


def format_1_1_copy(tmp_path, revision):
    report = json.loads(DEFAULT_BASELINE_PATH.read_bytes())
    report["report_format_version"] = "1.1"
    report["configuration"]["embedding_model_revision"] = revision
    path = tmp_path / "format_1_1.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_format_1_1_baselines_compare_recorded_revisions(tmp_path) -> None:
    same = stage20_check(load_baseline(format_1_1_copy(tmp_path, DEFAULT_EMBEDDING_MODEL_REVISION)), DEFAULT_EMBEDDING_MODEL_REVISION)
    assert same["comparable"] is True and same["reproduced"] is True
    assert same["differences"] == [] and same["notes"] == []

    other = stage20_check(load_baseline(format_1_1_copy(tmp_path, "c" * 40)), DEFAULT_EMBEDDING_MODEL_REVISION)
    assert other["comparable"] is False and other["reproduced"] is False
    assert other["differences"] == [
        f"embedding model revision differs: {'c' * 40} vs {DEFAULT_EMBEDDING_MODEL_REVISION}"
    ]


def test_archived_reports_without_a_revision_still_load_unchanged() -> None:
    for path in ARCHIVED_1_0_REPORTS:
        before = path.read_bytes()
        assert "embedding_model_revision" not in json.loads(before)["configuration"]

        assert load_baseline(path)["embedding_model_revision"] is None
        if json.loads(before).get("comparison"):
            assert load_development_report(path)["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert path.read_bytes() == before


# ---------------------------------------------------------------- Stage 21E additions


from evaluation.comparison import DEFAULT_DEVELOPMENT_REPORT_PATH, compare_with_development, load_development_report
from evaluation.reports import _render_comparison, _render_development_comparison


def test_per_category_metrics_cover_answerable_questions_only() -> None:
    comparison = compare_modes(results(BASE), results({**BASE, "GW-001": 1}), K_VALUES)

    categories = comparison["per_category"]
    assert "unanswerable" not in categories
    numeric = categories["numeric"]
    expected = sum("numeric" in CASES[case_id].categories for case_id in BASE if CASES[case_id].answerable)
    assert numeric["questions"] == expected
    assert set(numeric) == {"questions", "k=1", "k=3", "k=5"}
    assert set(numeric["k=5"]) == {"semantic", "hybrid"}


def test_cases_where_semantic_does_better_list_rank_and_recall_losses() -> None:
    semantic = results(BASE)
    hybrid = results({**BASE, "TRV-001": 2, "ATL-002": None})

    better = {item["case_id"]: item["reasons"] for item in compare_modes(semantic, hybrid, K_VALUES)["baseline_mode_better"]}

    assert set(better) == {"TRV-001", "ATL-002"}
    assert better["TRV-001"][0] == "first relevant rank 1 -> 2"
    assert "recall@1 1.0 -> 0.0" in better["TRV-001"]
    assert better["ATL-002"][0] == "first relevant rank 1 -> not retrieved"


def test_cases_where_semantic_does_better_is_empty_without_losses() -> None:
    assert compare_modes(results(BASE), results({**BASE, "GW-001": 2}), K_VALUES)["baseline_mode_better"] == []


def test_development_report_is_the_archived_stage21d_run() -> None:
    before = DEFAULT_DEVELOPMENT_REPORT_PATH.read_bytes()

    development = load_development_report()

    assert DEFAULT_DEVELOPMENT_REPORT_PATH.read_bytes() == before
    assert development["dataset_version"] == "1.0.0"
    assert development["rank_change_counts"] == {"improved": 1, "unchanged": 17, "regressed": 0}
    assert development["regressions"] == [] and development["acceptance_all_passed"] is True
    assert development["overall"]["k=5"]["hybrid"]["recall"] == 1.0
    assert (development["hybrid"]["candidate_k"], development["hybrid"]["rrf_k"]) == (20, 60)


def test_development_report_errors(tmp_path) -> None:
    with pytest.raises(BaselineError, match="not found"):
        load_development_report(tmp_path / "missing.json")
    single_mode = tmp_path / "single.json"
    single_mode.write_text(json.dumps({"comparison": None}), encoding="utf-8")
    with pytest.raises(BaselineError, match="no mode comparison"):
        load_development_report(single_mode)
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"comparison": {"x": 1}}), encoding="utf-8")
    with pytest.raises(BaselineError, match="structure"):
        load_development_report(broken)


def development_check(comparison, **overrides):
    arguments = dict(
        dataset_version="1.1.0", dataset_sha256="other", case_count=5, answerable_cases=4,
        hybrid_settings={"candidate_k": 20, "rrf_k": 60},
    )
    arguments.update(overrides)
    return compare_with_development(load_development_report(), comparison, **arguments)


def test_development_and_heldout_figures_are_kept_apart() -> None:
    comparison = compare_modes(results(BASE), results({**BASE, "TRV-001": 2}), K_VALUES)

    outcome = development_check(comparison)

    recall5 = outcome["overall"]["k=5"]["recall"]
    assert recall5["development"] == {"semantic": 0.9444, "hybrid": 1.0, "delta": 0.0556}
    assert recall5["heldout"] == {
        "semantic": comparison["overall"]["k=5"]["semantic"]["recall"],
        "hybrid": comparison["overall"]["k=5"]["hybrid"]["recall"],
        "delta": comparison["overall"]["k=5"]["delta"]["recall"],
    }
    assert outcome["development"]["dataset_version"] == "1.0.0"
    assert outcome["heldout"]["dataset_version"] == "1.1.0"
    assert outcome["heldout"]["regressions"] == ["TRV-001"]
    assert outcome["same_dataset"] is False and outcome["same_hybrid_settings"] is True
    assert "Only the held-out figures test generalisation" in outcome["note"]


def test_development_comparison_flags_changed_settings_and_same_dataset() -> None:
    development = load_development_report()
    comparison = compare_modes(results(BASE), results(BASE), K_VALUES)

    outcome = development_check(
        comparison, dataset_sha256=development["dataset_sha256"], hybrid_settings={"candidate_k": 10, "rrf_k": 60}
    )

    assert outcome["same_dataset"] is True and outcome["same_hybrid_settings"] is False


def test_development_comparison_rejects_different_modes() -> None:
    comparison = compare_modes(results(BASE), results(BASE), K_VALUES, baseline_mode="hybrid", candidate_mode="semantic")
    with pytest.raises(ValueError, match="different modes"):
        development_check(comparison)


def test_markdown_shows_categories_semantic_wins_and_development_section() -> None:
    comparison = compare_modes(results(BASE), results({**BASE, "TRV-001": 2}), K_VALUES)

    markdown = "\n".join(_render_comparison(comparison, None) + _render_development_comparison(development_check(comparison)))

    assert "#### Cases where semantic does better than hybrid (rank or recall at any K)" in markdown
    assert "**TRV-001**" in markdown and "first relevant rank 1 -> 2" in markdown
    assert "#### Per category" in markdown
    assert "### Development versus held-out" in markdown
    assert "| Held-out | 0 | 3 | 1 | TRV-001 | no |" in markdown
    assert "| Development | 1 | 17 | 0 | none | yes |" in markdown
