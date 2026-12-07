"""Held-out dataset v1.1.0: structure, evidence, independence from v1.0.0, and frozen files."""

from collections import Counter
import json
import re

import pytest

from app.services.document_processing.pdf_extractor import extract_pdf_text
from app.services.document_processing.text_chunker import chunk_extracted_pages
from evaluation.comparison import DEFAULT_BASELINE_PATH, DEFAULT_DEVELOPMENT_REPORT_PATH
from evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    DEFAULT_DOCUMENTS_DIR,
    HELDOUT_DATASET_PATH,
    HELDOUT_DOCUMENTS_DIR,
    DatasetError,
    file_sha256,
    load_dataset,
    normalize_whitespace,
    verify_evidence_in_pdfs,
)
from evaluation.datasets.source_documents import SOURCE_DOCUMENTS
from evaluation.datasets.source_documents_v1_1 import HELDOUT_SOURCE_DOCUMENTS
from evaluation.generate_pdfs import DOCUMENT_SETS, check_pdfs
from evaluation.metrics import match_evidence


# Recorded when v1.1.0 was frozen, before any retrieval was run on it.
HELDOUT_DATASET_SHA256 = "e3485e20a09c44b3ffd178122f3e8932d752bffb393de564ea13d80189f76ed9"
HELDOUT_PDF_SHA256 = {
    "fenwick_botanical_garden_faq.pdf": "98676328759f593cfb6272c4214ecd393f57bf980ce3c050205dbcd7a0342e45",
    "halvorsen_pier7_network_runbook.pdf": "fdf2ec0fd04709ec8b73aeda2d9a0f44d8c10d05e57b68aae86f38566f312351",
    "kestrel_field_app_release_notes.pdf": "6ad37f4e5b1c3db728886ba32391600ea80931585e40f753f9d57c3a90e405a4",
    "marlowe_court_unit4b_lease.pdf": "72d01a286f6fd2e911517338123277a1eec420a1e5d7f52e10a46757c80d1486",
    "orrin_valley_water_quality_2025.pdf": "322f0795d78b62c85c02178e41df1752918ad1dd337ab2bb4063db1e2d7509b4",
}
# Existing artefacts that Stage 21E must not change.
V1_DATASET_SHA256 = "3fcae3e4c014c50a173282b5b029b3c2ef2ea04af05a241fed2499384a0613be"
V1_PDF_SHA256 = {
    "brightwater_employee_handbook.pdf": "82848ccdd623713ee7bdfaff562516b52f800594fe33f6d7287dc07c6f593155",
    "corvane_travel_expense_policy.pdf": "8bbad33deae44c951d6351f922334adf526f6f128aa2a319e1e8351368b46589",
    "lumen_lg400_gateway_guide.pdf": "3b9cb953bc3762525bf1c47a700c2ab2d3c4c229dbcf6b943d51e06d7b3bb22e",
    "project_atlas_status_report.pdf": "8eda258904e66cb6cd4049253e9158e0bce1dc126e68e4536086d8d6ec0d305b",
}
STAGE20_BASELINE_SHA256 = "50314fbef94633d5cd3fc815351bfda6564d919261a290cdf97ffafee3669b1d"
STAGE21D_REPORT_SHA256 = "e65237f0f4f858844989ed7cb245909c1bd824edf3c09ddd6b647f315a2e8ed0"
# Unmodified report.json of the Stage 21E held-out run (run-20261204T080107Z).
STAGE21E_REPORT_PATH = DEFAULT_BASELINE_PATH.parent / "stage21e_heldout_semantic_vs_hybrid.json"
STAGE21E_REPORT_SHA256 = "8358ea54f51c38eb2ce76646906138d9d58465dd53968988e614dbd367ddccfe"

HELDOUT = load_dataset(HELDOUT_DATASET_PATH)
V1 = load_dataset(DEFAULT_DATASET_PATH)


def source_text(documents) -> str:
    return " ".join(block for document in documents for page in document.pages for block in page)


def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


# ---------------------------------------------------------------- frozen files


def test_heldout_dataset_and_pdfs_are_frozen() -> None:
    assert file_sha256(HELDOUT_DATASET_PATH) == HELDOUT_DATASET_SHA256
    assert {path.name: file_sha256(path) for path in HELDOUT_DOCUMENTS_DIR.glob("*.pdf")} == HELDOUT_PDF_SHA256


def test_existing_dataset_baseline_and_development_report_are_unchanged() -> None:
    assert file_sha256(DEFAULT_DATASET_PATH) == V1_DATASET_SHA256
    assert {path.name: file_sha256(path) for path in DEFAULT_DOCUMENTS_DIR.glob("*.pdf")} == V1_PDF_SHA256
    assert V1.dataset_version == "1.0.0" and len(V1.cases) == 22
    assert file_sha256(DEFAULT_BASELINE_PATH) == STAGE20_BASELINE_SHA256
    assert file_sha256(DEFAULT_DEVELOPMENT_REPORT_PATH) == STAGE21D_REPORT_SHA256


def test_archived_heldout_report_is_unchanged_and_describes_this_dataset() -> None:
    assert file_sha256(STAGE21E_REPORT_PATH) == STAGE21E_REPORT_SHA256
    report = json.loads(STAGE21E_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["dataset"]["version"] == "1.1.0"
    assert report["dataset"]["sha256"] == HELDOUT_DATASET_SHA256
    comparison = report["comparison"]
    assert (comparison["baseline_mode"], comparison["candidate_mode"]) == ("semantic", "hybrid")
    assert comparison["rank_change_counts"] == {"improved": 7, "unchanged": 35, "regressed": 0}


def test_heldout_pdfs_are_reproducible_from_source() -> None:
    sources, directory = DOCUMENT_SETS["1.1.0"]
    assert directory == HELDOUT_DOCUMENTS_DIR
    assert set(check_pdfs(directory, sources=sources).values()) == {"up-to-date"}
    assert set(check_pdfs(DEFAULT_DOCUMENTS_DIR, sources=DOCUMENT_SETS["1.0.0"][0]).values()) == {"up-to-date"}


# ---------------------------------------------------------------- structure


def test_version_and_shape() -> None:
    assert HELDOUT.dataset_version == "1.1.0"
    assert len(HELDOUT.documents) == 5
    assert len(HELDOUT.cases) == 51
    assert sum(case.answerable for case in HELDOUT.cases) == 42
    assert [document.filename for document in HELDOUT.documents] == [
        source.filename for source in HELDOUT_SOURCE_DOCUMENTS
    ]


def test_required_question_types_are_covered() -> None:
    counts = Counter(category for case in HELDOUT.cases for category in case.categories)
    for category in ("factual", "numeric", "date", "multi_section", "identifier", "distractor", "unanswerable"):
        assert counts[category] >= 4, category
    assert counts["identifier"] >= 15


def test_every_document_has_answerable_and_unanswerable_questions() -> None:
    for document in HELDOUT.documents:
        cases = [case for case in HELDOUT.cases if case.document_key == document.document_key]
        assert sum(case.answerable for case in cases) >= 6, document.document_key
        assert sum(not case.answerable for case in cases) >= 1, document.document_key


def test_multi_section_questions_need_several_evidence_items() -> None:
    for case in HELDOUT.cases:
        if "multi_section" in case.categories:
            assert len(case.evidence) >= 2, case.case_id


def test_identifier_questions_quote_the_identifier_or_ask_for_it() -> None:
    identifier_like = re.compile(r"\d+\.\d+\.\d+\.\d+|\b[A-Z]+-\d+|port \d+|/api/|\b\d+\.\d+\b|[a-z]+\.[a-z]+\.[a-z]+|\b[a-z]+-[a-z0-9]+-\d+\b|ISO")
    for case in HELDOUT.cases:
        if "identifier" in case.categories:
            text = case.question + " " + " ".join(item.text for item in case.evidence)
            assert identifier_like.search(text), case.case_id


# ---------------------------------------------------------------- evidence


def test_every_quote_is_on_its_stated_page() -> None:
    page_counts = verify_evidence_in_pdfs(HELDOUT, HELDOUT_DOCUMENTS_DIR)
    assert page_counts == {document.document_key: 4 for document in HELDOUT.documents}


def test_evidence_spans_all_pages() -> None:
    pages = Counter(item.page for case in HELDOUT.cases for item in case.evidence)
    assert set(pages) == {1, 2, 3, 4}


def test_a_wrong_page_is_detected(tmp_path) -> None:
    raw = json.loads(HELDOUT_DATASET_PATH.read_text(encoding="utf-8"))
    raw["cases"][0]["evidence"][0]["page"] = 4
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(DatasetError, match="NET-001-E1: quote not found on page 4"):
        verify_evidence_in_pdfs(load_dataset(path), HELDOUT_DOCUMENTS_DIR)


def test_every_quote_fits_inside_one_chunk_with_the_default_chunking() -> None:
    for document in HELDOUT.documents:
        path = HELDOUT_DOCUMENTS_DIR / document.filename
        chunks = chunk_extracted_pages(extract_pdf_text(path), document.document_key, document.filename)
        assert len(chunks) >= 5, document.document_key  # more chunks than the smallest K values
        for case in HELDOUT.cases:
            if case.document_key != document.document_key:
                continue
            for item in case.evidence:
                texts = [chunk.text for chunk in chunks if chunk.page_number == item.page]
                assert any(match_evidence(texts, {item.evidence_id: item.text})), item.evidence_id


# ---------------------------------------------------------------- independence from v1.0.0


def test_no_shared_documents_cases_or_questions() -> None:
    assert not {d.document_key for d in HELDOUT.documents} & {d.document_key for d in V1.documents}
    assert not {d.filename for d in HELDOUT.documents} & {d.filename for d in V1.documents}
    assert not {d.title for d in HELDOUT.documents} & {d.title for d in V1.documents}
    assert not {c.case_id for c in HELDOUT.cases} & {c.case_id for c in V1.cases}
    assert not {normalize_whitespace(c.question) for c in HELDOUT.cases} & {
        normalize_whitespace(c.question) for c in V1.cases
    }
    assert HELDOUT_DOCUMENTS_DIR != DEFAULT_DOCUMENTS_DIR


def test_no_evidence_quote_appears_in_the_other_dataset() -> None:
    v1_text = normalize_whitespace(source_text(SOURCE_DOCUMENTS))
    heldout_text = normalize_whitespace(source_text(HELDOUT_SOURCE_DOCUMENTS))
    for case in HELDOUT.cases:
        for item in case.evidence:
            assert normalize_whitespace(item.text) not in v1_text, item.evidence_id
    for case in V1.cases:
        for item in case.evidence:
            assert normalize_whitespace(item.text) not in heldout_text, item.evidence_id


def test_source_texts_share_no_eight_word_sequence() -> None:
    shared = word_ngrams(source_text(SOURCE_DOCUMENTS), 8) & word_ngrams(source_text(HELDOUT_SOURCE_DOCUMENTS), 8)
    assert shared == set()


def test_v1_entity_names_do_not_appear_in_heldout_text() -> None:
    heldout_text = source_text(HELDOUT_SOURCE_DOCUMENTS).lower()
    for name in ("corvane", "lumen", "lg-400", "brightwater", "atlas", "traveldesk"):
        assert name not in heldout_text, name


def test_generator_cli_checks_each_dataset_version(capsys) -> None:
    from evaluation.generate_pdfs import main

    assert main(["--dataset-version", "1.1.0", "--check"]) == 0
    assert "halvorsen_pier7_network_runbook.pdf" in capsys.readouterr().out
    assert main(["--check"]) == 0
    assert "corvane_travel_expense_policy.pdf" in capsys.readouterr().out
