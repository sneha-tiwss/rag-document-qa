"""Tests for loading and validating the evaluation dataset."""

import copy
import json

import pytest

from app.core.config import get_settings
from evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    DEFAULT_DOCUMENTS_DIR,
    DatasetError,
    load_dataset,
    verify_evidence_in_pdfs,
)


@pytest.fixture
def raw_dataset() -> dict:
    return json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))


def write(tmp_path, data) -> object:
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_committed_dataset_loads_and_has_the_required_coverage() -> None:
    dataset = load_dataset()

    assert 18 <= len(dataset.cases) <= 25
    assert len(dataset.documents) >= 4
    categories = {category for case in dataset.cases for category in case.categories}
    assert {"factual", "multi_section", "numeric", "date", "comparison", "distractor", "unanswerable"} <= categories
    assert sum(not case.answerable for case in dataset.cases) >= 3
    assert {case.document_key for case in dataset.cases} == {d.document_key for d in dataset.documents}


def test_every_evidence_quote_is_on_its_stated_page() -> None:
    page_counts = verify_evidence_in_pdfs(load_dataset(), DEFAULT_DOCUMENTS_DIR)

    assert set(page_counts.values()) == {3}


def test_evidence_quotes_fit_inside_the_default_chunk_overlap() -> None:
    # A quote no longer than CHUNK_OVERLAP is always wholly inside some chunk.
    overlap = get_settings().chunk_overlap
    for case in load_dataset().cases:
        for item in case.evidence:
            assert len(item.text) <= overlap, item.evidence_id


def test_relevant_pages_are_derived_from_evidence() -> None:
    case = next(case for case in load_dataset().cases if case.case_id == "ATL-004")

    assert case.relevant_pages == (3,)


def test_missing_file_and_invalid_json_raise_dataset_error(tmp_path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetError, match="not valid JSON"):
        load_dataset(bad)


def mutate(raw: dict, change) -> dict:
    data = copy.deepcopy(raw)
    change(data)
    return data


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["cases"][0].update(evidence=[]), "evidence"),
        (lambda d: d["cases"][0].update(key_facts=[]), "key fact"),
        (lambda d: d["cases"][0].update(categories=["unanswerable"]), "unanswerable"),
        (lambda d: d["cases"][4].update(evidence=d["cases"][0]["evidence"]), "must not have evidence"),
        (lambda d: d["cases"][4].update(categories=["factual"]), "unanswerable"),
        (lambda d: d["cases"][1].update(case_id=d["cases"][0]["case_id"]), "duplicate case_id"),
        (lambda d: d["cases"][0].update(document_key="unknown"), "unknown document"),
        (lambda d: d["cases"][0].update(categories=["opinion"]), "categories"),
        (lambda d: d["cases"][0].update(question=""), "question"),
        (lambda d: d["cases"][0].update(key_facts=[[]]), "alternative"),
        (lambda d: d["cases"][0].update(extra_field=1), "extra"),
        (lambda d: d["cases"][0]["evidence"][0].update(page=0), "page"),
        (lambda d: d["cases"][0]["evidence"][0].update(text="x" * 500), "text"),
        (lambda d: d["cases"][1]["evidence"][0].update(evidence_id="TRV-001-E1"), "duplicate evidence_id"),
        (lambda d: d["documents"].append(dict(d["documents"][0])), "duplicate"),
        (lambda d: d.update(dataset_version="v1"), "dataset_version"),
    ],
)
def test_schema_violations_are_rejected(tmp_path, raw_dataset, change, message) -> None:
    with pytest.raises(DatasetError, match=message):
        load_dataset(write(tmp_path, mutate(raw_dataset, change)))


def test_quote_missing_from_its_page_is_reported(tmp_path, raw_dataset) -> None:
    data = mutate(raw_dataset, lambda d: d["cases"][0]["evidence"][0].update(page=2))

    with pytest.raises(DatasetError, match="TRV-001-E1: quote not found on page 2"):
        verify_evidence_in_pdfs(load_dataset(write(tmp_path, data)), DEFAULT_DOCUMENTS_DIR)


def test_page_beyond_document_is_reported(tmp_path, raw_dataset) -> None:
    data = mutate(raw_dataset, lambda d: d["cases"][0]["evidence"][0].update(page=9))

    with pytest.raises(DatasetError, match="page 9 does not exist"):
        verify_evidence_in_pdfs(load_dataset(write(tmp_path, data)), DEFAULT_DOCUMENTS_DIR)


def test_missing_pdf_is_reported(tmp_path) -> None:
    with pytest.raises(DatasetError, match="missing PDF"):
        verify_evidence_in_pdfs(load_dataset(), tmp_path)
