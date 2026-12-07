"""Command-line entry point for the RAG evaluation.

Level 1 (default, deterministic, no LLM):

    python -m evaluation.run_evaluation

Level 1 with generated answers (calls the configured LLM provider):

    python -m evaluation.run_evaluation --generate-answers

Compare semantic and hybrid retrieval on the same ingested documents, and
check the semantic results against the frozen Stage 20 baseline:

    python -m evaluation.run_evaluation --retrieval-mode both \
        --baseline evaluation/baselines/stage20_semantic_minilm.json

Held-out evaluation (dataset v1.1.0), compared with the Stage 21D development run:

    python -m evaluation.run_evaluation --retrieval-mode both \
        --dataset evaluation/datasets/heldout_v1_1/eval_dataset.json \
        --documents-dir evaluation/datasets/heldout_v1_1/documents \
        --development-report evaluation/baselines/stage21d_dev_semantic_vs_hybrid.json

Level 2, adding the optional LLM judge (explicit opt-in):

    python -m evaluation.run_evaluation --generate-answers --llm-judge

The embedding model configured by ``EMBEDDING_MODEL_NAME`` must be available
locally or downloadable; see the README section "RAG Evaluation".
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
import logging
from pathlib import Path
import sys

from evaluation.comparison import BaselineError, load_baseline, load_development_report
from evaluation.dataset import DEFAULT_DATASET_PATH, DEFAULT_DOCUMENTS_DIR, DatasetError
from evaluation.pipeline import (
    DEFAULT_OUTPUT_DIR,
    MODE_CHOICES,
    EvaluationConfig,
    EvaluationSetupError,
    run_evaluation,
)
from evaluation.reports import build_report, write_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.run_evaluation",
        description="Evaluate retrieval and answer quality on the synthetic dataset.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="dataset JSON file")
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS_DIR, help="directory of PDFs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="report directory")
    parser.add_argument(
        "--k", type=int, nargs="+", default=[1, 3, 5], metavar="K", help="K values for retrieval metrics"
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=MODE_CHOICES,
        default="semantic",
        help="retrieval to evaluate; 'both' compares semantic and hybrid on the same documents",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="saved report to check the semantic results against (read only)",
    )
    parser.add_argument(
        "--development-report",
        type=Path,
        default=None,
        help="saved 'both' report from the development dataset to show next to this run (read only)",
    )
    parser.add_argument(
        "--generate-answers",
        action="store_true",
        help="generate answers with the configured LLM provider and run the answer checks",
    )
    parser.add_argument("--answer-top-k", type=int, default=None, help="chunks sent to the LLM (default RETRIEVAL_TOP_K)")
    parser.add_argument(
        "--llm-provider", choices=["ollama", "gemini"], default=None, help="answer provider (default DEFAULT_LLM_PROVIDER)"
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="opt in to Level 2 LLM-as-a-judge scoring (requires --generate-answers)",
    )
    parser.add_argument(
        "--judge-provider", choices=["ollama", "gemini"], default=None, help="judge provider (default DEFAULT_LLM_PROVIDER)"
    )
    return parser


def config_from_args(args: argparse.Namespace) -> EvaluationConfig:
    return EvaluationConfig(
        dataset_path=args.dataset,
        documents_dir=args.documents_dir,
        output_dir=args.output_dir,
        k_values=tuple(sorted(set(args.k))),
        answer_top_k=args.answer_top_k,
        generate_answers=args.generate_answers,
        llm_provider=args.llm_provider,
        llm_judge=args.llm_judge,
        judge_provider=args.judge_provider,
        retrieval_mode=args.retrieval_mode,
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    config = config_from_args(args)

    try:
        baseline = load_baseline(args.baseline) if args.baseline is not None else None
        development = load_development_report(args.development_report) if args.development_report else None
        if development is not None and config.retrieval_mode != "both":
            raise EvaluationSetupError("--development-report needs --retrieval-mode both")
        run = asyncio.run(run_evaluation(config))
    except (DatasetError, EvaluationSetupError, BaselineError) as exc:
        print(f"Evaluation could not run: {exc}", file=sys.stderr)
        return 2

    json_path, markdown_path = write_reports(run, baseline=baseline, development=development)
    report = build_report(run, baseline=baseline, development=development)
    blocks = report["deterministic"]["retrieval_by_mode"] or {
        report["deterministic"]["retrieval"]["mode"]: report["deterministic"]["retrieval"]
    }
    for mode, block in blocks.items():
        print(f"Retrieval, {mode} mode (deterministic, macro-averaged over answerable questions):")
        for key, values in block["overall"].items():
            print(
                f"  {key}: precision={values['precision']} recall={values['recall']} "
                f"mrr={values['mrr']} hit_rate={values['hit_rate']}"
            )
    comparison = report["comparison"]
    if comparison:
        counts = comparison["rank_change_counts"]
        print(
            f"Rank changes ({comparison['candidate_mode']} vs {comparison['baseline_mode']}): "
            f"{counts['improved']} improved, {counts['unchanged']} unchanged, {counts['regressed']} regressed"
        )
        for criterion in comparison["acceptance"]["criteria"]:
            outcome = "not evaluated" if criterion["passed"] is None else ("pass" if criterion["passed"] else "FAIL")
            print(f"  [{outcome}] {criterion['description']}: {criterion['details']}")
        better = comparison["baseline_mode_better"]
        print(
            f"Cases where {comparison['baseline_mode']} does better: "
            + ("; ".join(f"{item['case_id']} ({', '.join(item['reasons'])})" for item in better) or "none")
        )
        if "identifier" in comparison["per_category"]:
            identifier = comparison["per_category"]["identifier"]
            print(f"Identifier questions ({identifier['questions']}):")
            for key in (key for key in identifier if key.startswith("k=")):
                values = identifier[key]
                print(
                    f"  {key}: recall {values[comparison['baseline_mode']]['recall']} -> "
                    f"{values[comparison['candidate_mode']]['recall']}, mrr "
                    f"{values[comparison['baseline_mode']]['mrr']} -> {values[comparison['candidate_mode']]['mrr']}"
                )
    if report["development_comparison"]:
        print("Development vs held-out comparison written to the report.")
    if report["baseline_check"]:
        check = report["baseline_check"]
        print(f"Baseline reproduced: {check['reproduced']} ({len(check['differences'])} differences)")
        for note in check.get("notes", []):
            print(f"  Note: {note}")
    summary = report["deterministic"]["answers"]["summary"]
    if summary:
        print(f"Answers (deterministic proxy checks): pass_rate={summary['pass_rate']}")
    judge = report["llm_judge"]["summary"]
    if judge:
        print(
            f"LLM judge (subjective): valid={judge['valid']}/{judge['judged']} "
            f"mean_correctness={judge['mean_correctness']}"
        )
    print(f"Weak or failed cases: {len(report['weak_cases'])}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
