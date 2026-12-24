"""Command-line interface for hidden-positives."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TypeVar

from hidden_positives.audit import (
    AuditSummary,
    audit_judgments,
    cohen_kappa,
    consensus_judgments,
    format_judge_prompt,
)
from hidden_positives.demo import build_synthetic_benchmark
from hidden_positives.detector import CandidateScore, detect_hidden_positive_candidates
from hidden_positives.io import (
    Qrels,
    Run,
    TextMap,
    load_qrels,
    load_run,
    load_text_map,
    open_text,
    round_or_none,
    write_jsonl,
)
from hidden_positives.metrics import (
    analyze_rank_shift,
    compare_label_sets,
    dedup_top_k,
    resolve_evaluation,
)

T = TypeVar("T")

_CORPUS_ID_KEYS = ("doc_id", "code_id", "docid", "id")
_CORPUS_TEXT_KEYS = ("code", "text", "content")
_QUERY_ID_KEYS = ("query_id", "qid", "id")
_QUERY_TEXT_KEYS = ("query", "text", "content")


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {raw!r}")
    return value


def _parse_named_run(spec: str) -> tuple[str, Path]:
    # An existing file wins, so that paths such as runs/lr=0.1/bm25.trec work
    if "=" in spec and not Path(spec).is_file():
        name, raw_path = (part.strip() for part in spec.split("=", 1))
        if not name or not raw_path:
            raise SystemExit(f"--run {spec!r}: expected a path or name=path")
        return name, Path(raw_path)
    p = Path(spec)
    return p.stem, p


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def _fmt(value: float | None, spec: str) -> str:
    """Format a statistic, showing undefined (None) values as n/a."""
    return "n/a" if value is None else format(value, spec)


def _load(loader: Callable[[str], T], path: str, option: str) -> T:
    """Load an input file, refusing one without any record."""
    data = loader(path)
    if not data:
        raise SystemExit(f"{option}: {path} contains no records")
    return data


def _check_query_ids(data: Qrels | Run, option: str, orig_qrels: Qrels) -> None:
    """Refuse a file sharing no query id with the original qrels; warn if only some match."""
    unknown = len(set(data) - set(orig_qrels))
    if unknown == len(data):
        raise SystemExit(f"{option} shares no query id with --qrels; check the id format.")
    if unknown:
        _warn(
            f"{unknown} of {len(data)} queries in {option} are not in --qrels; "
            "their pairs count as original label 0"
        )


def _hidden_positive_confirmation(orig_qrels: Qrels, judge1: Qrels, judge2: Qrels) -> AuditSummary:
    """Audit judge 1's hidden positives with judge 2 (judge columns of the paper's Table 3).

    Judge 1 takes the place of the original labels, so the retention rate of the result is the
    share of its hidden positives that judge 2 confirms.
    """
    pairs = [
        (qid, did)
        for qid, docs in judge1.items()
        for did, rel in docs.items()
        if rel >= 1 and orig_qrels.get(qid, {}).get(did, 0) < 1 and did in judge2.get(qid, {})
    ]
    return audit_judgments(judge1, judge2, pairs=pairs)


def _print_judge_audit(title: str, summary: AuditSummary) -> None:
    print(title)
    print(f"Total pairs            : {summary.total_pairs}")
    print(f"Orig=0, Judge=0        : {summary.orig_0_judge_0}")
    print(
        f"Orig=0, Judge=1 (HP)   : {summary.orig_0_judge_1} "
        f"({_fmt(summary.hidden_positive_share, '.1%')} of judge pos)"
    )
    print(
        f"Orig=1, Judge=0 (disag): {summary.orig_1_judge_0} "
        f"(retention={_fmt(summary.original_retention_rate, '.1%')})"
    )
    print(f"Orig=1, Judge=1        : {summary.orig_1_judge_1}")
    print(
        f"Agreement / Cohen k    : {_fmt(summary.agreement_rate, '.1%')} / "
        f"{_fmt(summary.cohen_kappa, '.3f')}"
    )


def _build_prompt_rows(
    run: Run, corpus: TextMap, queries: TextMap, orig_qrels: Qrels, k: int
) -> tuple[list[dict[str, object]], int]:
    """Return judge prompts for ALL top-k pairs, and the number skipped for lack of text.

    Original positives are included so that unified re-annotation covers them as well.
    """
    rows: list[dict[str, object]] = []
    skipped = 0
    for qid in sorted(run):
        rel_map = orig_qrels.get(qid, {})
        for rank, (did, ret_score) in enumerate(dedup_top_k(run[qid], k), start=1):
            if qid not in queries or did not in corpus:
                skipped += 1
                continue
            prompt = format_judge_prompt(queries[qid], corpus[did])
            rows.append(
                {
                    "query_id": qid,
                    "doc_id": did,
                    "rank": rank,
                    "retrieval_score": round(ret_score, 6),
                    "original_relevance": rel_map.get(did, 0),
                    "system_prompt": prompt["system"],
                    "user_prompt": prompt["user"],
                }
            )
    return rows, skipped


def _cmd_demo(args: argparse.Namespace) -> int:
    bench = build_synthetic_benchmark()
    audit = audit_judgments(bench.original_qrels, bench.complete_qrels)
    rank_mrr = analyze_rank_shift(
        bench.original_qrels,
        bench.complete_qrels,
        bench.runs,
        k=args.k,
        mode="unified",
        primary_metric="mrr",
    )
    rank_ndcg = analyze_rank_shift(
        bench.original_qrels,
        bench.complete_qrels,
        bench.runs,
        k=args.k,
        mode="unified",
        primary_metric="ndcg",
    )
    candidates = detect_hidden_positive_candidates(
        bench.original_qrels,
        bench.runs["semantic-generalizer"],
        bench.corpus,
        bench.queries,
        k=args.k,
        threshold=args.threshold,
    )
    flagged = [c for c in candidates if c.is_candidate_hidden_positive]
    true_alt_hits = sum(
        1 for c in flagged if bench.complete_qrels.get(c.query_id, {}).get(c.doc_id, 0) > 0
    )
    total_alt_in_pool = sum(
        1 for c in candidates if bench.complete_qrels.get(c.query_id, {}).get(c.doc_id, 0) > 0
    )
    precision = true_alt_hits / len(flagged) if flagged else 0.0
    recall = true_alt_hits / total_alt_in_pool if total_alt_in_pool else 0.0

    payload = {
        "note": (
            "Synthetic CPU demo illustrating the hidden-positives ranking "
            "distortion (arXiv:2612.33656)."
        ),
        "audit": audit.to_dict(),
        "rank_shift_mrr": rank_mrr.to_dict(),
        "rank_shift_ndcg": rank_ndcg.to_dict(),
        "cpu_detector_summary": {
            "unlabeled_candidates_inspected": len(candidates),
            "flagged_hidden_positives": len(flagged),
            "true_hidden_positives_in_pool": total_alt_in_pool,
            "detector_precision": round(precision, 4),
            "detector_recall": round(recall, 4),
            "threshold": args.threshold,
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print("=== Hidden Positives Synthetic CPU Demo (arXiv:2612.33656) ===")
    print("NOTE: Synthetic 10-query / 30-snippet Python benchmark (not official paper data).\n")
    print(f"1) Label Audit ({audit.total_pairs} query-code pairs):")
    print(f"   Orig=0, Judge=0 : {audit.orig_0_judge_0}")
    print(f"   Orig=0, Judge=1 : {audit.orig_0_judge_1}  (hidden positives)")
    print(f"   Orig=1, Judge=0 : {audit.orig_1_judge_0}  (reverse disagreements)")
    print(f"   Orig=1, Judge=1 : {audit.orig_1_judge_1}  (confirmed positives)")
    hp_share = _fmt(audit.hidden_positive_share, ".1%")
    print(f"   Hidden-positive share among positives : {hp_share}\n")

    print(f"2) Model Ranking Shift (MRR@{args.k}, Original vs Unified Labels):")
    print(
        f"   Kendall tau-b = {_fmt(rank_mrr.kendall_tau_b, '+.3f')} | "
        f"Spearman rho = {_fmt(rank_mrr.spearman_rho, '+.3f')}"
    )
    print(f"   {'Model':<22} {'Orig MRR':>9} {'Adj MRR':>9} {'Delta':>9} {'Rank':>10}")
    for m in rank_mrr.models:
        arrow = f"#{m.original_rank} -> #{m.adjusted_rank}"
        print(
            f"   {m.model:<22} {m.original_score:>9.4f} "
            f"{m.adjusted_score:>9.4f} {m.delta_score:>+9.4f} {arrow:>10}"
        )

    print(
        f"\n3) CPU Candidate Detector (threshold={args.threshold:.2f}, "
        f"on semantic-generalizer top-{args.k}):"
    )
    print(f"   Unlabeled candidates inspected : {len(candidates)}")
    print(
        f"   Flagged as hidden positives    : {len(flagged)} "
        f"(precision={precision * 100:.1f}%, recall={recall * 100:.1f}%)"
    )
    hdr = (
        f"   {'Query':<6} {'Doc':<10} {'Rank':>4} {'LexSim':>7} "
        f"{'ASTSim':>7} {'QCov':>7} {'Score':>7} {'Flag':>5}"
    )
    print(hdr)
    for c in candidates[:12]:
        ast_s = f"{c.ast_sim_to_positive:.3f}" if c.ast_sim_to_positive is not None else "  n/a"
        flag_s = "YES" if c.is_candidate_hidden_positive else "no"
        print(
            f"   {c.query_id:<6} {c.doc_id:<10} {c.rank:>4} "
            f"{c.lexical_sim_to_positive:>7.3f} {ast_s:>7} "
            f"{c.query_token_coverage:>7.3f} {c.combined_score:>7.3f} {flag_s:>5}"
        )
    return 0


def _check_audit_args(args: argparse.Namespace) -> None:
    """Reject input and export options without effect, before reading or writing any file."""
    if args.judge2 and not args.judge:
        raise SystemExit("--judge2 requires --judge")
    if args.run and len(args.run) > 1:
        raise SystemExit("audit accepts a single --run; call it once per model.")
    if (args.export_candidates or args.export_prompts) and not (args.run and args.corpus):
        raise SystemExit("--export-candidates / --export-prompts require --run and --corpus")
    if bool(args.run) != bool(args.corpus):
        raise SystemExit("--run and --corpus must be given together")
    if args.queries and not args.run:
        raise SystemExit("--queries requires --run and --corpus")
    if args.export_prompts and not args.queries:
        raise SystemExit("--export-prompts requires --queries")
    exports = [Path(p).resolve() for p in (args.export_candidates, args.export_prompts) if p]
    if len(exports) != len(set(exports)):
        raise SystemExit("--export-candidates and --export-prompts must be different files")
    if not (args.judge or args.run):
        raise SystemExit("Provide --judge and/or (--run and --corpus) to audit.")


def _cmd_audit(args: argparse.Namespace) -> int:
    _check_audit_args(args)
    orig_qrels = _load(load_qrels, args.qrels, "--qrels")
    output: dict[str, object] = {}

    if args.judge:
        judge1 = _load(load_qrels, args.judge, "--judge")
        _check_query_ids(judge1, "--judge", orig_qrels)
        summary = audit_judgments(orig_qrels, judge1)
        output["judge_audit"] = summary.to_dict()
    if args.judge2:
        judge2 = _load(load_qrels, args.judge2, "--judge2")
        _check_query_ids(judge2, "--judge2", orig_qrels)
        summary2 = audit_judgments(orig_qrels, judge2)
        agreement = cohen_kappa(judge1, judge2)
        cons_summary = audit_judgments(orig_qrels, consensus_judgments([judge1, judge2]))
        confirmation = _hidden_positive_confirmation(orig_qrels, judge1, judge2)
        if agreement.total_pairs == 0:
            _warn("--judge and --judge2 have no judged pair in common")
        output["judge2_audit"] = summary2.to_dict()
        output["inter_judge_agreement"] = agreement.to_dict()
        output["consensus_audit"] = cons_summary.to_dict()
        output["hidden_positive_confirmation"] = {
            "audited": confirmation.total_pairs,
            "confirmed": confirmation.orig_1_judge_1,
            "confirmation_rate": round_or_none(confirmation.original_retention_rate),
        }
    if args.run:
        output["cpu_detection"], candidates = _run_detection(args, orig_qrels)

    if args.json:
        print(json.dumps(output, indent=2))
        return 0

    if args.judge:
        _print_judge_audit("=== Original vs Judge Label Audit ===", summary)
    if args.judge2:
        _print_judge_audit("\n=== Original vs Judge 2 Label Audit ===", summary2)
        print("\n=== Inter-Judge Agreement & Positive Consensus ===")
        print(
            f"Judge1 vs Judge2       : {_fmt(agreement.agreement_rate, '.1%')} agreement, "
            f"Cohen kappa = {_fmt(agreement.cohen_kappa, '.3f')} (n={agreement.total_pairs})"
        )
        print(
            f"Consensus hidden pos   : {cons_summary.orig_0_judge_1} / "
            f"{cons_summary.orig_0_judge_1 + cons_summary.orig_1_judge_1} "
            f"({_fmt(cons_summary.hidden_positive_share, '.1%')})"
        )
        print(
            f"Judge1 HP confirmed    : {confirmation.orig_1_judge_1} / "
            f"{confirmation.total_pairs} by judge 2 "
            f"({_fmt(confirmation.original_retention_rate, '.1%')})"
        )
    if args.run:
        _print_detection(args, candidates)
    return 0


def _run_detection(
    args: argparse.Namespace, orig_qrels: Qrels
) -> tuple[dict[str, object], list[CandidateScore]]:
    """Run the CPU detector and write the exports; return the JSON report and the candidates."""
    run = _load(load_run, args.run[0], "--run")
    _check_query_ids(run, "--run", orig_qrels)
    load_corpus = partial(load_text_map, id_keys=_CORPUS_ID_KEYS, text_keys=_CORPUS_TEXT_KEYS)
    corpus = _load(load_corpus, args.corpus, "--corpus")
    load_queries = partial(load_text_map, id_keys=_QUERY_ID_KEYS, text_keys=_QUERY_TEXT_KEYS)
    queries = _load(load_queries, args.queries, "--queries") if args.queries else None

    retrieved = [did for ranked in run.values() for did, _ in dedup_top_k(ranked, args.k)]
    missing_docs = sum(did not in corpus for did in retrieved)
    if missing_docs == len(retrieved):
        raise SystemExit("No document retrieved by --run is in --corpus; check the id format.")
    missing_positives = sum(
        rel >= 1 and did not in corpus
        for qid in run
        for did, rel in orig_qrels.get(qid, {}).items()
    )
    missing_queries = sum(qid not in queries for qid in run) if queries is not None else 0
    for count, what in (
        (
            missing_docs,
            f"of {len(retrieved)} retrieved top-{args.k} pairs have no text in --corpus",
        ),
        (missing_positives, "original positives have no text in --corpus"),
        (missing_queries, f"of {len(run)} queries in --run have no text in --queries"),
    ):
        if count:
            _warn(f"{count} {what}")

    candidates = detect_hidden_positive_candidates(
        orig_qrels, run, corpus, queries, k=args.k, threshold=args.threshold
    )
    detection: dict[str, object] = {
        "k": args.k,
        "threshold": args.threshold,
        "unlabeled_inspected": len(candidates),
        "flagged_candidates": sum(c.is_candidate_hidden_positive for c in candidates),
        "retrieved_missing_from_corpus": missing_docs,
        "positives_missing_from_corpus": missing_positives,
        "queries_missing_text": missing_queries,
        "top_candidates": [c.to_dict() for c in candidates[:20]],
    }
    if args.export_candidates:
        write_jsonl([c.to_dict() for c in candidates], args.export_candidates)
    if args.export_prompts and queries is not None:
        rows, skipped = _build_prompt_rows(run, corpus, queries, orig_qrels, args.k)
        write_jsonl(rows, args.export_prompts)
        detection["prompts_exported"] = len(rows)
        detection["prompts_skipped"] = skipped
        if skipped:
            _warn(f"{skipped} retrieved pairs were not exported to --export-prompts (missing text)")
    return detection, candidates


def _print_detection(args: argparse.Namespace, candidates: list[CandidateScore]) -> None:
    print("\n=== CPU Hidden-Positive Candidate Detection ===")
    print(f"Unlabeled top-{args.k} inspected : {len(candidates)}")
    n_flagged = sum(c.is_candidate_hidden_positive for c in candidates)
    print(f"Flagged (>= {args.threshold})        : {n_flagged}")
    shown = candidates[:10]
    if len(candidates) > len(shown):
        print(f"Showing the {len(shown)} best-scored candidates:")
    for c in shown:
        print(
            f"  {c.query_id} {c.doc_id} rank={c.rank} "
            f"lex={c.lexical_sim_to_positive:.3f} ast={_fmt(c.ast_sim_to_positive, '.3f')} "
            f"qcov={c.query_token_coverage:.3f} score={c.combined_score:.3f}"
        )


def _warn_incomplete_inputs(
    orig_qrels: Qrels, adj_qrels: Qrels, runs: dict[str, Run], qids: list[str]
) -> None:
    """Report queries left out of the comparison or missing from a run."""
    evaluated = set(qids)
    for option, qrels in (("--qrels", orig_qrels), ("--adjusted", adj_qrels)):
        dropped = len(set(qrels) - evaluated)
        if dropped:
            _warn(f"{dropped} queries found only in {option} are excluded")
    for name, run in runs.items():
        absent = len(evaluated - set(run))
        if absent:
            _warn(f"{name}: no results for {absent} of {len(qids)} queries, which score 0")


def _cmd_metrics(args: argparse.Namespace) -> int:
    if args.bootstrap < 1:
        raise SystemExit("--bootstrap must be >= 1")
    orig_qrels = _load(load_qrels, args.qrels, "--qrels")
    adj_qrels = _load(load_qrels, args.adjusted, "--adjusted")
    runs: dict[str, Run] = {}
    for spec in args.run:
        name, path = _parse_named_run(spec)
        if name in runs:
            raise SystemExit(f"Duplicate model name {name!r}; disambiguate with name=path.")
        runs[name] = _load(load_run, str(path), "--run")

    # Use a single consistent query set across per-model comparisons and rank-shift
    _, qids = resolve_evaluation(orig_qrels, adj_qrels, mode=args.mode)
    _warn_incomplete_inputs(orig_qrels, adj_qrels, runs, qids)

    comparisons = {
        name: compare_label_sets(
            orig_qrels,
            adj_qrels,
            run,
            k=args.k,
            mode=args.mode,
            query_ids=qids,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
        )
        for name, run in runs.items()
    }
    for name, rep in comparisons.items():
        unjudged = rep.retrieved_pairs - rep.judged_pairs
        if unjudged:
            _warn(
                f"{name}: {unjudged} of {rep.retrieved_pairs} retrieved top-{args.k} pairs are "
                "unjudged and count as non-relevant"
            )
    rank_report = analyze_rank_shift(
        orig_qrels,
        adj_qrels,
        runs,
        k=args.k,
        mode=args.mode,
        primary_metric=args.primary_metric,
        query_ids=qids,
    )

    if args.json:
        payload = {
            "mode": args.mode,
            "k": args.k,
            "num_queries": len(qids),
            "models": {name: rep.to_dict() for name, rep in comparisons.items()},
            "rank_shift": rank_report.to_dict(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"=== Retrieval Metrics Comparison (mode={args.mode}, k={args.k}, n={len(qids)}) ===")
    hdr = (
        f"{'Model':<22} {'Orig MRR':>9} {'Adj MRR':>9} "
        f"{'dMRR (95% CI)':>24} {'Orig nDCG':>10} {'Adj nDCG':>9}"
    )
    # MRR and nDCG are always shown; add the metric that orders the table if it is another one
    extra_metric = args.primary_metric if args.primary_metric in ("recall", "map") else None
    if extra_metric:
        label = {"recall": "Recall", "map": "MAP"}[extra_metric]
        hdr += f" {'Orig ' + label:>11} {'Adj ' + label:>10}"
    print(f"{hdr} {'Judged':>7} {'Rank':>10}")
    for entry in rank_report.models:
        rep = comparisons[entry.model]
        ci_s = f"{rep.delta_mrr:+.4f} [{rep.ci95_delta_mrr[0]:+.3f},{rep.ci95_delta_mrr[1]:+.3f}]"
        row = (
            f"{entry.model:<22} {rep.original.mrr:>9.4f} {rep.adjusted.mrr:>9.4f} "
            f"{ci_s:>24} {rep.original.ndcg:>10.4f} {rep.adjusted.ndcg:>9.4f}"
        )
        if extra_metric:
            row += f" {entry.original_score:>11.4f} {entry.adjusted_score:>10.4f}"
        ranks = f"#{entry.original_rank} -> #{entry.adjusted_rank}"
        judged = None
        if rep.retrieved_pairs:  # rounded down, so that 100.0% always means fully judged
            judged = rep.judged_pairs * 1000 // rep.retrieved_pairs / 1000
        print(f"{row} {_fmt(judged, '.1%'):>7} {ranks:>10}")
    if len(runs) >= 2:
        print(
            f"\nRank stability ({args.primary_metric}@{args.k}): "
            f"Kendall tau-b = {_fmt(rank_report.kendall_tau_b, '+.3f')}, "
            f"Spearman rho = {_fmt(rank_report.spearman_rho, '+.3f')}"
        )
    return 0


def _cmd_prompt(args: argparse.Namespace) -> int:
    if args.code_file:
        with open_text(Path(args.code_file)) as fh:
            code = fh.read()
    elif args.code is not None:
        code = args.code
    else:
        raise SystemExit("Provide --code or --code-file")
    prompt = format_judge_prompt(args.query, code)
    if args.json:
        print(json.dumps(prompt, indent=2, ensure_ascii=False))
    else:
        print("--- SYSTEM PROMPT ---")
        print(prompt["system"])
        print("\n--- USER PROMPT ---")
        print(prompt["user"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hidden-positives",
        description=(
            "Audit hidden positives and evaluate code retrieval benchmarks (arXiv:2612.33656)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run the built-in synthetic CPU demonstration.")
    p_demo.add_argument(
        "--k", type=_positive_int, default=10, help="Retrieval cutoff k (default: 10)."
    )
    p_demo.add_argument(
        "--threshold", type=float, default=0.45, help="CPU candidate detector threshold."
    )
    p_demo.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_demo.set_defaults(func=_cmd_demo)

    p_audit = sub.add_parser(
        "audit",
        help="Audit qrels vs judge labels and/or detect CPU hidden-positive candidates.",
    )
    p_audit.add_argument("--qrels", required=True, help="Original qrels (TREC or JSONL).")
    p_audit.add_argument("--judge", help="Primary judge labels (TREC or JSONL).")
    p_audit.add_argument("--judge2", help="Second judge labels for agreement & consensus.")
    p_audit.add_argument(
        "--run",
        action="append",  # so that a repeated option is rejected instead of silently replaced
        help="Retrieval run (TREC or JSONL) for CPU detection; one per call.",
    )
    p_audit.add_argument("--corpus", help="JSONL corpus {doc_id, code} for CPU detection.")
    p_audit.add_argument("--queries", help="JSONL queries {query_id, query}.")
    p_audit.add_argument("--k", type=_positive_int, default=10, help="Top-k cutoff (default: 10).")
    p_audit.add_argument(
        "--threshold", type=float, default=0.45, help="CPU detector threshold (default: 0.45)."
    )
    p_audit.add_argument("--export-candidates", help="Save scored candidates as JSONL.")
    p_audit.add_argument(
        "--export-prompts", help="Save Appendix A judge prompts for all top-k pairs as JSONL."
    )
    p_audit.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_audit.set_defaults(func=_cmd_audit)

    p_metrics = sub.add_parser(
        "metrics",
        help="Compare retrieval metrics and rankings under original vs adjusted qrels.",
    )
    p_metrics.add_argument("--qrels", required=True, help="Original qrels (TREC or JSONL).")
    p_metrics.add_argument("--adjusted", required=True, help="Adjusted qrels (TREC or JSONL).")
    p_metrics.add_argument(
        "--run", action="append", required=True, help="Run as path or name=path (repeatable)."
    )
    p_metrics.add_argument("--k", type=_positive_int, default=10, help="Cutoff k (default: 10).")
    p_metrics.add_argument(
        "--mode",
        choices=("unified", "union"),
        default="unified",
        help="unified: evaluate on --adjusted; union: max(orig, adjusted).",
    )
    p_metrics.add_argument(
        "--primary-metric",
        choices=("mrr", "ndcg", "recall", "map"),
        default="mrr",
        help="Metric used for rank-shift correlation.",
    )
    p_metrics.add_argument(
        "--bootstrap", type=int, default=1000, help="Bootstrap resamples (default: 1000)."
    )
    p_metrics.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    p_metrics.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_metrics.set_defaults(func=_cmd_metrics)

    p_prompt = sub.add_parser(
        "prompt", help="Format a (query, code) pair with the Appendix A judge prompt."
    )
    p_prompt.add_argument("--query", required=True, help="Natural-language code search query.")
    p_code = p_prompt.add_mutually_exclusive_group()
    p_code.add_argument("--code", help="Inline code snippet.")
    p_code.add_argument("--code-file", help="Path to a source file with the code snippet.")
    p_prompt.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_prompt.set_defaults(func=_cmd_prompt)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:  # unreadable or malformed input files
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
