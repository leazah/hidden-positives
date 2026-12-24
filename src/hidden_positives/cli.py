"""Command-line interface for hidden-positives."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from hidden_positives.audit import (
    audit_judgments,
    cohen_kappa,
    consensus_judgments,
    format_judge_prompt,
)
from hidden_positives.demo import build_synthetic_benchmark
from hidden_positives.detector import detect_hidden_positive_candidates
from hidden_positives.io import (
    Qrels,
    Run,
    load_qrels,
    load_run,
    load_text_map,
    write_jsonl,
)
from hidden_positives.metrics import (
    analyze_rank_shift,
    compare_label_sets,
    merge_qrels_union,
)

_CORPUS_ID_KEYS = ("doc_id", "code_id", "id")
_CORPUS_TEXT_KEYS = ("code", "text", "content")
_QUERY_ID_KEYS = ("query_id", "qid", "id")
_QUERY_TEXT_KEYS = ("query", "text", "content")


def _parse_named_run(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        name, raw_path = spec.split("=", 1)
        return name.strip(), Path(raw_path.strip())
    p = Path(spec)
    return p.stem, p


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
    hp_pct = audit.hidden_positive_share * 100
    print(f"   Hidden-positive share among positives : {hp_pct:.1f}%\n")

    print(f"2) Model Ranking Shift (MRR@{args.k}, Original vs Unified Labels):")
    print(
        f"   Kendall tau-b = {rank_mrr.kendall_tau_b:+.3f} | "
        f"Spearman rho = {rank_mrr.spearman_rho:+.3f}"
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


def _cmd_audit(args: argparse.Namespace) -> int:
    if args.judge2 and not args.judge:
        raise SystemExit("--judge2 requires --judge")
    if (args.export_candidates or args.export_prompts) and not (args.run and args.corpus):
        raise SystemExit("--export-candidates / --export-prompts require --run and --corpus")

    orig_qrels = load_qrels(args.qrels)
    output: dict[str, object] = {}

    if args.judge:
        judge1 = load_qrels(args.judge)
        summary = audit_judgments(orig_qrels, judge1)
        output["judge_audit"] = summary.to_dict()
        if args.judge2:
            judge2 = load_qrels(args.judge2)
            summary2 = audit_judgments(orig_qrels, judge2)
            agreement = cohen_kappa(judge1, judge2)
            cons = consensus_judgments([judge1, judge2])
            cons_summary = audit_judgments(orig_qrels, cons)
            output["judge2_audit"] = summary2.to_dict()
            output["inter_judge_agreement"] = agreement.to_dict()
            output["consensus_audit"] = cons_summary.to_dict()

    candidates = []
    if args.run and args.corpus:
        run = load_run(args.run)
        corpus = load_text_map(args.corpus, id_keys=_CORPUS_ID_KEYS, text_keys=_CORPUS_TEXT_KEYS)
        queries = (
            load_text_map(args.queries, id_keys=_QUERY_ID_KEYS, text_keys=_QUERY_TEXT_KEYS)
            if args.queries
            else None
        )
        candidates = detect_hidden_positive_candidates(
            orig_qrels,
            run,
            corpus,
            queries,
            k=args.k,
            threshold=args.threshold,
        )
        flagged = [c for c in candidates if c.is_candidate_hidden_positive]
        output["cpu_detection"] = {
            "k": args.k,
            "threshold": args.threshold,
            "unlabeled_inspected": len(candidates),
            "flagged_candidates": len(flagged),
            "top_candidates": [c.to_dict() for c in candidates[:20]],
        }
        if args.export_candidates:
            write_jsonl([c.to_dict() for c in candidates], args.export_candidates)
        if args.export_prompts:
            if not queries:
                raise SystemExit("--export-prompts requires --queries")
            # Export ALL top-k retrieved pairs (including original positives) so unified
            # re-annotation preserves original positives in downstream audit/metrics.
            prompt_rows = []
            for qid in sorted(run):
                if qid not in queries:
                    continue
                rel_map = orig_qrels.get(qid, {})
                for rank, (did, ret_score) in enumerate(run[qid][: args.k], start=1):
                    if did not in corpus:
                        continue
                    prompt = format_judge_prompt(queries[qid], corpus[did])
                    prompt_rows.append(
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
            write_jsonl(prompt_rows, args.export_prompts)

    if not output:
        raise SystemExit("Provide --judge and/or (--run and --corpus) to audit.")

    if args.json:
        print(json.dumps(output, indent=2))
        return 0

    if "judge_audit" in output:
        ja = output["judge_audit"]
        assert isinstance(ja, dict)
        hp_pct = float(ja["hidden_positive_share"]) * 100
        ret_pct = float(ja["original_retention_rate"]) * 100
        agr_pct = float(ja["agreement_rate"]) * 100
        print("=== Original vs Judge Label Audit ===")
        print(f"Total pairs            : {ja['total_pairs']}")
        print(f"Orig=0, Judge=1 (HP)   : {ja['orig_0_judge_1']} ({hp_pct:.1f}% of judge pos)")
        print(f"Orig=1, Judge=0 (disag): {ja['orig_1_judge_0']} (retention={ret_pct:.1f}%)")
        print(f"Agreement / Cohen k    : {agr_pct:.1f}% / {float(ja['cohen_kappa']):.3f}")
    if "inter_judge_agreement" in output:
        ij = output["inter_judge_agreement"]
        ca = output["consensus_audit"]
        assert isinstance(ij, dict) and isinstance(ca, dict)
        ij_pct = float(ij["agreement_rate"]) * 100
        ca_pct = float(ca["hidden_positive_share"]) * 100
        print("\n=== Inter-Judge Agreement & Positive Consensus ===")
        print(
            f"Judge1 vs Judge2       : {ij_pct:.1f}% agreement, "
            f"Cohen kappa = {float(ij['cohen_kappa']):.3f} (n={ij['total_pairs']})"
        )
        print(
            f"Consensus hidden pos   : {ca['orig_0_judge_1']} / "
            f"{ca['judge_positive_total']} ({ca_pct:.1f}%)"
        )
    if "cpu_detection" in output:
        cd = output["cpu_detection"]
        assert isinstance(cd, dict)
        print("\n=== CPU Hidden-Positive Candidate Detection ===")
        print(f"Unlabeled top-{cd['k']} inspected : {cd['unlabeled_inspected']}")
        print(f"Flagged (>= {cd['threshold']})        : {cd['flagged_candidates']}")
        for c in candidates[:10]:
            ast_s = f"{c.ast_sim_to_positive:.3f}" if c.ast_sim_to_positive is not None else "n/a"
            print(
                f"  {c.query_id} {c.doc_id} rank={c.rank} "
                f"lex={c.lexical_sim_to_positive:.3f} ast={ast_s} "
                f"qcov={c.query_token_coverage:.3f} score={c.combined_score:.3f}"
            )
    return 0


def _cmd_metrics(args: argparse.Namespace) -> int:
    if args.bootstrap < 1:
        raise SystemExit("--bootstrap must be >= 1")
    orig_qrels: Qrels = load_qrels(args.qrels)
    adj_qrels: Qrels = load_qrels(args.adjusted)
    runs: dict[str, Run] = {}
    for spec in args.run:
        name, path = _parse_named_run(spec)
        if name in runs:
            raise SystemExit(f"Duplicate model name {name!r}; disambiguate with name=path.")
        runs[name] = load_run(path)

    # Use a single consistent query set across per-model comparisons and rank-shift
    effective_adjusted = (
        merge_qrels_union(orig_qrels, adj_qrels) if args.mode == "union" else adj_qrels
    )
    shared = set(orig_qrels) & set(effective_adjusted)
    qids = sorted(shared) if shared else sorted(set(orig_qrels) | set(effective_adjusted))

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
    print(hdr)
    for entry in rank_report.models:
        rep = comparisons[entry.model]
        ci_s = f"{rep.delta_mrr:+.4f} [{rep.ci95_delta_mrr[0]:+.3f},{rep.ci95_delta_mrr[1]:+.3f}]"
        print(
            f"{entry.model:<22} {rep.original.mrr:>9.4f} {rep.adjusted.mrr:>9.4f} "
            f"{ci_s:>24} {rep.original.ndcg:>10.4f} {rep.adjusted.ndcg:>9.4f}"
        )
    if len(runs) >= 2:
        print(
            f"\nRank stability ({args.primary_metric}@{args.k}): "
            f"Kendall tau-b = {rank_report.kendall_tau_b:+.3f}, "
            f"Spearman rho = {rank_report.spearman_rho:+.3f}"
        )
    return 0


def _cmd_prompt(args: argparse.Namespace) -> int:
    if args.code_file:
        code = Path(args.code_file).read_text(encoding="utf-8")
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
    p_demo.add_argument("--k", type=int, default=10, help="Retrieval cutoff k (default: 10).")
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
    p_audit.add_argument("--run", help="Retrieval run (TREC or JSONL) for CPU detection.")
    p_audit.add_argument("--corpus", help="JSONL corpus {doc_id, code} for CPU detection.")
    p_audit.add_argument("--queries", help="JSONL queries {query_id, query}.")
    p_audit.add_argument("--k", type=int, default=10, help="Top-k cutoff (default: 10).")
    p_audit.add_argument(
        "--threshold", type=float, default=0.45, help="CPU detector threshold (default: 0.45)."
    )
    p_audit.add_argument("--export-candidates", help="Save scored candidates as JSONL.")
    p_audit.add_argument("--export-prompts", help="Save Appendix A judge prompts as JSONL.")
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
    p_metrics.add_argument("--k", type=int, default=10, help="Cutoff k (default: 10).")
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
    p_prompt.add_argument("--code", help="Inline code snippet.")
    p_prompt.add_argument("--code-file", help="Path to a source file with the code snippet.")
    p_prompt.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_prompt.set_defaults(func=_cmd_prompt)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
