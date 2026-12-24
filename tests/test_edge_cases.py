from pathlib import Path

import pytest

from hidden_positives.audit import audit_judgments, cohen_kappa, consensus_judgments
from hidden_positives.cli import main
from hidden_positives.detector import (
    ast_structural_similarity,
    detect_hidden_positive_candidates,
)
from hidden_positives.io import load_qrels, load_run, write_jsonl
from hidden_positives.metrics import analyze_rank_shift, compute_metrics


def test_partial_judge_sample_and_inter_judge_intersection():
    orig = {"q1": {"d1": 1, "d2": 0}, "q2": {"d3": 1}}
    judge_a = {"q1": {"d1": 1, "d2": 1}}  # q2 not in sample
    judge_b = {"q1": {"d1": 1, "d2": 1}, "q2": {"d3": 0}}
    # audit_judgments must only evaluate pairs present in judge_a (not penalize unjudged q2)
    summary = audit_judgments(orig, judge_a)
    assert summary.total_pairs == 2
    assert summary.orig_1_judge_0 == 0
    assert summary.original_retention_rate == pytest.approx(1.0)

    # cohen_kappa and consensus must evaluate on intersection of judged pairs
    ag = cohen_kappa(judge_a, judge_b)
    assert ag.total_pairs == 2
    assert ag.agreement_rate == pytest.approx(1.0)
    cons = consensus_judgments([judge_a, judge_b])
    assert cons == {"q1": {"d1": 1, "d2": 1}}


def test_detector_never_flags_uninformative_query_or_zero_content():
    qrels = {"q1": {"d_pos": 1}}
    run = {"q1": [("d_unrel", 0.99)]}
    corpus = {
        "d_pos": "def sort_items(xs):\n    return sorted(xs)\n",
        "d_unrel": "x = 12345\n",
    }
    cands = detect_hidden_positive_candidates(qrels, run, corpus, {"q1": "#####"}, threshold=0.3)
    assert len(cands) == 1
    assert cands[0].combined_score == 0.0
    assert not cands[0].is_candidate_hidden_positive

    # Indented method parses cleanly via textwrap.dedent
    m1 = "    def f(self, x):\n        return x * 2\n"
    m2 = "def g(self, y):\n    return y * 2\n"
    assert ast_structural_similarity(m1, m2) == pytest.approx(1.0)


def test_dedup_in_memory_run_and_validation_errors(tmp_path: Path):
    qrels = {"q1": {"d1": 1}}
    dup_run = {"q1": [("d1", 0.9), ("d1", 0.8)]}
    res = compute_metrics(qrels, dup_run, k=5)
    assert res.recall == pytest.approx(1.0)
    assert res.ndcg == pytest.approx(1.0)

    with pytest.raises(ValueError):
        analyze_rank_shift(qrels, qrels, {"m": dup_run}, mode="invalid")

    # JSONL qrels missing relevance field raises ValueError
    bad_q = tmp_path / "bad.jsonl"
    write_jsonl([{"query_id": "q1", "doc_id": "d1"}], bad_q)
    with pytest.raises(ValueError):
        load_qrels(bad_q)

    # JSONL run without score preserves line order
    no_score = tmp_path / "run.jsonl"
    write_jsonl(
        [{"query_id": "q1", "doc_id": "z_first"}, {"query_id": "q1", "doc_id": "a_second"}],
        no_score,
    )
    assert [d for d, _ in load_run(no_score)["q1"]] == ["z_first", "a_second"]

    # CLI rejects duplicate model names and bootstrap < 1
    good_q = tmp_path / "q.qrels"
    good_q.write_text("q1 0 d1 1\n", encoding="utf-8")
    good_r = tmp_path / "r.trec"
    good_r.write_text("q1 Q0 d1 1 0.9 r\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(
            [
                "metrics",
                "--qrels",
                str(good_q),
                "--adjusted",
                str(good_q),
                "--run",
                str(good_r),
                "--run",
                str(good_r),
            ]
        )
    with pytest.raises(SystemExit):
        main(
            [
                "metrics",
                "--qrels",
                str(good_q),
                "--adjusted",
                str(good_q),
                "--run",
                str(good_r),
                "--bootstrap",
                "0",
            ]
        )
