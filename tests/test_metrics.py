import math

import pytest

from hidden_positives.demo import build_synthetic_benchmark
from hidden_positives.metrics import (
    analyze_rank_shift,
    compare_label_sets,
    compute_metrics,
    kendall_tau_b,
    spearman_rho,
)


def test_compute_metrics_binary_and_graded():
    qrels = {"q1": {"d1": 3, "d2": 1, "d3": 0}}
    run = {"q1": [("d2", 0.9), ("d1", 0.8), ("d3", 0.1)]}
    res = compute_metrics(qrels, run, k=3)
    assert res.mrr == pytest.approx(1.0)
    assert res.recall == pytest.approx(1.0)
    assert res.map_score == pytest.approx(1.0)
    # dcg = (2^1-1)/log2(2) + (2^3-1)/log2(3) = 1 + 7/log2(3)
    # idcg = 7/log2(2) + 1/log2(3)
    expected_ndcg = (1.0 + 7.0 / math.log2(3.0)) / (7.0 + 1.0 / math.log2(3.0))
    assert res.ndcg == pytest.approx(expected_ndcg)


def test_rank_correlations_and_ties():
    assert kendall_tau_b([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)
    assert kendall_tau_b([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) == pytest.approx(-1.0)
    assert spearman_rho([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) == pytest.approx(-1.0)
    # Constant vector -> 0.0 safely without division by zero
    assert kendall_tau_b([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0
    assert spearman_rho([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0


def test_synthetic_benchmark_rank_reversal_and_bootstrap_ci():
    bench = build_synthetic_benchmark()
    rep = compare_label_sets(
        bench.original_qrels,
        bench.complete_qrels,
        bench.runs["semantic-generalizer"],
        k=10,
        mode="unified",
        n_bootstrap=300,
        seed=7,
    )
    assert rep.original.mrr == pytest.approx(0.6)
    assert rep.adjusted.mrr == pytest.approx(1.0)
    assert rep.delta_mrr == pytest.approx(0.4)
    assert rep.ci95_delta_mrr[0] > 0.0

    shift = analyze_rank_shift(
        bench.original_qrels,
        bench.complete_qrels,
        bench.runs,
        k=10,
        mode="unified",
        primary_metric="mrr",
    )
    assert shift.models[0].model == "semantic-generalizer"
    assert shift.models[0].adjusted_rank == 1
    assert shift.models[0].rank_shift > 0
