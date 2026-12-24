import math

import pytest

from hidden_positives.demo import build_synthetic_benchmark
from hidden_positives.metrics import (
    _paired_bootstrap_ci,
    _percentile,
    analyze_rank_shift,
    compare_label_sets,
    compute_metrics,
    kendall_tau_b,
    merge_qrels_union,
    resolve_evaluation,
    spearman_rho,
)

LOG3 = math.log2(3)  # discount of rank 2
LOG5 = math.log2(5)  # discount of rank 4


def _run(*doc_ids: str) -> list[tuple[str, float]]:
    return [(did, float(-rank)) for rank, did in enumerate(doc_ids)]


def _scores(res) -> tuple[float, float, float, float]:
    return (res.mrr, res.ndcg, res.recall, res.map_score)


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
    assert [(m.model, m.original_rank, m.adjusted_rank, m.rank_shift) for m in shift.models] == [
        ("semantic-generalizer", 3, 1, 2),
        ("lexical-bm25", 1, 2, -1),
        ("surface-overfit", 2, 3, -1),
    ]
    assert [m.original_score for m in shift.models] == pytest.approx([0.6, 0.75, 11 / 15])
    assert [m.adjusted_score for m in shift.models] == pytest.approx([1.0, 0.75, 11 / 15])
    assert [m.delta_score for m in shift.models] == pytest.approx([0.4, 0.0, 0.0])
    # One concordant and two discordant pairs; squared rank differences 4 + 1 + 1
    assert shift.kendall_tau_b == pytest.approx(-1 / 3)
    assert shift.spearman_rho == pytest.approx(-0.5)


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1, (0.0, 0.0, 0.0, 0.0)),
        (2, (0.5, (1 / LOG3) / (1 + 1 / LOG3), 1 / 3, 0.5 / 2)),
        (3, (0.5, (1 / LOG3) / (1 + 1 / LOG3 + 0.5), 1 / 3, 0.5 / 3)),
        (
            5,
            (
                0.5,
                (1 / LOG3 + 1 / LOG5 + 1 / math.log2(6)) / (1 + 1 / LOG3 + 0.5),
                1.0,
                (1 / 2 + 2 / 4 + 3 / 5) / 3,
            ),
        ),
    ],
)
def test_cutoffs_normalisation_and_caps(k, expected):
    # Three positives at ranks 2, 4 and 5: IDCG and AP are capped at k, recall is not
    qrels = {"q": {"a": 1, "b": 1, "c": 1}}
    res = compute_metrics(qrels, {"q": _run("x", "a", "y", "b", "c")}, k=k)
    assert _scores(res) == pytest.approx(expected)


def test_graded_labels_with_negative_grade_and_threshold():
    qrels = {"q": {"d1": 3, "d2": 1, "d3": 2, "d4": -1}}
    run = {"q": _run("d4", "d2", "d3", "d1")}
    assert _scores(compute_metrics(qrels, run)) == pytest.approx(
        (
            1 / 2,
            (1 / LOG3 + 3 / 2 + 7 / LOG5) / (7 + 3 / LOG3 + 1 / 2),
            1.0,
            (1 / 2 + 2 / 3 + 3 / 4) / 3,
        )
    )
    assert _scores(compute_metrics(qrels, run, positive_threshold=2)) == pytest.approx(
        (1 / 3, (3 / 2 + 7 / LOG5) / (7 + 3 / LOG3), 1.0, (1 / 3 + 2 / 4) / 2)
    )


def test_ndcg_and_recall_use_all_judged_positives_but_mrr_does_not():
    docs = [f"d{i:02d}" for i in range(1, 13)]
    run = {"q": _run(*docs)}
    top10 = {did: int(did == "d01") for did in docs[:10]}
    assert _scores(compute_metrics({"q": top10}, run)) == pytest.approx((1.0, 1.0, 1.0, 1.0))
    pooled = compute_metrics({"q": {**top10, "d11": 1, "d12": 1}}, run)
    assert _scores(pooled) == pytest.approx((1.0, 1 / (1 + 1 / LOG3 + 0.5), 1 / 3, 1 / 3))


def test_queries_averaged_by_default():
    # Queries without qrels are ignored; judged queries without a hit or a result count as 0
    qrels = {"q1": {"a": 1}, "q2": {"b": 0}, "q3": {"c": 1}}
    run = {"q1": _run("a"), "q2": _run("b"), "unjudged": _run("a")}
    res = compute_metrics(qrels, run)
    assert res.num_queries == 3
    assert res.per_query_mrr == {"q1": 1.0, "q2": 0.0, "q3": 0.0}
    assert _scores(res) == pytest.approx((1 / 3,) * 4)


def test_duplicate_query_ids_do_not_change_the_average():
    qrels, judged = {"q": {"a": 1}}, {"q": {"a": 0, "b": 1}}
    run = {"q": _run("b", "a")}
    res = compute_metrics(judged, run, query_ids=["q", "q"])
    assert (res.num_queries, res.mrr) == (1, 1.0)
    rep = compare_label_sets(qrels, judged, run, query_ids=["q", "q"])
    assert (rep.delta_mrr, rep.ci95_delta_mrr) == (0.5, (0.5, 0.5))
    assert resolve_evaluation(qrels, judged, query_ids=["r", "q", "r"]) == (judged, ["q", "r"])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"k": 0}, "k must be"),
        ({"positive_threshold": 0}, "positive_threshold"),
        ({"positive_threshold": -1}, "positive_threshold"),
    ],
)
def test_compute_metrics_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        compute_metrics({"q": {"a": 1}}, {"q": _run("a", "unjudged")}, **kwargs)


def test_merge_qrels_union():
    original = {"q1": {"a": 3, "b": 0}, "q2": {"c": 1}}
    adjusted = {"q1": {"a": 1, "b": 1}, "q3": {"z": 0}}
    assert merge_qrels_union(original, adjusted) == {
        "q1": {"a": 3, "b": 1},
        "q2": {"c": 1},
        "q3": {"z": 0},
    }


def test_unified_replaces_labels_while_union_keeps_original_positives():
    original, adjusted = {"q": {"a": 1, "b": 0}}, {"q": {"a": 0, "b": 1}}
    run = {"q": _run("a", "b")}
    unified = compare_label_sets(original, adjusted, run, mode="unified")
    assert _scores(unified.adjusted) == pytest.approx((0.5, 1 / LOG3, 1.0, 0.5))
    union = compare_label_sets(original, adjusted, run, mode="union")
    assert _scores(union.adjusted) == pytest.approx((1.0, 1.0, 1.0, 1.0))


def test_all_deltas_have_the_sign_adjusted_minus_original():
    rep = compare_label_sets(
        {"q": {"p": 1}}, {"q": {"p": 1, "h": 1, "missed": 1}}, {"q": _run("h", "p")}
    )
    assert rep.delta_mrr == pytest.approx(1 - 1 / 2)
    assert rep.delta_ndcg == pytest.approx((1 + 1 / LOG3) / (1 + 1 / LOG3 + 0.5) - 1 / LOG3)
    assert rep.delta_recall == pytest.approx(2 / 3 - 1)
    assert rep.delta_map == pytest.approx(2 / 3 - 1 / 2)


def test_evaluated_queries_per_mode():
    original = {f"q{i}": {f"d{i}": 1} for i in range(1, 5)}
    adjusted = {"q1": {"d1": 1, "a1": 1}, "q9": {"z": 1}}
    run = {f"q{i}": _run(f"a{i}", f"d{i}") for i in range(1, 5)}
    unified = compare_label_sets(original, adjusted, run, mode="unified")
    assert (unified.adjusted.num_queries, unified.delta_mrr) == (1, 0.5)
    union = compare_label_sets(original, adjusted, run, mode="union")
    assert (union.adjusted.num_queries, union.delta_mrr) == (4, 0.125)


@pytest.mark.parametrize("mode", ["unified", "union"])
def test_label_sets_without_common_query_are_rejected(mode):
    original, adjusted, run = {"q1": {"a": 1}}, {"Q1": {"a": 1}}, {"q1": _run("a")}
    with pytest.raises(ValueError, match="share no query id"):
        compare_label_sets(original, adjusted, run, mode=mode)
    with pytest.raises(ValueError, match="share no query id"):
        analyze_rank_shift(original, adjusted, {"m": run}, mode=mode)


def test_judged_share_of_the_retrieved_top_k():
    original = {"q": {"g": 1, "x": 0}}
    adjusted = {"q": {"a": 1}}
    run = {"q": _run("a", "g", "x", "unseen", "a")}

    def judged(mode: str, k: int = 10) -> float | None:
        return compare_label_sets(original, adjusted, run, mode=mode, k=k).judged_at_k

    assert judged("unified") == 1 / 4
    # Union also knows the original positive g, but x was never re-judged
    assert judged("union") == 2 / 4
    assert judged("unified", k=1) == 1.0
    empty = compare_label_sets(original, adjusted, {}, k=5)
    assert empty.judged_at_k is None
    assert empty.to_dict()["judged@5"] is None


def test_percentile_interpolates_between_order_statistics():
    values = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert _percentile(values, 0.025) == pytest.approx(0.1)
    assert _percentile(values, 0.975) == pytest.approx(3.9)
    assert _percentile([7.0], 0.975) == 7.0


@pytest.mark.parametrize("n_bootstrap", [2, 10, 20, 100, 1000, 1001])
def test_bootstrap_interval_is_symmetric_under_negation(n_bootstrap):
    diffs = [0.0, 0.5, -0.25, 1.0, 0.1]
    lo, hi = _paired_bootstrap_ci(diffs, n_bootstrap=n_bootstrap, seed=0)
    neg_lo, neg_hi = _paired_bootstrap_ci([-d for d in diffs], n_bootstrap=n_bootstrap, seed=0)
    assert lo < hi
    assert (neg_lo, neg_hi) == pytest.approx((-hi, -lo))


def test_bootstrap_interval_matches_binomial_quantiles():
    # d is the only original positive, at rank 2; the judge adds rank 1 for half of 10 queries.
    # The resampled mean gain is 0.05 * Binomial(10, 0.5), with 2.5% / 97.5% quantiles 2 and 8.
    original = {f"q{i}": {"d": 1, "h": 0} for i in range(10)}
    adjusted = {f"q{i}": {"d": 1, "h": int(i < 5)} for i in range(10)}
    run = {f"q{i}": _run("h", "d") for i in range(10)}
    rep = compare_label_sets(original, adjusted, run)
    assert rep.delta_mrr == pytest.approx(0.25)
    assert rep.ci95_delta_mrr == pytest.approx((0.1, 0.4))
    gain = (1 - 1 / LOG3) / 10
    assert rep.ci95_delta_ndcg == pytest.approx((2 * gain, 8 * gain))


def test_rank_correlations_with_partial_ties():
    # 4 concordant pairs, one tie in each sequence; average ranks 1.5, 1.5, 3, 4 / 1, 2.5, 2.5, 4
    x, y = [1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0]
    assert kendall_tau_b(x, y) == pytest.approx(4 / 5)
    assert spearman_rho(x, y) == pytest.approx(3.75 / 4.5)
    # A pair tied in both sequences counts in neither term: 2 concordant, 3 discordant
    y = [5.0, 5.0, 6.0, 4.0]
    assert kendall_tau_b(x, y) == pytest.approx(-1 / 5)
    assert spearman_rho(x, y) == pytest.approx(-1.5 / 4.5)


def test_rank_shift_with_tied_models():
    original, adjusted = {"q": {"p": 1}}, {"q": {"p": 1, "h": 1}}
    runs = {
        "A": {"q": _run("p")},
        "B": {"q": _run("p")},
        "C": {"q": _run("h", "p")},
        "D": {"q": _run("x", "y", "p")},
    }
    shift = analyze_rank_shift(original, adjusted, runs)
    assert [(m.model, m.original_rank, m.adjusted_rank, m.rank_shift) for m in shift.models] == [
        ("A", 1, 1, 0),
        ("B", 1, 1, 0),
        ("C", 3, 1, 2),
        ("D", 4, 4, 0),
    ]
    assert shift.kendall_tau_b == pytest.approx(3 / math.sqrt(5 * 3))
    assert shift.spearman_rho == pytest.approx(3 / math.sqrt(4.5 * 3))


@pytest.mark.parametrize(
    ("original", "adjusted", "rankings"),
    [
        ({"p": 1}, {"p": 1}, [("p",)]),  # a single model
        ({"p": 1}, {"p": 1, "h": 1}, [("p",), ("h", "p")]),  # tied under the adjusted labels
        ({"p": 1, "h": 1}, {"p": 1}, [("p",), ("h", "p")]),  # tied under the original labels
    ],
)
def test_undefined_rank_correlations_are_none(original, adjusted, rankings):
    runs = {f"m{i}": {"q": _run(*docs)} for i, docs in enumerate(rankings)}
    out = analyze_rank_shift({"q": original}, {"q": adjusted}, runs).to_dict()
    assert (out["kendall_tau_b"], out["spearman_rho"]) == (None, None)


def test_primary_metric_selects_the_score():
    qrels = {"q": {"a": 1, "b": 1, "c": 1}}
    runs = {"m": {"q": _run("x", "a", "y", "b", "c")}}
    expected = {
        "mrr": 1 / 2,
        "ndcg": (1 / LOG3) / (1 + 1 / LOG3 + 0.5),
        "recall": 1 / 3,
        "map": 1 / 6,
    }
    for metric, value in expected.items():
        shift = analyze_rank_shift(qrels, qrels, runs, k=3, primary_metric=metric)
        assert shift.models[0].original_score == pytest.approx(value)
    with pytest.raises(ValueError, match="Unknown metric"):
        analyze_rank_shift(qrels, qrels, runs, primary_metric="p@k")
