"""Retrieval metrics (MRR@k, nDCG@k, Recall@k, MAP@k), bootstrap CIs, and rank-shift analysis.

Notes on conventions:
- AP@k normalizes by min(#relevant, k) (capped AP@k), rather than trec_eval's total #relevant.
- Duplicate doc_ids in an in-memory run are deduplicated keeping first occurrence.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from hidden_positives.io import Qrels, Run

_VALID_MODES = frozenset({"unified", "union"})


@dataclass(frozen=True)
class MetricsResult:
    """Aggregated and per-query retrieval metrics at cutoff k."""

    k: int
    num_queries: int
    mrr: float
    ndcg: float
    recall: float
    map_score: float
    per_query_mrr: dict[str, float]
    per_query_ndcg: dict[str, float]
    per_query_recall: dict[str, float]
    per_query_map: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "k": self.k,
            "num_queries": self.num_queries,
            f"mrr@{self.k}": round(self.mrr, 6),
            f"ndcg@{self.k}": round(self.ndcg, 6),
            f"recall@{self.k}": round(self.recall, 6),
            f"map@{self.k}": round(self.map_score, 6),
        }


@dataclass(frozen=True)
class ComparisonReport:
    """Comparison of retrieval metrics under original vs adjusted relevance labels."""

    k: int
    mode: str
    original: MetricsResult
    adjusted: MetricsResult
    delta_mrr: float
    delta_ndcg: float
    delta_recall: float
    delta_map: float
    ci95_delta_mrr: tuple[float, float]
    ci95_delta_ndcg: tuple[float, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "k": self.k,
            "mode": self.mode,
            "original": self.original.to_dict(),
            "adjusted": self.adjusted.to_dict(),
            "delta_mrr": round(self.delta_mrr, 6),
            "delta_ndcg": round(self.delta_ndcg, 6),
            "delta_recall": round(self.delta_recall, 6),
            "delta_map": round(self.delta_map, 6),
            "ci95_delta_mrr": [
                round(self.ci95_delta_mrr[0], 6),
                round(self.ci95_delta_mrr[1], 6),
            ],
            "ci95_delta_ndcg": [
                round(self.ci95_delta_ndcg[0], 6),
                round(self.ci95_delta_ndcg[1], 6),
            ],
        }


@dataclass(frozen=True)
class ModelRankEntry:
    """Per-model score and rank shift between original and adjusted labels."""

    model: str
    original_score: float
    adjusted_score: float
    delta_score: float
    original_rank: int
    adjusted_rank: int
    rank_shift: int

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "original_score": round(self.original_score, 6),
            "adjusted_score": round(self.adjusted_score, 6),
            "delta_score": round(self.delta_score, 6),
            "original_rank": self.original_rank,
            "adjusted_rank": self.adjusted_rank,
            "rank_shift": self.rank_shift,
        }


@dataclass(frozen=True)
class RankShiftReport:
    """Cross-model ranking stability under original vs adjusted labels."""

    metric: str
    k: int
    mode: str
    kendall_tau_b: float
    spearman_rho: float
    models: list[ModelRankEntry]

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "k": self.k,
            "mode": self.mode,
            "kendall_tau_b": round(self.kendall_tau_b, 6),
            "spearman_rho": round(self.spearman_rho, 6),
            "models": [m.to_dict() for m in self.models],
        }


def merge_qrels_union(original_qrels: Qrels, adjusted_qrels: Qrels) -> Qrels:
    """Return the element-wise maximum (union of positives) of two qrel dictionaries."""
    merged: Qrels = {}
    for qid in set(original_qrels) | set(adjusted_qrels):
        o_map = original_qrels.get(qid, {})
        a_map = adjusted_qrels.get(qid, {})
        merged[qid] = {
            did: max(o_map.get(did, 0), a_map.get(did, 0)) for did in set(o_map) | set(a_map)
        }
    return merged


def _dedup_top_k(ranked: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    seen: set[str] = set()
    out: list[tuple[str, float]] = []
    for did, score in ranked:
        if did in seen:
            continue
        seen.add(did)
        out.append((did, score))
        if len(out) >= k:
            break
    return out


def compute_metrics(
    qrels: Qrels,
    run: Run,
    *,
    k: int = 10,
    query_ids: list[str] | None = None,
    positive_threshold: int = 1,
) -> MetricsResult:
    """Compute MRR@k, nDCG@k (binary or graded), Recall@k, and capped MAP@k."""
    if k <= 0:
        raise ValueError("k must be a positive integer")

    qids = sorted(query_ids) if query_ids is not None else sorted(set(qrels) | set(run))
    per_mrr: dict[str, float] = {}
    per_ndcg: dict[str, float] = {}
    per_recall: dict[str, float] = {}
    per_map: dict[str, float] = {}

    for qid in qids:
        rel_map = qrels.get(qid, {})
        ranked = _dedup_top_k(run.get(qid, []), k)
        pos_rels = sorted((r for r in rel_map.values() if r >= positive_threshold), reverse=True)
        n_pos = len(pos_rels)

        rr = 0.0
        for idx, (did, _score) in enumerate(ranked, start=1):
            if rel_map.get(did, 0) >= positive_threshold:
                rr = 1.0 / idx
                break
        per_mrr[qid] = rr

        dcg = 0.0
        for idx, (did, _score) in enumerate(ranked, start=1):
            rel = max(rel_map.get(did, 0), 0)
            if rel >= positive_threshold:
                dcg += ((2**rel) - 1.0) / math.log2(idx + 1.0)
        idcg = sum(
            ((2**rel) - 1.0) / math.log2(idx + 1.0) for idx, rel in enumerate(pos_rels[:k], start=1)
        )
        per_ndcg[qid] = (dcg / idcg) if idcg > 0.0 else 0.0

        hits = 0
        ap_sum = 0.0
        for idx, (did, _score) in enumerate(ranked, start=1):
            if rel_map.get(did, 0) >= positive_threshold:
                hits += 1
                ap_sum += hits / idx
        per_recall[qid] = (hits / n_pos) if n_pos > 0 else 0.0
        denom = min(n_pos, k)
        per_map[qid] = (ap_sum / denom) if denom > 0 else 0.0

    n = len(qids)
    if n == 0:
        return MetricsResult(k, 0, 0.0, 0.0, 0.0, 0.0, {}, {}, {}, {})

    return MetricsResult(
        k=k,
        num_queries=n,
        mrr=sum(per_mrr.values()) / n,
        ndcg=sum(per_ndcg.values()) / n,
        recall=sum(per_recall.values()) / n,
        map_score=sum(per_map.values()) / n,
        per_query_mrr=per_mrr,
        per_query_ndcg=per_ndcg,
        per_query_recall=per_recall,
        per_query_map=per_map,
    )


def _paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    if not diffs:
        return (0.0, 0.0)
    if len(diffs) == 1:
        return (diffs[0], diffs[0])
    rng = random.Random(seed)
    n = len(diffs)
    means: list[float] = []
    for _ in range(n_bootstrap):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    lo = means[int(0.025 * (n_bootstrap - 1))]
    hi = means[int(0.975 * (n_bootstrap - 1))]
    return (lo, hi)


def compare_label_sets(
    original_qrels: Qrels,
    adjusted_qrels: Qrels,
    run: Run,
    *,
    k: int = 10,
    mode: str = "unified",
    query_ids: list[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ComparisonReport:
    """Compare retrieval metrics under original vs adjusted relevance labels."""
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'unified' or 'union'")
    effective_adjusted = (
        merge_qrels_union(original_qrels, adjusted_qrels) if mode == "union" else adjusted_qrels
    )
    if query_ids is not None:
        qids = sorted(query_ids)
    else:
        # Evaluate on queries judged in the adjusted set (falls back to union if empty)
        shared = set(original_qrels) & set(effective_adjusted)
        qids = sorted(shared) if shared else sorted(set(original_qrels) | set(effective_adjusted))
    orig_res = compute_metrics(original_qrels, run, k=k, query_ids=qids)
    adj_res = compute_metrics(effective_adjusted, run, k=k, query_ids=qids)

    mrr_diffs = [adj_res.per_query_mrr[q] - orig_res.per_query_mrr[q] for q in qids]
    ndcg_diffs = [adj_res.per_query_ndcg[q] - orig_res.per_query_ndcg[q] for q in qids]
    ci_mrr = _paired_bootstrap_ci(mrr_diffs, n_bootstrap=n_bootstrap, seed=seed)
    ci_ndcg = _paired_bootstrap_ci(ndcg_diffs, n_bootstrap=n_bootstrap, seed=seed + 1)

    return ComparisonReport(
        k=k,
        mode=mode,
        original=orig_res,
        adjusted=adj_res,
        delta_mrr=adj_res.mrr - orig_res.mrr,
        delta_ndcg=adj_res.ndcg - orig_res.ndcg,
        delta_recall=adj_res.recall - orig_res.recall,
        delta_map=adj_res.map_score - orig_res.map_score,
        ci95_delta_mrr=ci_mrr,
        ci95_delta_ndcg=ci_ndcg,
    )


def kendall_tau_b(x: list[float], y: list[float], *, tol: float = 1e-12) -> float:
    """Compute tie-aware Kendall rank correlation coefficient tau-b."""
    n = len(x)
    if n != len(y):
        raise ValueError("Input sequences must have equal length")
    if n < 2:
        return 0.0
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            tx = abs(dx) <= tol
            ty = abs(dy) <= tol
            if tx and ty:
                continue
            if tx:
                ties_x += 1
            elif ty:
                ties_y += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom == 0.0:
        return 0.0
    return (concordant - discordant) / denom


def _average_ranks(values: list[float], tol: float = 1e-12) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and abs(indexed[j + 1][1] - indexed[i][1]) <= tol:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for m in range(i, j + 1):
            ranks[indexed[m][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: list[float], y: list[float], *, tol: float = 1e-12) -> float:
    """Compute tie-aware Spearman rank correlation coefficient rho."""
    n = len(x)
    if n != len(y):
        raise ValueError("Input sequences must have equal length")
    if n < 2:
        return 0.0
    rx = _average_ranks(x, tol=tol)
    ry = _average_ranks(y, tol=tol)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def _extract_metric(res: MetricsResult, metric: str) -> float:
    if metric == "mrr":
        return res.mrr
    if metric == "ndcg":
        return res.ndcg
    if metric == "recall":
        return res.recall
    if metric == "map":
        return res.map_score
    raise ValueError(f"Unknown metric {metric!r}; expected mrr, ndcg, recall, or map")


def _competition_ranks(scores: dict[str, float], tol: float = 1e-12) -> dict[str, int]:
    """Assign standard competition ranks (1, 1, 3) so tied models share the same rank."""
    order = sorted(scores, key=lambda m: (-scores[m], m))
    ranks: dict[str, int] = {}
    for idx, model in enumerate(order, start=1):
        if idx == 1:
            ranks[model] = 1
        else:
            prev = order[idx - 2]
            ranks[model] = ranks[prev] if abs(scores[model] - scores[prev]) <= tol else idx
    return ranks


def analyze_rank_shift(
    original_qrels: Qrels,
    adjusted_qrels: Qrels,
    runs: dict[str, Run],
    *,
    k: int = 10,
    mode: str = "unified",
    primary_metric: str = "mrr",
    query_ids: list[str] | None = None,
) -> RankShiftReport:
    """Quantify model ranking changes between original and adjusted relevance labels."""
    if not runs:
        raise ValueError("At least one model run is required")
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'unified' or 'union'")
    effective_adjusted = (
        merge_qrels_union(original_qrels, adjusted_qrels) if mode == "union" else adjusted_qrels
    )
    if query_ids is not None:
        qids = sorted(query_ids)
    else:
        shared = set(original_qrels) & set(effective_adjusted)
        qids = sorted(shared) if shared else sorted(set(original_qrels) | set(effective_adjusted))

    orig_scores: dict[str, float] = {}
    adj_scores: dict[str, float] = {}
    for name, run in runs.items():
        orig_res = compute_metrics(original_qrels, run, k=k, query_ids=qids)
        adj_res = compute_metrics(effective_adjusted, run, k=k, query_ids=qids)
        orig_scores[name] = _extract_metric(orig_res, primary_metric)
        adj_scores[name] = _extract_metric(adj_res, primary_metric)

    orig_rank = _competition_ranks(orig_scores)
    adj_rank = _competition_ranks(adj_scores)
    adj_order = sorted(runs, key=lambda m: (-adj_scores[m], m))

    names = sorted(runs)
    tau = kendall_tau_b([orig_scores[m] for m in names], [adj_scores[m] for m in names])
    rho = spearman_rho([orig_scores[m] for m in names], [adj_scores[m] for m in names])

    entries = [
        ModelRankEntry(
            model=m,
            original_score=orig_scores[m],
            adjusted_score=adj_scores[m],
            delta_score=adj_scores[m] - orig_scores[m],
            original_rank=orig_rank[m],
            adjusted_rank=adj_rank[m],
            rank_shift=orig_rank[m] - adj_rank[m],
        )
        for m in adj_order
    ]
    return RankShiftReport(
        metric=primary_metric,
        k=k,
        mode=mode,
        kendall_tau_b=tau,
        spearman_rho=rho,
        models=entries,
    )
