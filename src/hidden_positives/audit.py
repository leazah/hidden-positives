"""Audit statistics, inter-judge agreement, and LLM-as-a-judge prompt formatting.

Implements the benchmark audit metrics from Section 2 (Tables 1-3) and the
unified judge prompt structure from Appendix A (Figure 2) of arXiv:2612.33656.
"""

from __future__ import annotations

from dataclasses import dataclass

from hidden_positives.io import Qrels, check_positive_threshold, round_or_none

# Figure 2 of the paper. The paper elides examples 2-7 ("<other examples>"), so only the two
# published examples are included, with their original numbering. The unbalanced closing brace
# of example 8 is in the paper. Indentation and blank lines cannot be recovered from the
# extracted PDF text, so they are this package's own formatting.
JUDGE_SYSTEM_PROMPT = """A code snippet and a text query are given.
Answer "yes" if snippet is relevant to the query, "no" otherwise.
The code snippet is relevant to the query if it helps to answer the query either fully or partially.

### Example 1:
Query:
function that raises a number to a power
Code:
```
def f(x, p):
    return x ** p
```
Answer: yes
Explanation: function performs exactly what the user asks.

### Example 8:
Query:
#########################
Code:
```
var jsonData = '{ "Method":"GeHotelAmenity"}';
var resGeHotelAmenity = callAjax(urlToHandler, jsonData, false);
if (resGeHotelAmenity.Status == 1) {
    allHotelAmenityData = resGeHotelAmenity.Data;
}
else {
    Admin.Modal("Error", resGeHotelAmenity.Message);
}
}
```
Answer: no
Explanation: query is not informative. Each code snippet must be classified as negative \
to such query.

Answer with a single word without any comments and explanation."""


def format_judge_prompt(query: str, code: str) -> dict[str, str]:
    """Format a (query, code) pair using the Appendix A judge prompt template."""
    user_prompt = f"Query:\n{query}\nCode:\n```\n{code}\n```"
    return {"system": JUDGE_SYSTEM_PROMPT, "user": user_prompt}


@dataclass(frozen=True)
class AuditSummary:
    """Confusion matrix and hidden-positive rates comparing original vs judge labels.

    A rate is None when undefined: no judge positives (hidden_positive_share), no original
    positives (original_retention_rate), no pairs (agreement_rate), or both label sets constant
    and equal (cohen_kappa).
    """

    total_pairs: int
    orig_0_judge_0: int
    orig_0_judge_1: int
    orig_1_judge_0: int
    orig_1_judge_1: int
    hidden_positive_share: float | None
    original_retention_rate: float | None
    agreement_rate: float | None
    cohen_kappa: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "total_pairs": self.total_pairs,
            "orig_0_judge_0": self.orig_0_judge_0,
            "orig_0_judge_1": self.orig_0_judge_1,
            "orig_1_judge_0": self.orig_1_judge_0,
            "orig_1_judge_1": self.orig_1_judge_1,
            "judge_positive_total": self.orig_0_judge_1 + self.orig_1_judge_1,
            "original_positive_total": self.orig_1_judge_0 + self.orig_1_judge_1,
            "hidden_positive_share": round_or_none(self.hidden_positive_share),
            "original_retention_rate": round_or_none(self.original_retention_rate),
            "agreement_rate": round_or_none(self.agreement_rate),
            "cohen_kappa": round_or_none(self.cohen_kappa),
        }


@dataclass(frozen=True)
class InterJudgeAgreement:
    """Agreement statistics between two binary relevance judges on shared pairs.

    agreement_rate is None without shared pairs; cohen_kappa is also None when both judges give
    the same constant label.
    """

    total_pairs: int
    both_0: int
    a_1_b_0: int
    a_0_b_1: int
    both_1: int
    agreement_rate: float | None
    cohen_kappa: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "total_pairs": self.total_pairs,
            "both_0": self.both_0,
            "a_1_b_0": self.a_1_b_0,
            "a_0_b_1": self.a_0_b_1,
            "both_1": self.both_1,
            "agreement_rate": round_or_none(self.agreement_rate),
            "cohen_kappa": round_or_none(self.cohen_kappa),
        }


def _count_confusion(
    qrels_a: Qrels,
    qrels_b: Qrels,
    pairs: list[tuple[str, str]],
    positive_threshold: int,
) -> tuple[int, int, int, int]:
    check_positive_threshold(positive_threshold)
    n00 = n01 = n10 = n11 = 0
    for qid, did in pairs:
        la = 1 if qrels_a.get(qid, {}).get(did, 0) >= positive_threshold else 0
        lb = 1 if qrels_b.get(qid, {}).get(did, 0) >= positive_threshold else 0
        if la == 0 and lb == 0:
            n00 += 1
        elif la == 0 and lb == 1:
            n01 += 1
        elif la == 1 and lb == 0:
            n10 += 1
        else:
            n11 += 1
    return n00, n01, n10, n11


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _kappa_from_counts(n00: int, n01: int, n10: int, n11: int) -> tuple[float | None, float | None]:
    """Return (observed agreement, Cohen's kappa), computed from exact integer counts."""
    total = n00 + n01 + n10 + n11
    observed = n00 + n11
    # Expected agreement, scaled by total ** 2
    expected = (n10 + n11) * (n01 + n11) + (n00 + n01) * (n00 + n10)
    kappa = _ratio(total * observed - expected, total * total - expected)
    return _ratio(observed, total), kappa


def _pairs_in(qrels: Qrels) -> set[tuple[str, str]]:
    return {(qid, did) for qid, docs in qrels.items() for did in docs}


def _select_pairs(
    pairs: list[tuple[str, str]] | None, judged: set[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Return the distinct pairs to evaluate, refusing pairs that were never judged."""
    if pairs is None:
        return sorted(judged)
    unique = list(dict.fromkeys(pairs))
    unjudged = [pair for pair in unique if pair not in judged]
    if unjudged:
        raise ValueError(f"{len(unjudged)} requested pairs are not judged, e.g. {unjudged[0]}")
    return unique


def audit_judgments(
    original_qrels: Qrels,
    judge_qrels: Qrels,
    *,
    pairs: list[tuple[str, str]] | None = None,
    positive_threshold: int = 1,
) -> AuditSummary:
    """Compare original benchmark labels against judge labels over judged pairs.

    When ``pairs`` is None, evaluates over all pairs explicitly present in
    ``judge_qrels`` (treating missing entries in ``original_qrels`` as 0, since
    benchmark qrels are typically sparse positive-only files). Explicit ``pairs`` must all be
    judged. ``positive_threshold`` (>= 1) applies to both label sets: binarize graded original
    labels first if the judge is binary and a stricter cutoff is needed.
    """
    eval_pairs = _select_pairs(pairs, _pairs_in(judge_qrels))
    n00, n01, n10, n11 = _count_confusion(
        original_qrels, judge_qrels, eval_pairs, positive_threshold
    )
    po, kappa = _kappa_from_counts(n00, n01, n10, n11)
    return AuditSummary(
        total_pairs=len(eval_pairs),
        orig_0_judge_0=n00,
        orig_0_judge_1=n01,
        orig_1_judge_0=n10,
        orig_1_judge_1=n11,
        hidden_positive_share=_ratio(n01, n01 + n11),
        original_retention_rate=_ratio(n11, n10 + n11),
        agreement_rate=po,
        cohen_kappa=kappa,
    )


def cohen_kappa(
    judge_a: Qrels,
    judge_b: Qrels,
    *,
    pairs: list[tuple[str, str]] | None = None,
    positive_threshold: int = 1,
) -> InterJudgeAgreement:
    """Compute agreement rate and binary Cohen kappa on pairs judged by both raters."""
    eval_pairs = _select_pairs(pairs, _pairs_in(judge_a) & _pairs_in(judge_b))
    n00, n01, n10, n11 = _count_confusion(judge_a, judge_b, eval_pairs, positive_threshold)
    po, kappa = _kappa_from_counts(n00, n01, n10, n11)
    return InterJudgeAgreement(
        total_pairs=len(eval_pairs),
        both_0=n00,
        a_1_b_0=n10,
        a_0_b_1=n01,
        both_1=n11,
        agreement_rate=po,
        cohen_kappa=kappa,
    )


def consensus_judgments(judges: list[Qrels], *, positive_threshold: int = 1) -> Qrels:
    """Build positive-consensus qrels over the intersection of pairs judged by all raters."""
    check_positive_threshold(positive_threshold)
    if not judges:
        return {}
    shared_pairs = _pairs_in(judges[0])
    for j in judges[1:]:
        shared_pairs &= _pairs_in(j)
    out: Qrels = {}
    for qid, did in sorted(shared_pairs):
        is_pos = all(j[qid][did] >= positive_threshold for j in judges)
        out.setdefault(qid, {})[did] = 1 if is_pos else 0
    return out
