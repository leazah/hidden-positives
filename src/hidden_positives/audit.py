"""Audit statistics, inter-judge agreement, and LLM-as-a-judge prompt formatting.

Implements the benchmark audit metrics from Section 2 (Tables 1-3) and the
unified judge prompt structure from Appendix A (Figure 2) of arXiv:2612.33656.
"""

from __future__ import annotations

from dataclasses import dataclass

from hidden_positives.io import Qrels

JUDGE_SYSTEM_PROMPT = """A code snippet and a text query are given.
Answer "yes" if snippet is relevant to the query, "no" otherwise.
The code snippet is relevant to the query if it helps to answer the query either
fully or partially.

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

### Example 2:
Query:
#########################
Code:
```
def placeholder():
    pass
```
Answer: no
Explanation: query is not informative. Each code snippet must be classified as
negative to such query.

Answer with a single word without any comments and explanation."""


def format_judge_prompt(query: str, code: str) -> dict[str, str]:
    """Format a (query, code) pair using the Appendix A judge prompt template."""
    user_prompt = f"Query:\n{query}\nCode:\n```\n{code}\n```"
    return {"system": JUDGE_SYSTEM_PROMPT, "user": user_prompt}


@dataclass(frozen=True)
class AuditSummary:
    """Confusion matrix and hidden-positive rates comparing original vs judge labels."""

    total_pairs: int
    orig_0_judge_0: int
    orig_0_judge_1: int
    orig_1_judge_0: int
    orig_1_judge_1: int
    hidden_positive_share: float
    original_retention_rate: float
    agreement_rate: float
    cohen_kappa: float

    def to_dict(self) -> dict[str, object]:
        return {
            "total_pairs": self.total_pairs,
            "orig_0_judge_0": self.orig_0_judge_0,
            "orig_0_judge_1": self.orig_0_judge_1,
            "orig_1_judge_0": self.orig_1_judge_0,
            "orig_1_judge_1": self.orig_1_judge_1,
            "judge_positive_total": self.orig_0_judge_1 + self.orig_1_judge_1,
            "original_positive_total": self.orig_1_judge_0 + self.orig_1_judge_1,
            "hidden_positive_share": round(self.hidden_positive_share, 6),
            "original_retention_rate": round(self.original_retention_rate, 6),
            "agreement_rate": round(self.agreement_rate, 6),
            "cohen_kappa": round(self.cohen_kappa, 6),
        }


@dataclass(frozen=True)
class InterJudgeAgreement:
    """Agreement statistics between two binary relevance judges on shared pairs."""

    total_pairs: int
    both_0: int
    a_1_b_0: int
    a_0_b_1: int
    both_1: int
    agreement_rate: float
    cohen_kappa: float

    def to_dict(self) -> dict[str, object]:
        return {
            "total_pairs": self.total_pairs,
            "both_0": self.both_0,
            "a_1_b_0": self.a_1_b_0,
            "a_0_b_1": self.a_0_b_1,
            "both_1": self.both_1,
            "agreement_rate": round(self.agreement_rate, 6),
            "cohen_kappa": round(self.cohen_kappa, 6),
        }


def _count_confusion(
    qrels_a: Qrels,
    qrels_b: Qrels,
    pairs: list[tuple[str, str]],
    positive_threshold: int,
) -> tuple[int, int, int, int]:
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


def _kappa_from_counts(n00: int, n01: int, n10: int, n11: int) -> tuple[float, float]:
    total = n00 + n01 + n10 + n11
    if total == 0:
        return 0.0, 0.0
    po = (n00 + n11) / total
    p_a1 = (n10 + n11) / total
    p_b1 = (n01 + n11) / total
    pe = p_a1 * p_b1 + (1.0 - p_a1) * (1.0 - p_b1)
    if abs(1.0 - pe) < 1e-12:
        return po, 0.0
    return po, (po - pe) / (1.0 - pe)


def _pairs_in(qrels: Qrels) -> set[tuple[str, str]]:
    return {(qid, did) for qid, docs in qrels.items() for did in docs}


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
    benchmark qrels are typically sparse positive-only files).
    """
    eval_pairs = pairs if pairs is not None else sorted(_pairs_in(judge_qrels))
    n00, n01, n10, n11 = _count_confusion(
        original_qrels, judge_qrels, eval_pairs, positive_threshold
    )
    judge_pos = n01 + n11
    orig_pos = n10 + n11
    hidden_share = (n01 / judge_pos) if judge_pos > 0 else 0.0
    retention = (n11 / orig_pos) if orig_pos > 0 else 0.0
    po, kappa = _kappa_from_counts(n00, n01, n10, n11)
    return AuditSummary(
        total_pairs=len(eval_pairs),
        orig_0_judge_0=n00,
        orig_0_judge_1=n01,
        orig_1_judge_0=n10,
        orig_1_judge_1=n11,
        hidden_positive_share=hidden_share,
        original_retention_rate=retention,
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
    """Compute percent agreement and binary Cohen kappa on pairs judged by both raters."""
    eval_pairs = pairs if pairs is not None else sorted(_pairs_in(judge_a) & _pairs_in(judge_b))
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
