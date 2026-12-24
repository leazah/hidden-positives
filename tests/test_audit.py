import pytest

from hidden_positives.audit import (
    audit_judgments,
    cohen_kappa,
    consensus_judgments,
    format_judge_prompt,
)


def test_audit_matches_paper_table1_aggregate_formula():
    # Paper Table 1 aggregate counts: 9970 (0,0), 1543 (0,1), 67 (1,0), 281 (1,1)
    # Scale down cleanly by exact counts on synthetic IDs
    orig = {"q": {}}
    judge = {"q": {}}
    idx = 0
    for _ in range(997):
        orig["q"][f"d{idx}"] = 0
        judge["q"][f"d{idx}"] = 0
        idx += 1
    for _ in range(154):
        orig["q"][f"d{idx}"] = 0
        judge["q"][f"d{idx}"] = 1
        idx += 1
    for _ in range(7):
        orig["q"][f"d{idx}"] = 1
        judge["q"][f"d{idx}"] = 0
        idx += 1
    for _ in range(28):
        orig["q"][f"d{idx}"] = 1
        judge["q"][f"d{idx}"] = 1
        idx += 1

    summary = audit_judgments(orig, judge)
    assert summary.total_pairs == 1186
    assert summary.orig_0_judge_1 == 154
    assert summary.hidden_positive_share == pytest.approx(154 / (154 + 28))
    assert summary.original_retention_rate == pytest.approx(28 / (28 + 7))


def test_cohen_kappa_and_consensus():
    j1 = {"q1": {"d1": 1, "d2": 1, "d3": 0, "d4": 0}}
    j2 = {"q1": {"d1": 1, "d2": 0, "d3": 0, "d4": 0}}
    ag = cohen_kappa(j1, j2)
    assert ag.agreement_rate == pytest.approx(0.75)
    assert ag.cohen_kappa == pytest.approx(0.5)

    cons = consensus_judgments([j1, j2])
    assert cons == {"q1": {"d1": 1, "d2": 0, "d3": 0, "d4": 0}}


def test_format_judge_prompt():
    p = format_judge_prompt("add two numbers", "def add(a, b): return a + b")
    assert 'Answer "yes" if snippet is relevant' in p["system"]
    assert "add two numbers" in p["user"]
    assert "def add(a, b)" in p["user"]
