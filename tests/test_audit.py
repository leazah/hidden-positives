import json

import pytest
from paper_data import TABLE1_GPT, TABLE7_QWEN, paper_label_sets

from hidden_positives.audit import (
    JUDGE_SYSTEM_PROMPT,
    audit_judgments,
    cohen_kappa,
    consensus_judgments,
    format_judge_prompt,
)


def _qrels_from_cells(n00: int, n01: int, n10: int, n11: int):
    orig, judge = {"q": {}}, {"q": {}}
    for count, o, j in ((n00, 0, 0), (n01, 0, 1), (n10, 1, 0), (n11, 1, 1)):
        for _ in range(count):
            did = f"d{len(orig['q'])}"
            orig["q"][did] = o
            judge["q"][did] = j
    return orig, judge


@pytest.mark.parametrize(
    ("pairs", "cells", "share_pct"), [*TABLE1_GPT.values(), *TABLE7_QWEN.values()]
)
def test_audit_reproduces_paper_tables_1_and_7(pairs, cells, share_pct):
    summary = audit_judgments(*_qrels_from_cells(*cells))
    assert summary.total_pairs == pairs
    assert (
        summary.orig_0_judge_0,
        summary.orig_0_judge_1,
        summary.orig_1_judge_0,
        summary.orig_1_judge_1,
    ) == cells
    assert round(100 * summary.hidden_positive_share, 1) == share_pct


def test_audit_aggregate_statistics_from_positive_only_qrels():
    orig, gpt, _ = paper_label_sets()
    out = audit_judgments(orig, gpt).to_dict()
    assert out == {
        "total_pairs": 11861,
        "orig_0_judge_0": 9970,
        "orig_0_judge_1": 1543,
        "orig_1_judge_0": 67,
        "orig_1_judge_1": 281,
        "judge_positive_total": 1824,
        "original_positive_total": 348,
        "hidden_positive_share": 0.845943,  # 84.6% in the paper
        "original_retention_rate": 0.807471,  # 281 / 348 = 80.7% in the paper
        "agreement_rate": 0.864261,
        "cohen_kappa": 0.220327,
    }


def test_inter_judge_agreement_consensus_and_table3_match_paper():
    orig, gpt, qwen = paper_label_sets()
    ag = cohen_kappa(gpt, qwen)
    assert (ag.total_pairs, ag.both_0, ag.a_1_b_0, ag.a_0_b_1, ag.both_1) == (
        11861,
        9163,
        268,
        874,
        1556,
    )
    assert round(ag.agreement_rate, 3) == 0.904  # 90.4% in the paper
    assert round(ag.cohen_kappa, 2) == 0.67  # 0.67 in the paper
    assert ag.cohen_kappa == pytest.approx(0.6743305343852459)

    consensus = audit_judgments(orig, consensus_judgments([gpt, qwen]))
    assert (consensus.orig_0_judge_1, consensus.orig_1_judge_1) == (1291, 265)
    assert consensus.hidden_positive_share == pytest.approx(1291 / 1556)  # 83.0%

    # Table 3, Qwen3-32B column: 1291 of the 1543 GPT-5.4 hidden positives (83.7%)
    hidden = [("q", d) for d, rel in gpt["q"].items() if rel == 1 and d not in orig["q"]]
    confirmed = audit_judgments(gpt, qwen, pairs=hidden)
    assert (confirmed.total_pairs, confirmed.orig_1_judge_1) == (1543, 1291)


def test_cohen_kappa_and_consensus():
    j1 = {"q1": {"d1": 1, "d2": 1, "d3": 0, "d4": 0}}
    j2 = {"q1": {"d1": 1, "d2": 0, "d3": 0, "d4": 0}}
    ag = cohen_kappa(j1, j2)
    assert ag.agreement_rate == pytest.approx(0.75)
    assert ag.cohen_kappa == pytest.approx(0.5)

    cons = consensus_judgments([j1, j2])
    assert cons == {"q1": {"d1": 1, "d2": 0, "d3": 0, "d4": 0}}


def test_cohen_kappa_keeps_the_two_disagreement_cells_apart():
    judge_a = {"q": dict(zip("abcdefg", (1, 1, 1, 0, 0, 0, 0), strict=True))}
    judge_b = {"q": dict(zip("abcdefg", (1, 0, 0, 1, 0, 0, 0), strict=True))}
    ag = cohen_kappa(judge_a, judge_b)
    assert (ag.both_0, ag.a_1_b_0, ag.a_0_b_1, ag.both_1) == (3, 2, 1, 1)
    # po = 4/7, pe = (3*2 + 4*5) / 49 = 26/49, kappa = (28 - 26) / (49 - 26)
    assert ag.cohen_kappa == pytest.approx(2 / 23)


def test_kappa_extremes():
    assert cohen_kappa({"q": {"x": 1, "y": 0}}, {"q": {"x": 0, "y": 1}}).cohen_kappa == -1.0
    # Opposite constant raters: chance agreement is 0, so kappa is defined and 0
    opposite = cohen_kappa({"q": {"x": 1, "y": 1}}, {"q": {"x": 0, "y": 0}})
    assert (opposite.agreement_rate, opposite.cohen_kappa) == (0.0, 0.0)
    # A judge that rejects everything gives kappa 0, and never "-0.0"
    rejecting = audit_judgments({"q": {"a": 1}}, {"q": {"a": 0, "b": 0, "c": 0}})
    assert json.dumps(rejecting.to_dict()["cohen_kappa"]) == "0.0"


def test_undefined_statistics_are_none_instead_of_zero():
    # Judging unlabeled candidates only says nothing about the retention of original positives
    summary = audit_judgments({"q": {"p": 1}}, {"q": {"a": 1, "b": 0}})
    assert summary.original_retention_rate is None
    assert summary.hidden_positive_share == 1.0
    assert summary.to_dict()["original_retention_rate"] is None

    no_positive = audit_judgments({"q": {"p": 1}}, {"q": {"p": 0}})
    assert no_positive.hidden_positive_share is None
    assert no_positive.original_retention_rate == 0.0

    constant = cohen_kappa({"q": {"a": 1, "b": 1}}, {"q": {"a": 1, "b": 1}})
    assert (constant.agreement_rate, constant.cohen_kappa) == (1.0, None)

    disjoint = cohen_kappa({"q": {"a": 1}}, {"q": {"b": 1}})
    assert (disjoint.total_pairs, disjoint.agreement_rate, disjoint.cohen_kappa) == (0, None, None)


def test_explicit_pairs_are_deduplicated_and_must_be_judged():
    judge_a = {"q": {"a": 1, "b": 0}}
    judge_b = {"q": {"a": 1}}
    assert cohen_kappa(judge_a, judge_b, pairs=[("q", "a")] * 3).total_pairs == 1
    with pytest.raises(ValueError, match="not judged"):
        cohen_kappa(judge_a, judge_b, pairs=[("q", "a"), ("q", "b")])
    with pytest.raises(ValueError, match="not judged"):
        audit_judgments({"q": {"a": 1}}, judge_b, pairs=[("q", "b")])


def test_consensus_edge_cases():
    assert consensus_judgments([]) == {}
    assert consensus_judgments([{"q": {"a": 1}}]) == {"q": {"a": 1}}
    # c is dropped because one judge did not see it; a grade of 2 counts as positive
    judges = [{"q": {"a": 1, "b": 1}}, {"q": {"a": 0, "b": 1}}, {"q": {"a": 1, "b": 2, "c": 1}}]
    assert consensus_judgments(judges) == {"q": {"a": 0, "b": 1}}


@pytest.mark.parametrize("threshold", [0, -1])
def test_non_positive_threshold_is_rejected(threshold):
    labels = {"q": {"a": 1}}
    for call in (
        lambda: audit_judgments(labels, labels, positive_threshold=threshold),
        lambda: cohen_kappa(labels, labels, positive_threshold=threshold),
        lambda: consensus_judgments([labels], positive_threshold=threshold),
    ):
        with pytest.raises(ValueError, match="positive_threshold"):
            call()


def test_judge_prompt_matches_appendix_a():
    lines = JUDGE_SYSTEM_PROMPT.splitlines()
    assert lines[:3] == [
        "A code snippet and a text query are given.",
        'Answer "yes" if snippet is relevant to the query, "no" otherwise.',
        "The code snippet is relevant to the query if it helps to answer the query either fully "
        "or partially.",
    ]
    example_1 = lines.index("### Example 1:")
    assert lines[example_1 : example_1 + 10] == [
        "### Example 1:",
        "Query:",
        "function that raises a number to a power",
        "Code:",
        "```",
        "def f(x, p):",
        "    return x ** p",
        "```",
        "Answer: yes",
        "Explanation: function performs exactly what the user asks.",
    ]
    example_8 = lines[lines.index("### Example 8:") :]
    assert [line.strip() for line in example_8] == [
        "### Example 8:",
        "Query:",
        "#" * 25,
        "Code:",
        "```",
        'var jsonData = \'{ "Method":"GeHotelAmenity"}\';',
        "var resGeHotelAmenity = callAjax(urlToHandler, jsonData, false);",
        "if (resGeHotelAmenity.Status == 1) {",
        "allHotelAmenityData = resGeHotelAmenity.Data;",
        "}",
        "else {",
        'Admin.Modal("Error", resGeHotelAmenity.Message);',
        "}",
        "}",
        "```",
        "Answer: no",
        "Explanation: query is not informative. Each code snippet must be classified as negative "
        "to such query.",
        "",
        "Answer with a single word without any comments and explanation.",
    ]


def test_format_judge_prompt():
    prompt = format_judge_prompt("find {code}", "def add(a, b): return a + b")
    assert prompt["system"] == JUDGE_SYSTEM_PROMPT
    assert prompt["user"] == "Query:\nfind {code}\nCode:\n```\ndef add(a, b): return a + b\n```"
