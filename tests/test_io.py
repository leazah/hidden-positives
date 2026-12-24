import json
from pathlib import Path

import pytest

from hidden_positives.io import load_qrels, load_run, load_text_map


def _write(tmp_path: Path, name: str, *lines: object) -> Path:
    path = tmp_path / name
    rows = [line if isinstance(line, str) else json.dumps(line) for line in lines]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_byte_order_mark_is_not_part_of_the_first_id(tmp_path: Path):
    bom = "\ufeff"
    qrels = _write(tmp_path, "a.qrels", bom + "q1 0 d1 1", "q1 0 d2 0")
    assert load_qrels(qrels) == {"q1": {"d1": 1, "d2": 0}}
    run = _write(tmp_path, "a.trec", bom + "q1 Q0 d1 1 0.5 m")
    assert load_run(run) == {"q1": [("d1", 0.5)]}
    corpus = _write(tmp_path, "c.jsonl", bom + '{"docid": "d1", "code": "x"}')
    assert load_text_map(corpus) == {"d1": "x"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("yes", 1), ("No", 0), ("relevant", 1), (True, 1), (False, 0), ("1.0", 1), (2.0, 2), (-1, -1)],
)
def test_label_values(tmp_path: Path, raw, expected):
    path = _write(tmp_path, "j.jsonl", {"qid": "q", "code_id": 7, "label": raw})
    assert load_qrels(path) == {"q": {"7": expected}}


@pytest.mark.parametrize("raw", ["maybe", "yes.", "0.5", "nan", "inf", 0.5, [1]])
def test_invalid_labels_report_file_and_line(tmp_path: Path, raw):
    good = {"query_id": "q", "doc_id": "a", "label": 1}
    path = _write(tmp_path, "j.jsonl", good, {"query_id": "q", "doc_id": "b", "label": raw})
    with pytest.raises(ValueError, match=r"j\.jsonl:2: .*relevance label"):
        load_qrels(path)


@pytest.mark.parametrize("line", ['{"query_id": ', "[1, 2]", "3"])
@pytest.mark.parametrize("loader", [load_qrels, load_run, load_text_map])
def test_malformed_json_lines_report_file_and_line(tmp_path: Path, loader, line):
    path = _write(tmp_path, "x.json", "", line)
    with pytest.raises(ValueError, match=r"x\.json:2: expected one JSON object per line"):
        loader(path)


def test_conflicting_labels_are_rejected_in_any_order(tmp_path: Path):
    for labels in ((1, 0), (0, 1)):
        path = _write(tmp_path, "c.qrels", *(f"q 0 d {label}" for label in labels))
        with pytest.raises(ValueError, match=r"c\.qrels:2: conflicting labels"):
            load_qrels(path)
    assert load_qrels(_write(tmp_path, "d.qrels", "q 0 d 1", "q 0 d 1")) == {"q": {"d": 1}}


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        # Unrelated text, an empty column, or the same verdict on another scale is no conflict
        ({"relevance": 1, "label": "CoSQA"}, 1),
        ({"relevance": 1, "judge_label": ""}, 1),
        ({"relevance": 2, "label": "yes"}, 2),
        ({"relevance": None, "label": "", "judge_label": "no"}, 0),
    ],
)
def test_first_label_field_is_used(tmp_path: Path, fields, expected):
    path = _write(tmp_path, "one.jsonl", {"query_id": "q", "doc_id": "d", **fields})
    assert load_qrels(path) == {"q": {"d": expected}}


def test_contradicting_label_fields_are_rejected(tmp_path: Path):
    record = {"query_id": "q", "doc_id": "d", "label": 0, "judge_label": 1}
    path = _write(tmp_path, "two.jsonl", record)
    with pytest.raises(ValueError, match=r"two\.jsonl:1: .*'label' \(0\) and 'judge_label' \(1\)"):
        load_qrels(path)


def test_swapped_run_and_judgment_files_are_rejected(tmp_path: Path):
    run = _write(tmp_path, "m.trec", "q1 Q0 d2 1 0.9 m")
    with pytest.raises(ValueError, match="expected 4 TREC qrel columns, got 6"):
        load_qrels(run)
    judgments = _write(tmp_path, "j.jsonl", {"query_id": "q1", "doc_id": "d1", "label": 1})
    with pytest.raises(ValueError, match="judgments file"):
        load_run(judgments)
    # A label next to a real rank or score is harmless
    both = _write(tmp_path, "b.jsonl", {"query_id": "q1", "doc_id": "d1", "rank": 3, "label": 1})
    assert load_run(both) == {"q1": [("d1", -3.0)]}


def test_trec_run_ranking(tmp_path: Path):
    # Scores decide, ties go to the smaller doc_id, the rank column is ignored, duplicates
    # keep their best score, and # starts a comment
    path = _write(
        tmp_path,
        "r.trec",
        "# header",
        "q Q0 tie_c 1 0.5 m",
        "q Q0 tie_b 2 0.5 m",
        "q Q0 z 3 0.7 m",
        "q Q0 a - 0.9 m",  # placeholder rank
        "q Q0 z 5 0.1 m",
        "q Q0 a 6 0.95 tag with spaces",
        "q Q0 last 7 -inf m",
    )
    expected = [("a", 0.95), ("z", 0.7), ("tie_b", 0.5), ("tie_c", 0.5), ("last", float("-inf"))]
    assert load_run(path) == {"q": expected}


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("q Q0 b 2 nan m", "invalid score 'nan'"),
        ("q Q0 b 2 high m", "invalid score 'high'"),
        ("q Q0 my file 2 0.8 m", "invalid rank 'file'"),
        ("q Q0 b 0.8", "expected >=5 TREC run columns, got 4"),
    ],
)
def test_invalid_trec_run_lines(tmp_path: Path, line, message):
    path = _write(tmp_path, "r.trec", "q Q0 a 1 0.9 m", line, "q Q0 c 3 0.95 m")
    with pytest.raises(ValueError, match=rf"r\.trec:2: {message}"):
        load_run(path)


def test_nested_results(tmp_path: Path):
    path = _write(
        tmp_path,
        "n.jsonl",
        {
            "query_id": "score",
            "results": [{"docid": "a", "score": 0.1}, {"code_id": 5, "score": 1}],
        },
        {"query_id": "rank", "results": [{"doc_id": "x", "rank": 2}, {"doc_id": "a", "rank": 1}]},
        {"query_id": "null", "results": [{"doc_id": "a", "score": None, "rank": 1}]},
        {"query_id": "split", "results": [{"doc_id": "z"}, {"doc_id": "y"}]},
        {"query_id": "split", "results": [{"doc_id": "x"}]},
        {"query_id": "none", "results": []},
    )
    assert load_run(path) == {
        "score": [("5", 1.0), ("a", 0.1)],
        "rank": [("a", -1.0), ("x", -2.0)],
        "null": [("a", -1.0)],
        "split": [("z", -1.0), ("y", -2.0), ("x", -3.0)],
    }


@pytest.mark.parametrize(
    ("results", "message"),
    [
        ([{"id": "a", "score": 1}], r"results\[0\]: missing doc_id"),
        ([{"doc_id": "a", "score": 1}, "b"], r"results\[1\]: expected a JSON object"),
        ([{"doc_id": "a", "score": float("nan")}], "invalid score"),
        ([{"doc_id": "a", "score": 0.4}, {"doc_id": "b"}], "mixes results"),
    ],
)
def test_invalid_nested_results_are_not_skipped(tmp_path: Path, results, message):
    path = _write(tmp_path, "n.jsonl", {"query_id": "q", "results": results})
    with pytest.raises(ValueError, match=rf"n\.jsonl:1: .*{message}"):
        load_run(path)
