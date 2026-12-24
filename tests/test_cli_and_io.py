import json
from pathlib import Path

from hidden_positives.cli import main
from hidden_positives.io import load_qrels, load_run, save_qrels_jsonl, write_jsonl


def test_trec_and_jsonl_io_and_cli(tmp_path: Path, capsys):
    # Write TREC qrels and JSONL judge
    qrels_trec = tmp_path / "orig.qrels"
    qrels_trec.write_text("q1 0 d1 1\nq1 0 d2 0\nq2 0 d3 1\n", encoding="utf-8")
    loaded = load_qrels(qrels_trec)
    assert loaded == {"q1": {"d1": 1, "d2": 0}, "q2": {"d3": 1}}

    judge_jsonl = tmp_path / "judge.jsonl"
    write_jsonl(
        [
            {"query_id": "q1", "doc_id": "d1", "label": "yes"},
            {"query_id": "q1", "doc_id": "d2", "label": "yes"},
            {"query_id": "q2", "doc_id": "d3", "label": "yes"},
        ],
        judge_jsonl,
    )
    run_trec = tmp_path / "m1.trec"
    run_trec.write_text(
        "q1 Q0 d2 1 0.9 m1\nq1 Q0 d1 2 0.7 m1\nq2 Q0 d3 1 0.8 m1\n", encoding="utf-8"
    )
    assert load_run(run_trec)["q1"][0][0] == "d2"

    corpus_jsonl = tmp_path / "corpus.jsonl"
    write_jsonl(
        [
            {"doc_id": "d1", "code": "def add(x, y):\n    return x + y\n"},
            {"doc_id": "d2", "code": "def sum_two(a, b):\n    return a + b\n"},
            {"doc_id": "d3", "code": "def mul(a, b):\n    return a * b\n"},
        ],
        corpus_jsonl,
    )
    queries_jsonl = tmp_path / "queries.jsonl"
    write_jsonl(
        [
            {"query_id": "q1", "query": "add two numbers"},
            {"query_id": "q2", "query": "multiply two numbers"},
        ],
        queries_jsonl,
    )

    # CLI demo --json
    assert main(["demo", "--json"]) == 0
    demo_out = json.loads(capsys.readouterr().out)
    assert demo_out["audit"]["orig_0_judge_1"] == 10

    # CLI audit --json + export candidates & prompts
    cand_out = tmp_path / "cands.jsonl"
    prompt_out = tmp_path / "prompts.jsonl"
    rc = main(
        [
            "audit",
            "--qrels",
            str(qrels_trec),
            "--judge",
            str(judge_jsonl),
            "--run",
            str(run_trec),
            "--corpus",
            str(corpus_jsonl),
            "--queries",
            str(queries_jsonl),
            "--export-candidates",
            str(cand_out),
            "--export-prompts",
            str(prompt_out),
            "--json",
        ]
    )
    assert rc == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["judge_audit"]["orig_0_judge_1"] == 1
    assert cand_out.exists() and prompt_out.exists()

    # CLI metrics --json
    rc = main(
        [
            "metrics",
            "--qrels",
            str(qrels_trec),
            "--adjusted",
            str(judge_jsonl),
            "--run",
            f"m1={run_trec}",
            "--bootstrap",
            "100",
            "--json",
        ]
    )
    assert rc == 0
    metrics_out = json.loads(capsys.readouterr().out)
    assert metrics_out["models"]["m1"]["original"]["mrr@10"] == 0.75
    assert metrics_out["models"]["m1"]["adjusted"]["mrr@10"] == 1.0

    # CLI prompt --json
    assert main(["prompt", "--query", "power", "--code", "def p(x, n): return x**n", "--json"]) == 0
    prompt_json = json.loads(capsys.readouterr().out)
    assert "system" in prompt_json and "user" in prompt_json

    # save_qrels_jsonl round-trip
    rt_path = tmp_path / "rt.jsonl"
    save_qrels_jsonl(loaded, rt_path)
    assert load_qrels(rt_path) == loaded
