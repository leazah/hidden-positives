import json
from pathlib import Path

import pytest
from paper_data import paper_label_sets

from hidden_positives.cli import main
from hidden_positives.io import load_qrels, save_qrels_jsonl, write_jsonl


@pytest.fixture
def files(tmp_path: Path) -> dict[str, str]:
    """Two queries; run A retrieves a1/a2 and run B retrieves b1/b2 above the known positive."""
    contents = {
        "qrels": "q1 0 p1 1\nq2 0 p2 1\n",
        "judge": "q1 0 a1 1\nq1 0 p1 1\nq2 0 a2 1\nq2 0 p2 1\n",
        "a": "q1 Q0 a1 1 0.9 A\nq1 Q0 p1 2 0.8 A\nq2 Q0 a2 1 0.9 A\nq2 Q0 p2 2 0.8 A\n",
        "b": "q1 Q0 b1 1 0.9 B\nq1 Q0 p1 2 0.8 B\nq2 Q0 b2 1 0.9 B\nq2 Q0 p2 2 0.8 B\n",
    }
    paths = {}
    for name, text in contents.items():
        path = tmp_path / f"{name}.trec"
        path.write_text(text, encoding="utf-8")
        paths[name] = str(path)
    write_jsonl(
        [{"doc_id": d, "code": f"def {d}(): pass"} for d in ("a1", "a2", "b1", "p1", "p2")],
        tmp_path / "corpus.jsonl",
    )
    write_jsonl(
        [{"query_id": q, "query": f"text of {q}"} for q in ("q1", "q2")], tmp_path / "queries.jsonl"
    )
    paths["corpus"] = str(tmp_path / "corpus.jsonl")
    paths["queries"] = str(tmp_path / "queries.jsonl")
    paths["dir"] = str(tmp_path)
    paths["name"] = tmp_path.name
    return paths


def _json(capsys, *argv: str) -> tuple[dict, str]:
    assert main([*argv, "--json"]) == 0
    captured = capsys.readouterr()
    return json.loads(captured.out), captured.err


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_audit_reproduces_paper_figures(tmp_path: Path, capsys):
    names = ("orig", "gpt", "qwen")
    for name, qrels in zip(names, paper_label_sets(), strict=True):
        save_qrels_jsonl(qrels, tmp_path / f"{name}.jsonl")
    orig, gpt, qwen = (str(tmp_path / f"{name}.jsonl") for name in names)
    argv = ["audit", "--qrels", orig, "--judge", gpt, "--judge2", qwen]

    out, err = _json(capsys, *argv)
    assert err == ""
    assert out["judge_audit"]["hidden_positive_share"] == 0.845943
    assert out["judge2_audit"]["hidden_positive_share"] == 0.885185
    assert out["inter_judge_agreement"]["cohen_kappa"] == 0.674331
    assert out["consensus_audit"]["hidden_positive_share"] == 0.829692
    assert out["hidden_positive_confirmation"] == {
        "audited": 1543,
        "confirmed": 1291,
        "confirmation_rate": 0.836682,
    }

    assert main(argv) == 0
    text = capsys.readouterr().out
    for expected in (
        "Orig=0, Judge=0        : 9970",
        "1543 (84.6% of judge pos)",
        "67 (retention=80.7%)",
        "Orig=1, Judge=1        : 281",
        "2151 (88.5% of judge pos)",
        "69 (retention=80.2%)",
        "90.4% agreement, Cohen kappa = 0.674 (n=11861)",
        "1291 / 1556 (83.0%)",
        "1291 / 1543 by judge 2 (83.7%)",
    ):
        assert expected in text


def test_audit_of_unlabeled_candidates_only_prints_undefined_retention(files, tmp_path, capsys):
    judge = tmp_path / "candidates.qrels"
    judge.write_text("q1 0 a1 1\nq2 0 a2 0\n", encoding="utf-8")
    assert main(["audit", "--qrels", files["qrels"], "--judge", str(judge)]) == 0
    text = capsys.readouterr().out
    assert "1 (100.0% of judge pos)" in text
    assert "0 (retention=n/a)" in text


def test_metrics_reports_incomplete_judgments(files, tmp_path, capsys):
    argv = ["metrics", "--qrels", files["qrels"], "--run", f"A={files['a']}"]
    argv += ["--run", f"B={files['b']}", "--adjusted"]
    out, err = _json(capsys, *argv, files["judge"])
    assert out["models"]["A"]["judged@10"] == 1.0
    assert out["models"]["B"]["judged@10"] == 0.5
    assert out["models"]["A"]["adjusted"]["mrr@10"] == 1.0
    assert out["models"]["B"]["adjusted"]["mrr@10"] == 0.5
    assert err == (
        "warning: B: 2 of 4 retrieved top-10 pairs are unjudged and count as non-relevant\n"
    )

    # Once the pool of B is judged as well, the two models tie and there is nothing to warn about
    pooled = tmp_path / "pooled.qrels"
    extra = "q1 0 b1 1\nq2 0 b2 1\n"
    pooled.write_text(Path(files["judge"]).read_text(encoding="utf-8") + extra, encoding="utf-8")
    out, err = _json(capsys, *argv, str(pooled))
    assert err == ""
    assert [out["models"][m]["adjusted"]["mrr@10"] for m in "AB"] == [1.0, 1.0]
    assert out["rank_shift"]["kendall_tau_b"] is None


def test_metrics_modes_and_excluded_queries(files, tmp_path, capsys):
    adjusted = tmp_path / "partial.qrels"
    adjusted.write_text("q1 0 a1 1\nq9 0 z 1\n", encoding="utf-8")
    argv = ["metrics", "--qrels", files["qrels"], "--adjusted", str(adjusted)]
    argv += ["--run", f"A={files['a']}", "--mode"]

    out, err = _json(capsys, *argv, "unified")
    assert out["num_queries"] == 1
    assert out["models"]["A"]["original"]["mrr@10"] == 0.5
    assert out["models"]["A"]["adjusted"]["mrr@10"] == 1.0
    assert "1 queries found only in --qrels are excluded" in err
    assert "1 queries found only in --adjusted are excluded" in err

    out, err = _json(capsys, *argv, "union")
    assert out["num_queries"] == 2
    assert out["models"]["A"]["original"]["mrr@10"] == 0.5
    assert out["models"]["A"]["adjusted"]["mrr@10"] == 0.75
    assert out["models"]["A"]["judged@10"] == 0.75
    assert "only in --qrels" not in err


def test_metrics_text_shows_primary_metric_and_ranks(files, tmp_path, capsys):
    other = tmp_path / "first.trec"
    other.write_text("q1 Q0 p1 1 0.9 m\n", encoding="utf-8")
    argv = ["metrics", "--qrels", files["qrels"], "--adjusted", files["judge"]]
    argv += ["--run", f"A={files['a']}", "--run", f"first={other}", "--primary-metric", "map"]
    assert main(argv) == 0
    captured = capsys.readouterr()
    header, row_a, row_first = captured.out.splitlines()[1:4]
    assert header.split()[-6:] == ["Orig", "MAP", "Adj", "MAP", "Judged", "Rank"]
    # A: positive at rank 2 for both queries; first: only q1 answered, half of its positives found
    assert row_a.split()[-6:] == ["0.5000", "1.0000", "100.0%", "#1", "->", "#1"]
    assert row_first.split()[-6:] == ["0.5000", "0.2500", "100.0%", "#1", "->", "#2"]
    assert "Kendall tau-b = n/a" in captured.out
    assert "first: no results for 1 of 2 queries" in captured.err


def test_exports_cover_all_top_k_pairs_and_round_trip(files, tmp_path, capsys):
    prompts, candidates = tmp_path / "out" / "prompts.jsonl", tmp_path / "out" / "cands.jsonl"
    argv = ["audit", "--qrels", files["qrels"], "--run", files["a"], "--corpus", files["corpus"]]
    argv += ["--queries", files["queries"], "--export-prompts", str(prompts)]
    out, err = _json(capsys, *argv, "--export-candidates", str(candidates))
    assert err == ""
    assert out["cpu_detection"]["prompts_exported"] == 4
    assert out["cpu_detection"]["prompts_skipped"] == 0
    rows = _rows(prompts)
    assert [(r["query_id"], r["doc_id"], r["rank"], r["original_relevance"]) for r in rows] == [
        ("q1", "a1", 1, 0),
        ("q1", "p1", 2, 1),
        ("q2", "a2", 1, 0),
        ("q2", "p2", 2, 1),
    ]
    assert rows[0]["user_prompt"] == "Query:\ntext of q1\nCode:\n```\ndef a1(): pass\n```"
    assert {(r["query_id"], r["doc_id"]) for r in _rows(candidates)} == {("q1", "a1"), ("q2", "a2")}

    # Adding a label to the exported rows gives a valid judgments file
    judged = tmp_path / "judged.jsonl"
    write_jsonl([{**row, "label": "yes"} for row in rows], judged)
    assert load_qrels(judged) == {"q1": {"a1": 1, "p1": 1}, "q2": {"a2": 1, "p2": 1}}


def test_missing_texts_are_reported(files, tmp_path, capsys):
    corpus, queries = tmp_path / "partial.jsonl", tmp_path / "one_query.jsonl"
    write_jsonl([{"doc_id": d, "code": "x = 1"} for d in ("b1", "b2", "p2")], corpus)
    write_jsonl([{"query_id": "q1", "query": "text"}], queries)
    argv = ["audit", "--qrels", files["qrels"], "--run", files["b"], "--corpus", str(corpus)]
    argv += ["--queries", str(queries), "--export-prompts", str(tmp_path / "p.jsonl")]
    out, err = _json(capsys, *argv)
    detection = out["cpu_detection"]
    assert detection["retrieved_missing_from_corpus"] == 1  # p1
    assert detection["positives_missing_from_corpus"] == 1  # p1
    assert detection["queries_missing_text"] == 1  # q2
    assert (detection["prompts_exported"], detection["prompts_skipped"]) == (1, 3)
    assert err.count("warning:") == 4


@pytest.mark.parametrize("k", ["0", "-1", "ten"])
@pytest.mark.parametrize("command", ["demo", "audit", "metrics"])
def test_invalid_k_is_a_usage_error(command, k, capsys):
    required = {
        "demo": [],
        "audit": ["--qrels", "q"],
        "metrics": ["--qrels", "q", "--adjusted", "a", "--run", "r"],
    }
    with pytest.raises(SystemExit) as exc:
        main([command, *required[command], "--k", k])
    assert exc.value.code == 2
    assert "expected an integer >= 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ([], "Provide --judge"),
        (["--judge2", "{judge}"], "--judge2 requires --judge"),
        (["--judge", "{judge}", "--run", "{a}"], "--run and --corpus must be given together"),
        (["--judge", "{judge}", "--corpus", "{corpus}"], "must be given together"),
        (["--run", "{a}", "--run", "{b}", "--corpus", "{corpus}"], "single --run"),
        (["--judge", "{judge}", "--queries", "{queries}"], "--queries requires --run"),
        (["--export-prompts", "{dir}/new.jsonl"], "require --run and --corpus"),
        (
            ["--run", "{a}", "--corpus", "{corpus}", "--export-prompts", "{dir}/p.jsonl"]
            + ["--export-candidates", "{dir}/new.jsonl"],
            "--export-prompts requires --queries",
        ),
        (
            ["--run", "{a}", "--corpus", "{corpus}", "--queries", "{queries}"]
            + ["--export-prompts", "{dir}/new.jsonl"]
            + ["--export-candidates", "{dir}/../{name}/new.jsonl"],
            "must be different files",
        ),
        (["--run", "{a}", "--corpus", "{queries}"], "could not find id/text fields"),
    ],
)
def test_audit_rejects_options_it_would_ignore(files, options, message):
    argv = [option.format(**files) for option in options]
    with pytest.raises(SystemExit, match=message):
        main(["audit", "--qrels", files["qrels"], *argv])
    assert not (Path(files["dir"]) / "new.jsonl").exists()


def test_mismatched_ids_are_errors(files, tmp_path):
    renamed = tmp_path / "renamed.qrels"
    renamed.write_text("1 0 p1 1\n2 0 p2 1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="--judge shares no query id"):
        main(["audit", "--qrels", files["qrels"], "--judge", str(renamed)])
    for mode in ("unified", "union"):
        argv = ["metrics", "--qrels", files["qrels"], "--adjusted", str(renamed), "--mode", mode]
        with pytest.raises(SystemExit, match="share no query id"):
            main([*argv, "--run", files["a"]])
    corpus = tmp_path / "other.jsonl"
    write_jsonl([{"doc_id": "zzz", "code": "pass"}], corpus)
    with pytest.raises(SystemExit, match="No document retrieved"):
        main(["audit", "--qrels", files["qrels"], "--run", files["a"], "--corpus", str(corpus)])
    run = tmp_path / "renamed.trec"
    run.write_text("1 Q0 p1 1 0.9 m\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="--run shares no query id"):
        main(["audit", "--qrels", files["qrels"], "--run", str(run), "--corpus", files["corpus"]])


def test_partly_unknown_judge_queries_are_reported(files, tmp_path, capsys):
    judge = tmp_path / "extra.qrels"
    judge.write_text("q1 0 p1 1\nq7 0 z 1\n", encoding="utf-8")
    out, err = _json(capsys, "audit", "--qrels", files["qrels"], "--judge", str(judge))
    assert out["judge_audit"]["hidden_positive_share"] == 0.5
    assert "1 of 2 queries in --judge are not in --qrels" in err


def test_empty_files_are_named(files, tmp_path):
    empty = tmp_path / "empty.trec"
    empty.write_text("# nothing\n", encoding="utf-8")
    metrics = ["metrics", "--qrels", files["qrels"], "--adjusted", files["judge"], "--run"]
    audit = ["audit", "--qrels", files["qrels"], "--judge"]
    for argv, option in ((metrics, "--run"), (audit, "--judge")):
        with pytest.raises(SystemExit, match=rf"{option}: .*empty\.trec contains no records"):
            main([*argv, str(empty)])


def test_nearly_complete_judgments_never_show_as_complete(tmp_path, capsys):
    # 1 of 3000 retrieved pairs is unjudged, which would round to 100.0%
    pairs = [(f"q{q}", f"d{d}") for q in range(300) for d in range(10)]
    run, qrels, adjusted = (tmp_path / name for name in ("r.trec", "o.qrels", "a.qrels"))
    run.write_text("".join(f"{q} Q0 {d} 1 0.5 m\n" for q, d in pairs), encoding="utf-8")
    qrels.write_text("".join(f"q{q} 0 d0 1\n" for q in range(300)), encoding="utf-8")
    adjusted.write_text("".join(f"{q} 0 {d} 1\n" for q, d in pairs[:-1]), encoding="utf-8")
    argv = ["metrics", "--qrels", str(qrels), "--adjusted", str(adjusted), "--run", str(run)]
    assert main([*argv, "--bootstrap", "1"]) == 0
    captured = capsys.readouterr()
    assert "1 of 3000 retrieved top-10 pairs are unjudged" in captured.err
    assert "99.9%" in captured.out and "100.0%" not in captured.out


def test_input_errors_are_reported_without_traceback(files, tmp_path):
    with pytest.raises(SystemExit, match="error: .*missing.qrels"):
        main(["audit", "--qrels", str(tmp_path / "missing.qrels"), "--judge", files["judge"]])
    with pytest.raises(SystemExit, match=r"error: .*a\.trec:1: expected 4 TREC qrel columns"):
        main(["audit", "--qrels", files["qrels"], "--judge", files["a"]])
    latin1 = tmp_path / "latin1.qrels"
    latin1.write_bytes(b"q1 0 caf\xe9 1\n")
    with pytest.raises(SystemExit, match=r"error: .*latin1\.qrels: not valid UTF-8"):
        main(["audit", "--qrels", files["qrels"], "--judge", str(latin1)])


def test_run_names(files, tmp_path, capsys):
    path = tmp_path / "lr=0.1" / "bm25.trec"
    path.parent.mkdir()
    path.write_text(Path(files["a"]).read_text(encoding="utf-8"), encoding="utf-8")
    argv = ["metrics", "--qrels", files["qrels"], "--adjusted", files["judge"]]
    out, _ = _json(capsys, *argv, "--run", str(path), "--run", f"Org/model={path}")
    assert list(out["models"]) == ["bm25", "Org/model"]
    for spec in (f"={path}", "name="):
        with pytest.raises(SystemExit, match="expected a path or name=path"):
            main([*argv, "--run", spec])


def test_prompt_command(tmp_path, capsys):
    code = tmp_path / "snippet.py"
    code.write_text("\ufeffx = 1", encoding="utf-8")
    out, _ = _json(capsys, "prompt", "--query", "Q", "--code-file", str(code))
    assert out["user"] == "Query:\nQ\nCode:\n```\nx = 1\n```"
    with pytest.raises(SystemExit) as exc:
        main(["prompt", "--query", "Q", "--code", "x", "--code-file", str(code)])
    assert exc.value.code == 2
    with pytest.raises(SystemExit, match="Provide --code or --code-file"):
        main(["prompt", "--query", "Q"])


def test_demo_output(capsys):
    out, _ = _json(capsys, "demo")
    assert out["rank_shift_mrr"]["kendall_tau_b"] == -0.333333
    assert out["rank_shift_mrr"]["spearman_rho"] == -0.5
    assert out["cpu_detector_summary"] == {
        "unlabeled_candidates_inspected": 30,
        "flagged_hidden_positives": 4,
        "true_hidden_positives_in_pool": 10,
        "detector_precision": 1.0,
        "detector_recall": 0.4,
        "threshold": 0.45,
    }
    assert main(["demo"]) == 0
    text = capsys.readouterr().out
    assert "Hidden-positive share among positives : 50.0%" in text
    assert "Kendall tau-b = -0.333 | Spearman rho = -0.500" in text
