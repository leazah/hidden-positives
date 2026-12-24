"""I/O helpers for TREC and JSONL code retrieval artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

Qrels = dict[str, dict[str, int]]
Run = dict[str, list[tuple[str, float]]]
TextMap = dict[str, str]


def _is_jsonl(path: Path) -> bool:
    return path.suffix.lower() in {".jsonl", ".ndjson", ".json"}


def _parse_int_label(raw: Any, path: Path, lineno: int) -> int:
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError(f"{path}:{lineno}: non-integer relevance label {raw!r}")
        return int(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"yes", "true", "relevant"}:
            return 1
        if low in {"no", "false", "irrelevant"}:
            return 0
        val = float(low)
        if not val.is_integer():
            raise ValueError(f"{path}:{lineno}: non-integer relevance label {raw!r}")
        return int(val)
    raise ValueError(f"{path}:{lineno}: unsupported relevance label {raw!r}")


def load_qrels(path: str | Path) -> Qrels:
    """Load relevance judgments from a TREC qrels file or JSONL file."""
    p = Path(path)
    qrels: Qrels = {}
    with p.open("r", encoding="utf-8") as fh:
        if _is_jsonl(p):
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                qid_raw = obj.get("query_id", obj.get("qid"))
                did_raw = obj.get("doc_id", obj.get("code_id", obj.get("docid")))
                if qid_raw is None or did_raw is None or not str(qid_raw) or not str(did_raw):
                    raise ValueError(f"{p}:{lineno}: missing query_id or doc_id")
                rel_raw = None
                for key in ("relevance", "label", "rel", "judge_label"):
                    if key in obj and obj[key] is not None:
                        rel_raw = obj[key]
                        break
                if rel_raw is None:
                    raise ValueError(f"{p}:{lineno}: missing relevance/label field")
                qrels.setdefault(str(qid_raw), {})[str(did_raw)] = _parse_int_label(
                    rel_raw, p, lineno
                )
        else:
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 4:
                    raise ValueError(
                        f"{p}:{lineno}: expected 4 TREC qrel columns, got {len(parts)}"
                    )
                qid, _iter, did, rel_s = parts[0], parts[1], parts[2], parts[3]
                qrels.setdefault(qid, {})[did] = _parse_int_label(rel_s, p, lineno)
    return qrels


def save_qrels_jsonl(qrels: Qrels, path: str | Path) -> None:
    """Save relevance judgments as JSONL."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for qid in sorted(qrels):
            for did in sorted(qrels[qid]):
                rec = {"query_id": qid, "doc_id": did, "relevance": qrels[qid][did]}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_run(path: str | Path) -> Run:
    """Load a retrieval run from a TREC run file or JSONL file."""
    p = Path(path)
    raw_run: dict[str, dict[str, float]] = {}
    with p.open("r", encoding="utf-8") as fh:
        if _is_jsonl(p):
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                qid_raw = obj.get("query_id", obj.get("qid"))
                if qid_raw is None or not str(qid_raw):
                    raise ValueError(f"{p}:{lineno}: missing query_id")
                qid = str(qid_raw)
                if "results" in obj and isinstance(obj["results"], list):
                    for idx, item in enumerate(obj["results"]):
                        did_raw = item.get("doc_id", item.get("code_id"))
                        if did_raw is None or not str(did_raw):
                            continue
                        did = str(did_raw)
                        score = float(item["score"]) if "score" in item else float(-idx)
                        qmap = raw_run.setdefault(qid, {})
                        if did not in qmap or score > qmap[did]:
                            qmap[did] = score
                else:
                    did_raw = obj.get("doc_id", obj.get("code_id", obj.get("docid")))
                    if did_raw is None or not str(did_raw):
                        raise ValueError(f"{p}:{lineno}: missing doc_id")
                    did = str(did_raw)
                    if "score" in obj and obj["score"] is not None:
                        score = float(obj["score"])
                    elif "rank" in obj and obj["rank"] is not None:
                        score = -float(obj["rank"])
                    else:
                        # Preserve input line order when score/rank are omitted
                        score = -float(lineno)
                    qmap = raw_run.setdefault(qid, {})
                    if did not in qmap or score > qmap[did]:
                        qmap[did] = score
        else:
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 5:
                    raise ValueError(
                        f"{p}:{lineno}: expected >=5 TREC run columns, got {len(parts)}"
                    )
                qid, _q0, did, _rank, score_s = (
                    parts[0],
                    parts[1],
                    parts[2],
                    parts[3],
                    parts[4],
                )
                score = float(score_s)
                qmap = raw_run.setdefault(qid, {})
                if did not in qmap or score > qmap[did]:
                    qmap[did] = score

    sorted_run: Run = {}
    for qid, doc_scores in raw_run.items():
        sorted_run[qid] = sorted(doc_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return sorted_run


def load_text_map(
    path: str | Path,
    id_keys: tuple[str, ...] = ("doc_id", "code_id", "query_id", "qid", "id"),
    text_keys: tuple[str, ...] = ("code", "text", "query", "content"),
) -> TextMap:
    """Load a JSONL mapping of {id -> text} for corpus snippets or queries."""
    p = Path(path)
    mapping: TextMap = {}
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj: dict[str, Any] = json.loads(line)
            item_id = None
            for k in id_keys:
                if k in obj and obj[k] is not None:
                    item_id = str(obj[k])
                    break
            text_val = None
            for k in text_keys:
                if k in obj and obj[k] is not None:
                    text_val = str(obj[k])
                    break
            if item_id is None or text_val is None:
                raise ValueError(f"{p}:{lineno}: could not find id/text fields in JSONL record")
            mapping[item_id] = text_val
    return mapping


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    """Write a list of dictionaries to a JSONL file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
