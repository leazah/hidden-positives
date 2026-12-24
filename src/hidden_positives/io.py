"""I/O helpers for TREC and JSONL code retrieval artifacts."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

Qrels = dict[str, dict[str, int]]
Run = dict[str, list[tuple[str, float]]]
TextMap = dict[str, str]

_QUERY_KEYS = ("query_id", "qid")
_DOC_KEYS = ("doc_id", "code_id", "docid")
_LABEL_KEYS = ("relevance", "label", "rel", "judge_label")


@contextmanager
def open_text(path: Path) -> Iterator[TextIO]:
    """Open a UTF-8 file for reading, naming the file if it cannot be decoded."""
    # utf-8-sig drops a leading byte-order mark, which would otherwise corrupt the first query id
    with path.open("r", encoding="utf-8-sig") as fh:
        try:
            yield fh
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: not valid UTF-8 ({exc})") from exc


def check_positive_threshold(positive_threshold: int) -> None:
    """Reject thresholds that would turn missing (0) labels into positives."""
    if positive_threshold < 1:
        raise ValueError("positive_threshold must be >= 1")


def round_or_none(value: float | None, ndigits: int = 6) -> float | None:
    """Round a statistic for output, keeping None for undefined values."""
    return None if value is None else round(value, ndigits)


def _is_jsonl(path: Path) -> bool:
    return path.suffix.lower() in {".jsonl", ".ndjson", ".json"}


def _iter_jsonl(lines: Iterable[str], path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (line number, record) for each non-blank line of a JSON Lines file."""
    for lineno, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path}:{lineno}: expected one JSON object per line "
                f"({exc.msg} at column {exc.colno})"
            ) from exc
        if not isinstance(obj, dict):
            raise ValueError(
                f"{path}:{lineno}: expected one JSON object per line, got {type(obj).__name__}"
            )
        yield lineno, obj


def _iter_trec(lines: Iterable[str]) -> Iterator[tuple[int, list[str]]]:
    """Yield (line number, columns), skipping blank lines and ``#`` comments."""
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if line and not line.startswith("#"):
            yield lineno, line.split()


def _first_value(obj: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    """Return the first non-null value among keys as a string, or None if missing or empty."""
    for key in keys:
        if obj.get(key) is not None:
            return str(obj[key]) or None
    return None


def _parse_int_label(raw: Any, path: Path, lineno: int) -> int:
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"yes", "true", "relevant"}:
            return 1
        if low in {"no", "false", "irrelevant"}:
            return 0
        try:
            value = float(low)
        except ValueError:
            raise ValueError(f"{path}:{lineno}: unsupported relevance label {raw!r}") from None
    elif isinstance(raw, float):
        value = raw
    else:
        raise ValueError(f"{path}:{lineno}: unsupported relevance label {raw!r}")
    if not value.is_integer():
        raise ValueError(f"{path}:{lineno}: non-integer relevance label {raw!r}")
    return int(value)


def _record_label(obj: dict[str, Any], path: Path, lineno: int) -> int:
    """Return the first label field of a record, rejecting a contradicting second one.

    Other fields may hold unrelated text or the same verdict on another scale.
    """
    raw = [(key, obj[key]) for key in _LABEL_KEYS if obj.get(key) not in (None, "")]
    if not raw:
        raise ValueError(f"{path}:{lineno}: missing relevance/label field")
    main_key, main_raw = raw[0]
    label = _parse_int_label(main_raw, path, lineno)
    for key, value in raw[1:]:
        try:
            other = _parse_int_label(value, path, lineno)
        except ValueError:
            continue
        if (other >= 1) != (label >= 1):
            raise ValueError(
                f"{path}:{lineno}: label fields {main_key!r} ({main_raw!r}) and "
                f"{key!r} ({value!r}) disagree"
            )
    return label


def _parse_float(raw: Any, field: str, path: Path, lineno: int) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{path}:{lineno}: invalid {field} {raw!r}") from None
    if math.isnan(value):
        raise ValueError(f"{path}:{lineno}: invalid {field} {raw!r}")
    return value


def load_qrels(path: str | Path) -> Qrels:
    """Load relevance judgments from a TREC qrels file or JSONL file.

    Raises ValueError when a (query, document) pair is repeated with a different label:
    multiple annotations per pair must be aggregated first.
    """
    p = Path(path)
    qrels: Qrels = {}

    def add(qid: str, did: str, rel: int, lineno: int) -> None:
        if qrels.setdefault(qid, {}).setdefault(did, rel) != rel:
            raise ValueError(
                f"{p}:{lineno}: conflicting labels for query {qid!r}, document {did!r} "
                f"({qrels[qid][did]} and {rel})"
            )

    with open_text(p) as fh:
        if _is_jsonl(p):
            for lineno, obj in _iter_jsonl(fh, p):
                qid = _first_value(obj, _QUERY_KEYS)
                did = _first_value(obj, _DOC_KEYS)
                if qid is None or did is None:
                    raise ValueError(f"{p}:{lineno}: missing query_id or doc_id")
                add(qid, did, _record_label(obj, p, lineno), lineno)
        else:
            for lineno, parts in _iter_trec(fh):
                if len(parts) != 4:
                    hint = " (is this a run file?)" if len(parts) > 4 else ""
                    raise ValueError(
                        f"{p}:{lineno}: expected 4 TREC qrel columns, got {len(parts)}{hint}"
                    )
                qid, _iter, did, rel_s = parts
                add(qid, did, _parse_int_label(rel_s, p, lineno), lineno)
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
    """Load a retrieval run from a TREC run file or JSONL file.

    Documents are ranked by decreasing score, ties broken by ascending doc_id; a document
    listed twice keeps its best score. JSONL records without a score fall back to their rank,
    then to their position in the file. The TREC rank column is ignored.
    """
    p = Path(path)
    raw_run: dict[str, dict[str, float]] = {}
    sources: dict[str, str] = {}
    positions: dict[str, int] = {}

    def add(qid: str, did: str, score: float) -> None:
        docs = raw_run.setdefault(qid, {})
        docs[did] = max(score, docs.get(did, score))

    def add_record(qid: str, item: dict[str, Any], where: str, lineno: int) -> None:
        did = _first_value(item, _DOC_KEYS)
        if did is None:
            raise ValueError(f"{p}:{lineno}: {where}missing doc_id")
        positions[qid] = positions.get(qid, 0) + 1
        if item.get("score") is not None:
            source, score = "score", _parse_float(item["score"], "score", p, lineno)
        elif item.get("rank") is not None:
            source, score = "rank", -_parse_float(item["rank"], "rank", p, lineno)
        elif any(item.get(key) is not None for key in _LABEL_KEYS):
            raise ValueError(
                f"{p}:{lineno}: {where}relevance label without score or rank "
                "(is this a judgments file?)"
            )
        else:
            source, score = "position", -float(positions[qid])
        if sources.setdefault(qid, source) != source:
            raise ValueError(
                f"{p}:{lineno}: query {qid!r} mixes results ordered by {sources[qid]} "
                f"and by {source}"
            )
        add(qid, did, score)

    with open_text(p) as fh:
        if _is_jsonl(p):
            for lineno, obj in _iter_jsonl(fh, p):
                qid = _first_value(obj, _QUERY_KEYS)
                if qid is None:
                    raise ValueError(f"{p}:{lineno}: missing query_id")
                if isinstance(obj.get("results"), list):
                    for idx, item in enumerate(obj["results"]):
                        where = f"results[{idx}]: "
                        if not isinstance(item, dict):
                            raise ValueError(f"{p}:{lineno}: {where}expected a JSON object")
                        add_record(qid, item, where, lineno)
                else:
                    add_record(qid, obj, "", lineno)
        else:
            for lineno, parts in _iter_trec(fh):
                if len(parts) < 5:
                    raise ValueError(
                        f"{p}:{lineno}: expected >=5 TREC run columns, got {len(parts)}"
                    )
                qid, _q0, did, rank_s, score_s = parts[:5]
                if len(parts) > 6:
                    # Spaces in the tag are harmless, but in a doc_id they shift the columns
                    _parse_float(rank_s, "rank", p, lineno)
                add(qid, did, _parse_float(score_s, "score", p, lineno))

    return {
        qid: sorted(docs.items(), key=lambda kv: (-kv[1], kv[0])) for qid, docs in raw_run.items()
    }


def load_text_map(
    path: str | Path,
    id_keys: tuple[str, ...] = ("doc_id", "code_id", "docid", "query_id", "qid", "id"),
    text_keys: tuple[str, ...] = ("code", "text", "query", "content"),
) -> TextMap:
    """Load a JSONL mapping of {id -> text} for corpus snippets or queries."""
    p = Path(path)
    mapping: TextMap = {}
    with open_text(p) as fh:
        for lineno, obj in _iter_jsonl(fh, p):
            item_id = _first_value(obj, id_keys)
            text_val = next((str(obj[k]) for k in text_keys if obj.get(k) is not None), None)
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
