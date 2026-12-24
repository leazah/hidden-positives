"""Self-contained synthetic benchmark illustrating the hidden-positives effect on CPU.

NOTE: All queries, code snippets, and retrieval runs in this module are synthetic
illustrative examples created for reproducible local testing and demonstration.
They are NOT official data from arXiv:2612.33656.
"""

from __future__ import annotations

from dataclasses import dataclass

from hidden_positives.io import Qrels, Run, TextMap


@dataclass(frozen=True)
class SyntheticBenchmark:
    """Container for the synthetic illustrative code-retrieval dataset."""

    queries: TextMap
    corpus: TextMap
    original_qrels: Qrels
    complete_qrels: Qrels
    runs: dict[str, Run]


def build_synthetic_benchmark() -> SyntheticBenchmark:
    """Construct a synthetic Python code-retrieval benchmark (10 queries, 30 snippets).

    Each query has:
    - 1 originally annotated positive (d{i}_orig)
    - 1 unlabeled valid alternative implementation (d{i}_alt, a hidden positive)
    - 1 near-miss hard negative (d{i}_neg) that shares vocabulary with wrong behavior

    Three simulated retrievers are evaluated:
    - surface-overfit: favors the single original docstring/name match
    - lexical-bm25: mixes lexical matches and near-miss hard negatives
    - semantic-generalizer: ranks valid alternative implementations at #1,
      getting penalized under single-label qrels and winning once hidden positives are judged.
    """
    items: list[tuple[str, str, str, str, str]] = [
        (
            "q01",
            "convert dictionary to sorted json string",
            "import json\ndef to_sorted_json(data):\n    return json.dumps(data, sort_keys=True)\n",
            "import json\ndef serialize_json_sorted(payload, indent=None):\n"
            "    return json.dumps(payload, sort_keys=True, indent=indent)\n",
            "import json\ndef parse_json_dict(raw_text):\n    return json.loads(raw_text)\n",
        ),
        (
            "q02",
            "flatten a list of lists in python",
            "def flatten_lists(nested):\n"
            "    return [item for sublist in nested for item in sublist]\n",
            "def concat_nested(matrix):\n    out = []\n    for row in matrix:\n"
            "        for elem in row:\n            out.append(elem)\n    return out\n",
            "def split_into_chunks(seq, size):\n"
            "    return [seq[i:i + size] for i in range(0, len(seq), size)]\n",
        ),
        (
            "q03",
            "compute sha256 hex digest of a string",
            "import hashlib\ndef sha256_hex(text):\n"
            "    return hashlib.sha256(text.encode('utf-8')).hexdigest()\n",
            "import hashlib\ndef hash_string_sha256(s):\n    h = hashlib.sha256()\n"
            "    h.update(s.encode('utf-8'))\n    return h.hexdigest()\n",
            "import hashlib\ndef md5_checksum(raw_bytes):\n"
            "    return hashlib.md5(raw_bytes).hexdigest()\n",
        ),
        (
            "q04",
            "remove duplicate elements from list preserving order",
            "def dedupe_preserve_order(items):\n    return list(dict.fromkeys(items))\n",
            "def unique_ordered(values):\n    seen = set()\n    result = []\n"
            "    for v in values:\n        if v not in seen:\n"
            "            seen.add(v)\n            result.append(v)\n    return result\n",
            "def count_duplicates(items):\n    return len(items) - len(set(items))\n",
        ),
        (
            "q05",
            "read utf8 text file and strip trailing newlines",
            "from pathlib import Path\ndef read_stripped_lines(path):\n"
            "    text = Path(path).read_text(encoding='utf-8')\n"
            "    return [line.rstrip('\\r\\n') for line in text.splitlines()]\n",
            "def load_lines_clean(filepath):\n"
            "    with open(filepath, 'r', encoding='utf-8') as fh:\n"
            "        return [ln.rstrip('\\r\\n') for ln in fh]\n",
            "from pathlib import Path\ndef write_lines_utf8(path, lines):\n"
            "    Path(path).write_text('\\n'.join(lines), encoding='utf-8')\n",
        ),
        (
            "q06",
            "check if a string is a palindrome ignoring case and spaces",
            "def is_palindrome(text):\n"
            "    cleaned = ''.join(ch.lower() for ch in text if not ch.isspace())\n"
            "    return cleaned == cleaned[::-1]\n",
            "def check_palindrome_norm(s):\n"
            "    norm = s.replace(' ', '').lower()\n"
            "    return norm == ''.join(reversed(norm))\n",
            "def reverse_words(text):\n    return ' '.join(reversed(text.split()))\n",
        ),
        (
            "q07",
            "merge two dictionaries without mutating inputs",
            "def merge_dicts(left, right):\n    merged = dict(left)\n"
            "    merged.update(right)\n    return merged\n",
            "def combine_mappings(a, b):\n    return {**a, **b}\n",
            "def invert_dict(mapping):\n    return {v: k for k, v in mapping.items()}\n",
        ),
        (
            "q08",
            "clamp numeric value between lower and upper bounds",
            "def clamp_value(x, lo, hi):\n    return max(lo, min(x, hi))\n",
            "def bound_number(val, low, high):\n    if val < low:\n        return low\n"
            "    if val > high:\n        return high\n    return val\n",
            "def normalize_unit(x, lo, hi):\n"
            "    return (x - lo) / (hi - lo) if hi != lo else 0.0\n",
        ),
        (
            "q09",
            "compute greatest common divisor of two integers",
            "def gcd_euclid(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n",
            "import math\ndef greatest_common_divisor(x, y):\n    return math.gcd(x, y)\n",
            "import math\ndef least_common_multiple(x, y):\n"
            "    return abs(x * y) // math.gcd(x, y) if x and y else 0\n",
        ),
        (
            "q10",
            "group list of dicts by a key field",
            "from collections import defaultdict\ndef group_by_key(records, key):\n"
            "    groups = defaultdict(list)\n    for row in records:\n"
            "        groups[row[key]].append(row)\n    return dict(groups)\n",
            "def bucket_records(items, field):\n    out = {}\n"
            "    for entry in items:\n"
            "        out.setdefault(entry[field], []).append(entry)\n    return out\n",
            "def sort_by_key(records, key):\n    return sorted(records, key=lambda r: r[key])\n",
        ),
    ]

    queries: TextMap = {}
    corpus: TextMap = {}
    original_qrels: Qrels = {}
    complete_qrels: Qrels = {}

    for qid, qtext, orig_code, alt_code, neg_code in items:
        queries[qid] = qtext
        d_orig, d_alt, d_neg = f"{qid}_orig", f"{qid}_alt", f"{qid}_neg"
        corpus[d_orig] = orig_code
        corpus[d_alt] = alt_code
        corpus[d_neg] = neg_code
        original_qrels[qid] = {d_orig: 1, d_alt: 0, d_neg: 0}
        complete_qrels[qid] = {d_orig: 1, d_alt: 1, d_neg: 0}

    all_qids = [it[0] for it in items]
    runs: dict[str, Run] = {
        "surface-overfit": {},
        "lexical-bm25": {},
        "semantic-generalizer": {},
    }
    for idx, qid in enumerate(all_qids):
        d_orig, d_alt, d_neg = f"{qid}_orig", f"{qid}_alt", f"{qid}_neg"
        other_q = all_qids[(idx + 1) % len(all_qids)]
        d_distractor = f"{other_q}_neg"

        # surface-overfit: hits d_orig at #1 on 6/10 queries, drops to #3 on the rest
        if idx < 6:
            runs["surface-overfit"][qid] = [
                (d_orig, 0.95),
                (d_neg, 0.72),
                (d_distractor, 0.50),
                (d_alt, 0.30),
            ]
        else:
            runs["surface-overfit"][qid] = [
                (d_neg, 0.88),
                (d_distractor, 0.65),
                (d_orig, 0.40),
                (d_alt, 0.25),
            ]

        # lexical-bm25: solid middle baseline, often ranks d_neg above d_alt
        if idx % 2 == 0:
            runs["lexical-bm25"][qid] = [
                (d_orig, 0.85),
                (d_neg, 0.75),
                (d_alt, 0.60),
                (d_distractor, 0.20),
            ]
        else:
            runs["lexical-bm25"][qid] = [
                (d_neg, 0.82),
                (d_orig, 0.78),
                (d_alt, 0.64),
                (d_distractor, 0.22),
            ]

        # semantic-generalizer: ranks valid alternative (d_alt) at #1 on 8/10 queries
        if idx < 8:
            runs["semantic-generalizer"][qid] = [
                (d_alt, 0.96),
                (d_orig, 0.89),
                (d_neg, 0.41),
                (d_distractor, 0.15),
            ]
        else:
            runs["semantic-generalizer"][qid] = [
                (d_orig, 0.94),
                (d_alt, 0.90),
                (d_neg, 0.38),
                (d_distractor, 0.12),
            ]

    return SyntheticBenchmark(
        queries=queries,
        corpus=corpus,
        original_qrels=original_qrels,
        complete_qrels=complete_qrels,
        runs=runs,
    )
