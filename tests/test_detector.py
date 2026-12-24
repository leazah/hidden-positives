import pytest

from hidden_positives.demo import build_synthetic_benchmark
from hidden_positives.detector import (
    ast_structural_similarity,
    code_aware_tokenize,
    detect_hidden_positive_candidates,
)


def test_code_aware_tokenize_splits_camel_and_snake():
    assert code_aware_tokenize("BaseModel parse_json_str HTTPServer") == [
        "base",
        "model",
        "parse",
        "json",
        "str",
        "http",
        "server",
    ]


def test_ast_similarity_alpha_renaming_and_non_python():
    c1 = 'def f(x, y):\n    """doc"""\n    return x + y\n'
    c2 = "def add_nums(a, b):\n    return a + b\n"
    assert ast_structural_similarity(c1, c2) == pytest.approx(1.0)

    js_code = "function add(a, b) { return a + b; }"
    assert ast_structural_similarity(c1, js_code) is None


def test_detect_hidden_positive_candidates_on_synthetic_benchmark():
    bench = build_synthetic_benchmark()
    cands = detect_hidden_positive_candidates(
        bench.original_qrels,
        bench.runs["semantic-generalizer"],
        bench.corpus,
        bench.queries,
        k=10,
        threshold=0.40,
    )
    # Original positives must never appear in unlabeled candidates
    assert all(not c.doc_id.endswith("_orig") for c in cands)
    # Top-scored candidates should be predominantly true alternative implementations
    top5_alts = sum(1 for c in cands[:5] if c.doc_id.endswith("_alt"))
    assert top5_alts >= 4
