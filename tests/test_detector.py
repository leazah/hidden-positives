import math
import warnings

import pytest

from hidden_positives.demo import build_synthetic_benchmark
from hidden_positives.detector import (
    _strip_docstrings_and_normalize_ast,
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


# Two one-line sorters that differ in every name. With N = 2 documents, a term found in one of
# them has idf ln(3/2) + 1 and a term found in both has idf 1.
SORTERS = {
    "p": "def sort_list(xs):\n    return sorted(xs)\n",
    "c": "def order_list(ys):\n    return sorted(ys)\n",
}
IDF_RARE = math.log(3 / 2) + 1
# Shared terms: list, sorted. Unshared: sort/order once and xs/ys twice.
SORTERS_LEXICAL = 2 / (2 + 5 * IDF_RARE**2)


def _detect_one(corpus, query=None, **kwargs):
    queries = None if query is None else {"q": query}
    cands = detect_hidden_positive_candidates(
        {"q": {"p": 1}}, {"q": [("c", 1.0)]}, corpus, queries, **kwargs
    )
    assert [c.doc_id for c in cands] == ["c"]
    return cands[0]


def test_score_with_query_and_ast():
    cand = _detect_one(SORTERS, "sort a list")
    coverage = 1 / (1 + IDF_RARE)  # list is covered, sort is not
    assert cand.lexical_sim_to_positive == pytest.approx(SORTERS_LEXICAL)
    assert cand.ast_sim_to_positive == 1.0
    assert cand.query_token_coverage == pytest.approx(coverage)
    assert cand.rank_prior == 1.0
    assert cand.combined_score == pytest.approx(
        0.35 + 0.25 * SORTERS_LEXICAL + 0.15 + 0.25 * coverage
    )
    assert cand.combined_score == pytest.approx(0.6460293797966269)


def test_score_without_query_or_without_ast():
    cand = _detect_one(SORTERS)
    assert cand.combined_score == pytest.approx(0.40 + 0.35 * SORTERS_LEXICAL + 0.25)

    plain = {"p": "alpha beta", "c": "alpha gamma"}
    lexical = 1 / (1 + IDF_RARE**2)
    cand = _detect_one(plain)
    assert cand.ast_sim_to_positive is None
    assert cand.combined_score == pytest.approx(0.5 + 0.5 * lexical)

    # delta is in no document, so its idf is ln(3) + 1
    cand = _detect_one(plain, "alpha delta")
    coverage = 1 / (2 + math.log(3))
    assert cand.query_token_coverage == pytest.approx(coverage)
    assert cand.combined_score == pytest.approx(0.40 + 0.30 * lexical + 0.30 * coverage)


def test_threshold_is_applied_to_the_combined_score():
    corpus = {"p": "def f(a, b):\n    return a + b\n", "c": "def f(a, b):\n    return a - b\n"}
    # 6 of 10 distinct trigrams are shared; the names are single letters, so no lexical tokens
    assert ast_structural_similarity(corpus["p"], corpus["c"]) == pytest.approx(0.6)
    cand = _detect_one(corpus, "subtract")
    assert cand.combined_score == pytest.approx(0.35 + 0.15 * 0.6)
    assert not cand.is_candidate_hidden_positive
    assert _detect_one(corpus, "subtract", threshold=0.43).is_candidate_hidden_positive


def test_uninformative_query_is_never_flagged_even_for_an_identical_structure():
    cand = _detect_one(SORTERS, "#" * 25, threshold=0.0)
    assert cand.ast_sim_to_positive == 1.0
    assert cand.combined_score == 0.0
    assert not cand.is_candidate_hidden_positive


@pytest.mark.parametrize("query", ["\u5217\u8868\u6392\u5e8f", "C", "return none"])
def test_query_without_matching_tokens_is_not_treated_as_uninformative(query):
    cand = _detect_one(SORTERS, query)
    assert cand.query_token_coverage == 0.0
    assert cand.combined_score == pytest.approx(0.35 + 0.25 * SORTERS_LEXICAL + 0.15)
    assert cand.is_candidate_hidden_positive


def test_candidate_selection_ranks_and_missing_documents():
    corpus = {did: f"{did}{did} shared" for did in ("a", "b", "c", "p")}
    run = {"q": [("a", 0.9), ("a", 0.8), ("b", 0.7), ("missing", 0.6), ("p", 0.5), ("c", 0.4)]}

    def ranks(k: int) -> dict[str, int]:
        cands = detect_hidden_positive_candidates({"q": {"p": 1}}, run, corpus, k=k)
        return {c.doc_id: c.rank for c in cands}

    assert ranks(2) == {"a": 1, "b": 2}
    assert ranks(10) == {"a": 1, "b": 2, "c": 5}
    for k in (0, -1):
        with pytest.raises(ValueError, match="k must be"):
            ranks(k)


def test_best_similarity_over_several_positives_and_threshold():
    corpus = {"p3": "alpha beta", "p1": "alpha gamma", "c": "alpha gamma"}
    run = {"q": [("p1", 2.0), ("c", 1.0)]}
    qrels = {"q": {"p1": 1, "p3": 3}}
    (cand,) = detect_hidden_positive_candidates(qrels, run, corpus)
    assert (cand.doc_id, cand.rank) == ("c", 2)
    assert cand.lexical_sim_to_positive == pytest.approx(1.0)
    assert cand.combined_score == pytest.approx(0.5 / math.log2(3) + 0.5)
    graded = detect_hidden_positive_candidates(qrels, run, corpus, positive_threshold=2)
    assert [c.doc_id for c in graded] == ["p1", "c"]


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("XMLHttpRequest2 SHA256Hash getURL", "xml http request 2 sha 256 hash get url"),
        ("getIDs URLs PDFs", "get ids urls pdfs"),
        ("toJSONAsString readCSVAsDict", "to json as string read csv as dict"),
        ("donn\u00e9es na\u00efve_bayes", "donn\u00e9es na\u00efve bayes"),
        ("get\u00c9tatCivil", "get \u00e9tat civil"),
        ("\u5b66\u751f\u5217\u8868", "\u5b66\u751f\u5217\u8868"),
        # Latin words next to letters without case (Chinese, Korean, Japanese)
        ("\u8bfb\u53d6JSON\u6587\u4ef6", "\u8bfb\u53d6 json \u6587\u4ef6"),
        ("JSON\uc744 list\u8f6c\u6362dict", "json \uc744 list \u8f6c\u6362 dict"),
        ("JSON\u3092\u8aad\u3080", "json \u3092\u8aad\u3080"),
        ("x ** p # ####", ""),
    ],
)
def test_tokenizer_acronyms_and_scripts(text, tokens):
    assert code_aware_tokenize(text, remove_stopwords=False) == tokens.split()


def test_tokenizer_stopwords():
    assert code_aware_tokenize("return true value") == ["value"]
    assert code_aware_tokenize("return true value", remove_stopwords=False) == [
        "return",
        "true",
        "value",
    ]


def test_ast_tokens_are_in_source_order():
    assert _strip_docstrings_and_normalize_ast(
        "def f(a, *b):\n    'doc'\n    return g(a.x, 1)"
    ) == [
        "Module",
        "FunctionDef:args=2",
        "arguments",
        "Arg",
        "Arg",
        "Return",
        "Call:g",
        "Var",
        "Attr:.x",
        "Var",
        "Const:int",
    ]


@pytest.mark.parametrize(
    ("code_a", "code_b"),
    [
        # Positional-only marker, recursion under another name, Windows line ends and BOM
        ("def f(a, b, /, c): return a", "def f(a, b, c): return a"),
        ("def f(n): return n * f(n - 1)", "def g(k): return k * g(k - 1)"),
        ("    def f(x):\r\n\r\n        return x\r\n", "def f(x):\n    return x\n"),
        ("\ufeffx = 1\n", "y = 2\n"),
    ],
)
def test_ast_similarity_ignores_superficial_differences(code_a, code_b):
    assert ast_structural_similarity(code_a, code_b) == 1.0


def test_ast_similarity_keeps_meaningful_differences():
    def tokens(code):
        return _strip_docstrings_and_normalize_ast(code)

    assert "FunctionDef:args=5" in tokens("def f(a, /, b, *args, c, **kw): pass")
    assert ast_structural_similarity("def f(x): return len(x)", "def f(x): return sum(x)") < 1.0
    # A bare call inside a method is the builtin, not the method itself
    wrap_sum = "    def sum(self):\n        return sum(self.values)\n"
    wrap_max = "    def max(self):\n        return max(self.values)\n"
    assert ast_structural_similarity(wrap_sum, wrap_max) == pytest.approx(0.4)
    static_sum = "class A:\n    @staticmethod\n    def sum(x):\n        return sum(x)\n"
    static_max = static_sum.replace("sum", "max")
    assert ast_structural_similarity(static_sum, static_max) < 1.0


def test_snippets_without_code_have_no_ast_similarity():
    assert ast_structural_similarity("# TODO\n", "") is None
    assert ast_structural_similarity('"""Only a docstring."""', "") is None
    cand = _detect_one({"p": "# TODO\n", "c": ""})
    assert (cand.combined_score, cand.is_candidate_hidden_positive) == (0.0, False)


def test_long_or_deeply_nested_snippets_do_not_crash():
    # Deeper than the recursion limit. Module, Assign, Var, 1199 BinOp + Add pairs, 1200 constants
    long_sum = "x = " + "+".join(["1"] * 1200)
    tokens = _strip_docstrings_and_normalize_ast(long_sum)
    assert len(tokens) == 3 + 2 * 1199 + 1200
    # Too complex for the parser itself
    assert _strip_docstrings_and_normalize_ast("x = " + "-" * 50000 + "1") is None
    assert _detect_one({"p": SORTERS["p"], "c": long_sum}).doc_id == "c"


def test_parsing_snippets_emits_no_warnings():
    code = "import re\ndef digits(s):\n    return re.match('\\d+', s)\n"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ast_structural_similarity(code, code.replace("d+", "w+")) == 1.0


def test_demo_detector_precision_per_simulated_run():
    bench = build_synthetic_benchmark()
    flagged = {}
    for name, run in bench.runs.items():
        cands = detect_hidden_positive_candidates(
            bench.original_qrels, run, bench.corpus, bench.queries
        )
        hits = [c.doc_id for c in cands if c.is_candidate_hidden_positive]
        flagged[name] = (len(hits), sum(did.endswith("_alt") for did in hits))
    assert flagged == {
        "surface-overfit": (5, 1),
        "lexical-bm25": (5, 1),
        "semantic-generalizer": (4, 4),
    }
