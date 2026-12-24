"""CPU-native code-aware tokenization, AST normalization, and hidden-positive candidate detection.

Implements lightweight, deterministic, zero-GPU heuristics to prioritize unlabeled
retrieved code snippets for human or LLM-as-a-judge review (complementing arXiv:2612.33656).
Note: The composite heuristic weights and threshold are this package's own CPU heuristics,
not parameters from arXiv:2612.33656. The retrieval rank prior carries the largest weight, and
the weight of an unavailable signal (no query text, code that is not valid Python) goes to the
others, so scores are only comparable between candidates with the same signals available.
"""

from __future__ import annotations

import ast
import math
import re
import textwrap
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass

from hidden_positives.io import Qrels, Run, TextMap, check_positive_threshold
from hidden_positives.metrics import dedup_top_k

_IDENTIFIER_RE = re.compile(r"[^\W\d]\w*|\d+")
# The first alternative keeps plural acronyms whole (URLs, IDs)
_CAMEL_RE = re.compile(
    r"[A-Z]{2,}s(?![A-Za-z])|[A-Z]+(?=[A-Z][a-z]|[0-9]|\b)|[A-Z]?[a-z]+|[0-9]+|-+"
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "by",
        "from",
        "is",
        "are",
        "be",
        "this",
        "that",
        "it",
        "as",
        "at",
        "or",
        "and",
        "def",
        "return",
        "self",
        "cls",
        "none",
        "true",
        "false",
        "pass",
        "var",
        "let",
        "const",
        "function",
        "public",
        "private",
        "static",
        "void",
    }
)


def _case_shape(char: str) -> str:
    """Map a non-ASCII character to an ASCII one of the same class for _CAMEL_RE.

    Letters without case (e.g. Chinese) map to "-", which separates them from adjacent words.
    """
    if char.isascii():
        return char
    if char.isdigit():
        return "0"
    if char.isupper():
        return "A"
    return "a" if char.islower() else "-"


def code_aware_tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenize source code or queries by splitting snake_case and camelCase/PascalCase.

    Single ASCII letters are dropped. Text without word separators (e.g. Chinese) gives one token
    per run of letters; scripts with combining marks (e.g. Hindi, Thai) are split at each mark.
    """
    tokens: list[str] = []
    for ident in _IDENTIFIER_RE.findall(unicodedata.normalize("NFKC", text)):
        for piece in ident.split("_"):
            shape = "".join(map(_case_shape, piece))
            for match in _CAMEL_RE.finditer(shape):
                low = piece[match.start() : match.end()].lower()
                if len(low) == 1 and low.isascii() and not low.isdigit():
                    continue
                if remove_stopwords and low in _STOPWORDS:
                    continue
                tokens.append(low)
    return tokens


def _strip_docstrings_and_normalize_ast(code: str) -> list[str] | None:
    """Parse Python code into a normalized sequence of AST structural tokens.

    Dedents indented methods, strips leading docstrings, normalizes variable references and
    calls to names bound in the snippet to a ``Var`` placeholder, and preserves control flow,
    operators, call/attribute structure, annotations, and decorators. Returns None if parsing
    fails or no code is left.
    """
    code = code.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # e.g. invalid escape sequences in the snippet
            tree = ast.parse(textwrap.dedent(code))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None

    # Names bound in the snippet. Method names are left out: a bare call inside a method refers to
    # an outer function or builtin of the same name.
    bound: set[str] = set()
    methods: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bound.add(node.name)
            methods.update(node.body)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            first_arg = next(iter(node.args.posonlyargs + node.args.args), None)
            is_method = first_arg is not None and first_arg.arg in ("self", "cls")
            if not is_method and node not in methods:
                bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        if (
            isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:]

    if not tree.body:
        return None

    # Pre-order traversal with an explicit stack: long expressions nest beyond the recursion limit
    tokens: list[str] = []
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        name = type(node).__name__
        if isinstance(node, (ast.Load, ast.Store, ast.Del)):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            n_args = len(a.posonlyargs) + len(a.args) + len(a.kwonlyargs)
            n_args += (a.vararg is not None) + (a.kwarg is not None)
            tokens.append(f"{name}:args={n_args}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                tokens.append(f"Call:.{node.func.attr}")
            elif isinstance(node.func, ast.Name):
                tokens.append("Call:Var" if node.func.id in bound else f"Call:{node.func.id}")
            else:
                tokens.append("Call:expr")
        elif isinstance(node, ast.Attribute):
            tokens.append(f"Attr:.{node.attr}")
        elif isinstance(node, ast.Constant):
            tokens.append(f"Const:{type(node.value).__name__}")
        elif isinstance(node, ast.Name):
            tokens.append("Var")
        elif isinstance(node, ast.arg):
            tokens.append("Arg")
        else:
            tokens.append(name)
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return tokens


def _ngrams(seq: list[str], n: int = 3) -> set[tuple[str, ...]]:
    if not seq:
        return set()
    if len(seq) < n:
        return {tuple(seq)}
    return {tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)}


def _ast_jaccard_from_grams(
    grams_a: set[tuple[str, ...]] | None,
    grams_b: set[tuple[str, ...]] | None,
) -> float | None:
    if grams_a is None or grams_b is None:
        return None
    if not grams_a and not grams_b:
        return 1.0
    union = grams_a | grams_b
    if not union:
        return 0.0
    return len(grams_a & grams_b) / len(union)


def ast_structural_similarity(code_a: str, code_b: str, *, ngram_size: int = 3) -> float | None:
    """Compute Jaccard similarity over n-grams of the normalized pre-order AST token sequence.

    Variable identity and operand order are ignored (``a - b`` equals ``b - a``). Returns None
    if either snippet is not valid Python or contains no code.
    """
    toks_a = _strip_docstrings_and_normalize_ast(code_a)
    toks_b = _strip_docstrings_and_normalize_ast(code_b)
    if toks_a is None or toks_b is None:
        return None
    return _ast_jaccard_from_grams(_ngrams(toks_a, ngram_size), _ngrams(toks_b, ngram_size))


def _tfidf_cosine(
    tokens_a: list[str], tokens_b: list[str], idf: dict[str, float], default_idf: float
) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    tf_a = Counter(tokens_a)
    tf_b = Counter(tokens_b)
    dot = 0.0
    for tok, count_a in tf_a.items():
        if tok in tf_b:
            w = idf.get(tok, default_idf)
            dot += (count_a * w) * (tf_b[tok] * w)
    if dot == 0.0:
        return 0.0
    norm_a = math.sqrt(sum((c * idf.get(t, default_idf)) ** 2 for t, c in tf_a.items()))
    norm_b = math.sqrt(sum((c * idf.get(t, default_idf)) ** 2 for t, c in tf_b.items()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return min(1.0, dot / (norm_a * norm_b))


def _query_coverage(
    query_tokens: list[str], code_tokens: list[str], idf: dict[str, float], oov_idf: float
) -> float:
    """IDF-weighted fraction of query tokens covered by the code snippet."""
    if not query_tokens or not code_tokens:
        return 0.0
    q_unique = set(query_tokens)
    c_unique = set(code_tokens)
    # fsum is independent of the (hash-seed dependent) set iteration order
    total_w = math.fsum(idf.get(t, oov_idf) for t in q_unique)
    if total_w == 0.0:
        return 0.0
    matched_w = math.fsum(idf.get(t, oov_idf) for t in (q_unique & c_unique))
    return matched_w / total_w


@dataclass(frozen=True)
class CandidateScore:
    """Audit record for a non-positive retrieved candidate."""

    query_id: str
    doc_id: str
    rank: int
    retrieval_score: float
    lexical_sim_to_positive: float
    ast_sim_to_positive: float | None
    query_token_coverage: float
    rank_prior: float
    combined_score: float
    is_candidate_hidden_positive: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "query_id": self.query_id,
            "doc_id": self.doc_id,
            "rank": self.rank,
            "retrieval_score": round(self.retrieval_score, 6),
            "lexical_sim_to_positive": round(self.lexical_sim_to_positive, 6),
            "ast_sim_to_positive": (
                round(self.ast_sim_to_positive, 6) if self.ast_sim_to_positive is not None else None
            ),
            "query_token_coverage": round(self.query_token_coverage, 6),
            "rank_prior": round(self.rank_prior, 6),
            "combined_score": round(self.combined_score, 6),
            "is_candidate_hidden_positive": self.is_candidate_hidden_positive,
        }


def detect_hidden_positive_candidates(
    qrels: Qrels,
    run: Run,
    corpus: TextMap,
    queries: TextMap | None = None,
    *,
    k: int = 10,
    threshold: float = 0.45,
    positive_threshold: int = 1,
) -> list[CandidateScore]:
    """Prioritize top-k non-positive retrieved snippets as candidate hidden positives on CPU.

    Retrieved documents and positives missing from ``corpus`` are skipped. Queries without any
    letter or digit (e.g. ``#####``) are uninformative and never flagged, as in Appendix A.
    """
    if k <= 0:
        raise ValueError("k must be a positive integer")
    check_positive_threshold(positive_threshold)
    doc_tokens: dict[str, list[str]] = {
        did: code_aware_tokenize(code) for did, code in corpus.items()
    }
    df: Counter[str] = Counter()
    for toks in doc_tokens.values():
        for tok in set(toks):
            df[tok] += 1
    n_docs = max(len(doc_tokens), 1)
    oov_idf = math.log(n_docs + 1.0) + 1.0
    idf: dict[str, float] = {
        tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for tok, freq in df.items()
    }

    # Cache parsed AST n-grams per document to avoid repeated parsing
    ast_cache: dict[str, set[tuple[str, ...]] | None] = {}

    def get_ast_grams(did: str) -> set[tuple[str, ...]] | None:
        if did not in ast_cache:
            toks = _strip_docstrings_and_normalize_ast(corpus[did])
            ast_cache[did] = _ngrams(toks) if toks is not None else None
        return ast_cache[did]

    candidates: list[CandidateScore] = []
    for qid in sorted(run):
        rel_map = qrels.get(qid, {})
        pos_ids = [
            did for did, rel in rel_map.items() if rel >= positive_threshold and did in corpus
        ]
        query = queries.get(qid) if queries is not None else None
        has_query = query is not None
        q_tokens = code_aware_tokenize(query) if query is not None else []
        uninformative_query = query is not None and not any(ch.isalnum() for ch in query)

        for rank, (did, ret_score) in enumerate(dedup_top_k(run[qid], k), start=1):
            if rel_map.get(did, 0) >= positive_threshold:
                continue
            if did not in corpus:
                continue

            cand_tokens = doc_tokens[did]
            cand_grams = get_ast_grams(did)

            best_lex = 0.0
            best_ast: float | None = None
            for pid in pos_ids:
                lex = _tfidf_cosine(cand_tokens, doc_tokens[pid], idf, oov_idf)
                if lex > best_lex:
                    best_lex = lex
                ast_sim = _ast_jaccard_from_grams(cand_grams, get_ast_grams(pid))
                if ast_sim is not None and (best_ast is None or ast_sim > best_ast):
                    best_ast = ast_sim

            q_cov = _query_coverage(q_tokens, cand_tokens, idf, oov_idf)
            rank_prior = 1.0 / math.log2(rank + 1.0)

            # Uninformative queries (e.g., '#####') or zero content signal must never flag
            content_signal = best_lex + (best_ast or 0.0) + q_cov
            if uninformative_query or content_signal <= 0.0:
                combined = 0.0
            elif best_ast is not None and has_query:
                combined = 0.35 * rank_prior + 0.25 * best_lex + 0.15 * best_ast + 0.25 * q_cov
            elif best_ast is not None:
                combined = 0.40 * rank_prior + 0.35 * best_lex + 0.25 * best_ast
            elif has_query:
                combined = 0.40 * rank_prior + 0.30 * best_lex + 0.30 * q_cov
            else:
                combined = 0.50 * rank_prior + 0.50 * best_lex

            candidates.append(
                CandidateScore(
                    query_id=qid,
                    doc_id=did,
                    rank=rank,
                    retrieval_score=ret_score,
                    lexical_sim_to_positive=best_lex,
                    ast_sim_to_positive=best_ast,
                    query_token_coverage=q_cov,
                    rank_prior=rank_prior,
                    combined_score=combined,
                    is_candidate_hidden_positive=(
                        not uninformative_query and content_signal > 0.0 and combined >= threshold
                    ),
                )
            )

    candidates.sort(key=lambda c: (-c.combined_score, c.query_id, c.rank))
    return candidates
