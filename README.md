# hidden-positives

A lightweight, zero-dependency, CPU-native Python toolkit and CLI for auditing **hidden positives** (unlabeled relevant code snippets) and evaluating model ranking stability in code retrieval benchmarks.

Inspired by and implementing the evaluation and audit methodology of:

> **Hidden Positives: Why Code Retrieval Benchmarks Underestimate Model Quality**  
> Maria Ivanova, Vitaly Kadulin, Dmitrii Babaev — *NeurIPS 2026 (Evaluations & Datasets Track)*  
> Paper: [arXiv:2612.33656](https://arxiv.org/abs/2612.33656) · [Hugging Face Papers](https://huggingface.co/papers/2612.33656)

## Why this tool exists

Many code retrieval benchmarks (CoSQA, CSN-Orig, CSN-Adv) pair each natural-language query with a single ground-truth snippet, and those that allow several positives (CoSQA+, CSN-Query) are still incompletely labelled. In their audit of **11,861** sampled query-code pairs across six benchmarks (these five and RepoQA), Ivanova et al. (2026) found that **58.9% to 92.6%** (84.6% overall) of candidates judged relevant by GPT-5.4 were absent from the original positive labels — and manual review confirmed **93.1%** (1,437 / 1,543) of those unlabeled positives as genuinely relevant.

While the authors' official repository (`GigaCode-AI/MegaCode-Embeddings`) focuses on large-scale 8×H100 distributed training and GPU inference, **`hidden-positives`** provides a portable, MIT-licensed, pure-Python CLI to:

1. **Audit label completeness** (Tables 1, 2 and 7, the judge columns of Table 3, and the agreement and consensus figures of Section 2 of `arXiv:2612.33656`): compute original-vs-judge confusion matrices, hidden-positive share among judge positives, original-label retention, inter-judge agreement (**Cohen's $\kappa$**), positive consensus, and the share of one judge's hidden positives confirmed by the other. The test suite reproduces Tables 1 and 7, the overall Qwen3-32B figure of Table 3, and the agreement and consensus figures from the published counts.
2. **Detect hidden-positive candidates on CPU**: rank top-$k$ unlabeled retrieved snippets using **code-aware tokenization** (`camelCase`/`PascalCase`/`snake_case` splitting), **Python AST structural similarity** (Jaccard over 3-grams of the pre-order AST token sequence, with variable names collapsed to one placeholder), **IDF-weighted query coverage**, and a **retrieval rank prior** (the largest weight) — with zero GPU or API keys required. The weights are this package's own heuristic, not from the paper.
3. **Export unified LLM-judge prompts**: export every top-$k$ retrieved pair (original positives included, as the unified protocol re-annotates them too) with the Appendix A prompt of `arXiv:2612.33656`, for batch annotation with any external judge. The paper prints only examples 1 and 8 of its few-shot prompt, so examples 2–7 are missing here as well.
4. **Measure metric & ranking distortion**: compute **MRR@k**, **nDCG@k** (binary and graded 0–3), **Recall@k**, and **MAP@k** under original vs adjusted labels (`unified` or `union` mode), paired **bootstrap 95% confidence intervals** for the MRR and nDCG deltas, and cross-model ranking correlation (**Kendall's $\tau_b$** and **Spearman's $\rho$**). The paper reports MRR@10 and nDCG@10; the other statistics are additions of this package.

## Installation

Requires Python 3.10+ (zero third-party runtime dependencies).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

For development (tests & linting):

```bash
pip install -e '.[dev]'
pytest
ruff check src tests
```

## Quickstart

### 1. Run the built-in synthetic CPU demo

Runs a self-contained **synthetic** 10-query / 30-snippet Python benchmark (clearly distinct from the paper's official data) showing how single-label qrels penalize a model that retrieves valid alternative implementations, and how auditing hidden positives moves that model from last to first place. The three runs are simulated, so the detector precision shown is illustrative only:

```bash
hidden-positives demo
hidden-positives demo --json
```

### 2. Audit original qrels against external judge labels (TREC or JSONL)

```bash
# Single judge audit (Table 1 metrics)
hidden-positives audit --qrels original.qrels --judge gpt_judge.jsonl

# Dual judge audit + Cohen's kappa + positive consensus + confirmation rate (Tables 2-3 metrics)
hidden-positives audit \
  --qrels original.qrels \
  --judge judge_a.jsonl \
  --judge2 judge_b.jsonl
```

Only judged pairs are audited; judged pairs missing from `--qrels` count as original label 0. Any label of 1 or more is positive. A statistic that is undefined for the sample (for example retention when no original positive was judged) is printed as `n/a`, and is `null` in JSON.

### 3. Detect hidden-positive candidates on CPU & export LLM-judge prompts

```bash
hidden-positives audit \
  --qrels original.qrels \
  --run model.trec \
  --corpus corpus.jsonl \
  --queries queries.jsonl \
  --k 10 \
  --threshold 0.45 \
  --export-candidates candidates.jsonl \
  --export-prompts judge_batch.jsonl
```

`--threshold` only sets the flag of each candidate; it does not filter the exports. Documents missing from `--corpus` are skipped. Queries missing from `--queries` are left out of the prompt export, but their candidates are still scored, without the coverage signal, so those scores are not comparable with the others. Missing texts are counted in the JSON output and reported on stderr.

The unified protocol judges the top-$k$ of **every** compared model: run this export once per run, judge all exported pairs, and merge the labels into one file before the next step.

### 4. Compare model metrics & rank shifts (original vs adjusted labels)

```bash
hidden-positives metrics \
  --qrels original.qrels \
  --adjusted unified_judge.jsonl \
  --run bm25=runs/bm25.trec \
  --run dense-small=runs/small.trec \
  --run dense-ft=runs/ft.trec \
  --k 10 \
  --mode unified \
  --primary-metric mrr
```

Supported `--mode` options:
- `unified` (default): evaluates directly on `--adjusted` labels, matching the unified LLM-judged protocol in Section 4 of `arXiv:2612.33656`.
- `union`: evaluates on `max(original, adjusted)`, useful when only auditing unlabeled (`orig == 0`) candidates while preserving original positives. Do not mix graded and binary scales in this mode.

How the numbers are computed:

- **Judgment coverage**: retrieved pairs without a label count as non-relevant, which penalizes models whose top-$k$ was not judged. `judged@k` reports the judged share per model (in `union` mode original positives count as judged), and stderr gives the number of unjudged pairs.
- **Queries**: `unified` averages over the queries present in both files, `union` over all queries in `--qrels`. Excluded queries are reported on stderr. Queries without any positive, or missing from a run, score 0, so keep all-negative queries in the judgment file.
- **nDCG@k** uses the gain $2^{rel}-1$ with a $\log_2(rank+1)$ discount; **MAP@k** divides by $\min(\#positives, k)$.
- nDCG, Recall and MAP are normalized by all positives in the supplied labels, so they change when more runs are pooled and judged. MRR@k only depends on the labels of the retrieved top-$k$. The paper does not state the ideal ranking behind its nDCG@10, so do not expect nDCG values comparable with its Table 12.
- **Confidence intervals** are percentile intervals over 1,000 resamples of the queries (`--bootstrap`); they are unreliable for very few queries and have zero width for a single one.
- $\tau_b$ and $\rho$ are `null` in JSON with fewer than two models or when all models tie under either label set. The text output prints `n/a` for ties and omits the line for a single model.

### 5. Format a single Appendix A judge prompt

```bash
hidden-positives prompt --query 'sort dict keys as json' --code-file snippet.py
```

## Supported File Formats

Files ending in `.jsonl`, `.ndjson` or `.json` are read as JSON Lines (one object per line), any other extension as TREC. Files must be UTF-8. Malformed lines are reported as `file:line` with exit code 1, and empty files are rejected.

- **TREC qrels**: `qid iter docid rel` (exactly 4 whitespace-separated columns; lines starting with `#` are comments)
- **TREC runs**: `qid Q0 docid rank score tag` (6 whitespace-separated columns). Documents are ranked by score, ties by ascending `docid`; the rank column is ignored.
- **JSONL qrels / judgments**: `{"query_id": "q1", "doc_id": "d1", "relevance": 1}` (also accepts `qid`, `code_id`, `docid`, `label`, `yes`/`no`). If a record has several label fields (`relevance`, `label`, `rel`, `judge_label`), the first one is used, and a contradicting one is an error.
- **JSONL runs**: `{"query_id": "q1", "doc_id": "d1", "score": 0.92}` or `{"query_id": "q1", "results": [{"doc_id": "d1", "score": 0.92}]}`. Without `score`, results are ordered by `rank`, then by position in the file.
- **JSONL corpus / queries**: `{"doc_id": "d1", "code": "def ..."}` and `{"query_id": "q1", "query": "..."}`

Each (query, document) pair needs a single label: conflicting duplicates are rejected, so aggregate multiple annotations first. For the CSN-Query audit, the paper labels a pair 1 only if all its annotations are non-zero.

## Python API

```python
from hidden_positives import (
    audit_judgments,
    cohen_kappa,
    compare_label_sets,
    detect_hidden_positive_candidates,
    kendall_tau_b,
    spearman_rho,
)
```

## Development & AI Disclosure

Developed and reviewed with assistance from Claude Opus 5.6 (high effort) and Grok. All code, tests, and documentation were verified locally.

## License

MIT License — see [`LICENSE`](LICENSE).
