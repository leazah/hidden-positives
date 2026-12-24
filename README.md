# hidden-positives

A lightweight, zero-dependency, CPU-native Python toolkit and CLI for auditing **hidden positives** (unlabeled relevant code snippets) and evaluating model ranking stability in code retrieval benchmarks.

Inspired by and implementing the evaluation and audit methodology of:

> **Hidden Positives: Why Code Retrieval Benchmarks Underestimate Model Quality**  
> Maria Ivanova, Vitaly Kadulin, Dmitrii Babaev — *NeurIPS 2026 (Evaluations & Datasets Track)*  
> Paper: [arXiv:2612.33656](https://arxiv.org/abs/2612.33656) · [Hugging Face Papers](https://huggingface.co/papers/2612.33656)

## Why this tool exists

Standard code retrieval benchmarks (CoSQA, CoSQA+, CSN-Orig, CSN-Adv, CSN-Query, RepoQA) typically pair each natural-language query with a single ground-truth snippet. In their audit of **11,861** sampled query-code pairs across those six benchmarks, Ivanova et al. (2026) found that **58.9% to 92.6%** (84.6% overall) of candidates judged relevant by GPT-5.4 were absent from the original positive labels — and manual review confirmed **93.1%** (1,437 / 1,543) of those unlabeled positives as genuinely relevant.

While the authors' official repository (`GigaCode-AI/MegaCode-Embeddings`) focuses on large-scale 8×H100 distributed training and GPU inference, **`hidden-positives`** provides a portable, MIT-licensed, pure-Python CLI to:

1. **Audit label completeness** (Tables 1–3 of `arXiv:2612.33656`): compute original-vs-judge confusion matrices, hidden-positive share among judge positives, original-label retention, inter-judge agreement (**Cohen's $\kappa$**), and multi-judge positive consensus.
2. **Detect hidden-positive candidates on CPU**: rank top-$k$ unlabeled retrieved snippets using **code-aware tokenization** (`camelCase`/`PascalCase`/`snake_case` splitting), **Python AST structural normalization** (alpha-renamed subtree 3-gram Jaccard), and **IDF-weighted query coverage** — with zero GPU or API keys required.
3. **Export unified LLM-judge prompts**: export top-$k$ unlabeled candidates formatted with the exact Appendix A prompt structure of `arXiv:2612.33656` for batch annotation with any external judge.
4. **Measure metric & ranking distortion**: compute **MRR@k**, **nDCG@k** (binary and graded 0–3), **Recall@k**, and **MAP@k** under original vs adjusted labels (`unified` or `union` mode), paired **bootstrap 95% confidence intervals**, and cross-model ranking correlation (**Kendall's $\tau_b$** and **Spearman's $\rho$**).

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

Runs a self-contained **synthetic** 10-query / 30-snippet Python benchmark (clearly distinct from the paper's official data) showing how single-label qrels penalize a model that retrieves valid alternative implementations, and how auditing hidden positives reverses the ranking:

```bash
hidden-positives demo
hidden-positives demo --json
```

### 2. Audit original qrels against external judge labels (TREC or JSONL)

```bash
# Single judge audit (Table 1 metrics)
hidden-positives audit --qrels original.qrels --judge gpt_judge.jsonl

# Dual judge audit + Cohen's kappa + positive consensus (Tables 2-3 metrics)
hidden-positives audit \
  --qrels original.qrels \
  --judge judge_a.jsonl \
  --judge2 judge_b.jsonl
```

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
- `union`: evaluates on `max(original, adjusted)`, useful when only auditing unlabeled (`orig == 0`) candidates while preserving original positives.

### 5. Format a single Appendix A judge prompt

```bash
hidden-positives prompt --query 'sort dict keys as json' --code-file snippet.py
```

## Supported File Formats

- **TREC qrels**: `qid iter docid rel` (4 whitespace-separated columns)
- **TREC runs**: `qid Q0 docid rank score tag` (6 whitespace-separated columns)
- **JSONL qrels / judgments**: `{"query_id": "q1", "doc_id": "d1", "relevance": 1}` (also accepts `qid`, `code_id`, `label`, `yes`/`no`)
- **JSONL runs**: `{"query_id": "q1", "doc_id": "d1", "score": 0.92}` or `{"query_id": "q1", "results": [{"doc_id": "d1", "score": 0.92}]}`
- **JSONL corpus / queries**: `{"doc_id": "d1", "code": "def ..."}` and `{"query_id": "q1", "query": "..."}`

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
