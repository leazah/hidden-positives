"""Hidden Positives: audit and evaluation toolkit for code retrieval benchmarks."""

from hidden_positives.audit import (
    AuditSummary,
    InterJudgeAgreement,
    audit_judgments,
    cohen_kappa,
    consensus_judgments,
    format_judge_prompt,
)
from hidden_positives.detector import (
    CandidateScore,
    ast_structural_similarity,
    code_aware_tokenize,
    detect_hidden_positive_candidates,
)
from hidden_positives.metrics import (
    ComparisonReport,
    MetricsResult,
    RankShiftReport,
    analyze_rank_shift,
    compare_label_sets,
    compute_metrics,
    kendall_tau_b,
    spearman_rho,
)

__version__ = "0.1.0"

__all__ = [
    "AuditSummary",
    "CandidateScore",
    "ComparisonReport",
    "InterJudgeAgreement",
    "MetricsResult",
    "RankShiftReport",
    "__version__",
    "analyze_rank_shift",
    "ast_structural_similarity",
    "audit_judgments",
    "code_aware_tokenize",
    "cohen_kappa",
    "compare_label_sets",
    "compute_metrics",
    "consensus_judgments",
    "detect_hidden_positive_candidates",
    "format_judge_prompt",
    "kendall_tau_b",
    "spearman_rho",
]
