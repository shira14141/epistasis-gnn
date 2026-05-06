"""analysis sub-package: post-hoc interpretability for a trained EpistasisGNN."""

from genomic_risk.analysis.explainability import (
    get_attention_weights,
    mutation_importance,
    pathway_importance,
    find_dangerous_combinations,
)

__all__ = [
    "mutation_importance",
    "pathway_importance",
    "find_dangerous_combinations",
    "get_attention_weights",
]
