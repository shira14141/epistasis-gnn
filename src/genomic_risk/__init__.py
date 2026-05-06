"""
genomic_risk
============
Combinatorial disease-risk prediction from genomic mutations.

Pipeline overview
-----------------
1. data.models      — SingleMutation / MutationProfile data structures
2. data.features    — convert a profile into a numerical feature matrix
3. data.clinvar     — download, parse, and score real NIH ClinVar variants
4. graph.builder    — build the gene-interaction NetworkX graph
5. graph.converter  — convert graph + profile into PyTorch Geometric Data objects
6. models.gnn       — EpistasisGNN (Graph Attention Network)
7. training.synthetic — generate biologically-realistic synthetic patients
8. training.trainer — training loop with early stopping
9. analysis.explainability — gene importance, pairwise synergy, attention weights
10. clinical.couple_calculator — Monte Carlo offspring disease-risk estimation
"""

from genomic_risk.config import GENE_PANEL, GENE_TO_IDX, N_FEATURES_PER_GENE

__all__ = ["GENE_PANEL", "GENE_TO_IDX", "N_FEATURES_PER_GENE"]
