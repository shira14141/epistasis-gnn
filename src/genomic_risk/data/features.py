"""
data/features.py
================
Convert a MutationProfile into a fixed-size numerical feature matrix
suitable for input to the GNN.

Feature matrix shape: (len(GENE_PANEL), N_FEATURES_PER_GENE) = (12, 5)

Each row = one gene.  Each column = one feature:

=====  =============================================  ===========
Index  Description                                    Range
=====  =============================================  ===========
  0    Binary: gene carries at least one mutation     {0, 1}
  1    Mean severity across all mutations             [0, 1]
  2    Mutation count (normalised)                    [0, 1]
  3    Severity of the single worst mutation          [0, 1]
  4    Zygosity proxy: min(count, 2) / 2              {0, 0.5, 1}
       0   = wildtype
       0.5 = heterozygous (one allele hit)
       1.0 = compound het / homozygous (two+ hits)
=====  =============================================  ===========

Feature 4 encodes Knudson's two-hit hypothesis: tumour suppressors require
BOTH alleles to be inactivated for cancer to develop.  A patient who carries
one BRCA1 mutation (zygosity=0.5) is a carrier; a patient with two mutations
(zygosity=1.0) has effectively lost both copies — a qualitatively different
and much higher-risk state.

ClinVar enrichment
------------------
Pass a ``severity_lookup`` dict to replace stored scores with real ClinVar
evidence.  Novel variants (not in ClinVar) are pulled toward 0.4 (maximum
epistemic uncertainty) via a 60/40 blend.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np

from genomic_risk.config import (
    GENE_PANEL,
    GENE_TO_IDX,
    MAX_MUTATIONS_PER_GENE,
    N_FEATURES_PER_GENE,
)
from genomic_risk.data.models import MutationProfile


def profile_to_feature_matrix(
    profile: MutationProfile,
    severity_lookup: Optional[dict[tuple[str, int], float]] = None,
) -> np.ndarray:
    """Convert a MutationProfile into a (genes × features) numpy array.

    Args:
        profile: The patient's mutation profile.
        severity_lookup: Optional ``(gene_name, position) → severity`` mapping
            built from ClinVar.  When ``None`` the severity stored in each
            SingleMutation is used directly.

    Returns:
        A float32 numpy array of shape ``(len(GENE_PANEL), N_FEATURES_PER_GENE)``.
        Genes with no mutations get an all-zero row.
    """
    n_genes = len(GENE_PANEL)
    feature_matrix = np.zeros((n_genes, N_FEATURES_PER_GENE), dtype=np.float32)

    mutations_by_gene: dict[str, list] = defaultdict(list)
    for mut in profile.mutations:
        if mut.gene_name in GENE_TO_IDX:
            mutations_by_gene[mut.gene_name].append(mut)

    for gene_name, gene_mutations in mutations_by_gene.items():
        idx = GENE_TO_IDX[gene_name]
        severities: list[float] = []

        for mut in gene_mutations:
            if severity_lookup is not None:
                clinvar_score = severity_lookup.get((gene_name, mut.position))
                if clinvar_score is not None:
                    severities.append(clinvar_score)
                else:
                    # Novel variant: pull toward 0.4 (maximum uncertainty)
                    severities.append(0.6 * mut.severity + 0.4 * 0.4)
            else:
                severities.append(mut.severity)

        if severities:
            n_muts = len(gene_mutations)
            feature_matrix[idx, 0] = 1.0                                                  # has mutation
            feature_matrix[idx, 1] = float(np.mean(severities))                           # avg severity
            feature_matrix[idx, 2] = min(n_muts / MAX_MUTATIONS_PER_GENE, 1.0)            # normalised count
            feature_matrix[idx, 3] = float(max(severities))                               # worst severity
            feature_matrix[idx, 4] = min(n_muts, 2) / 2.0                                 # zygosity proxy

    return feature_matrix
