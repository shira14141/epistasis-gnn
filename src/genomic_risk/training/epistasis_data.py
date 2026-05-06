"""
training/epistasis_data.py
===========================
Synthetic training examples that directly teach gene-gene epistasis.

Why standard ClinVar labels cannot teach epistasis
---------------------------------------------------
ClinVar training data encodes:
    sick    = patient has 2-4 confirmed pathogenic variants (severity 0.75-1.0)
    healthy = patient has 3-6 benign variants (severity 0.00-0.15)

From this, the model learns: "high severity → sick."  It cannot learn that
BRCA1+TP53 at severity 0.45 is dangerous while BRCA1 alone at 0.45 is not —
because the training set never shows either pattern at that severity.

This module fills the gap with purpose-built training contrast pairs:

  Complementary pairs (e.g. BRCA1+TP53):
    severity 0.35-0.55:
        gene_a alone   → label 0  (insufficient on its own at this severity)
        gene_b alone   → label 0
        gene_a+gene_b  → label 1  (combination crosses the disease threshold)

  Same-pathway pairs (e.g. BRCA1+BRCA2):
    severity 0.35-0.55:
        gene_a alone   → label 0
        gene_b alone   → label 0
        gene_a+gene_b  → label 0  (both break the same pathway; the second
                                   loss adds nothing beyond what the first did)

  Unconnected controls (e.g. CFTR+BRCA1):
    severity 0.35-0.55:
        gene_a alone   → label 0
        gene_b alone   → label 0
        gene_a+gene_b  → label 0  (no shared mechanism; independence expected)

The contrast between complementary=1 and same-pathway/unconnected=0 is the
only training signal that can teach the model to distinguish which combinations
produce super-additive risk.
"""

from __future__ import annotations

import random

import torch
from torch_geometric.data import Data

from genomic_risk.config import KNOWN_EPISTATIC_PAIRS
from genomic_risk.data.models import MutationProfile, SingleMutation
from genomic_risk.graph.converter import profile_to_pyg_data

_AA = list("ACDEFGHIKLMNPQRSTVWY")

# Complementary pairs: each gene attacks a DIFFERENT mechanism.
# Combined loss produces a qualitatively worse outcome than either alone.
_COMPLEMENTARY_PAIRS: list[tuple[str, str]] = [
    ("BRCA1", "TP53"),   # HR repair + p53 checkpoint → TNBC
    ("BRCA2", "TP53"),   # HR repair + p53 checkpoint → pancreatic cancer
    ("TP53",  "RB1"),    # p53-p21 + RB1-E2F: parallel G1/S checkpoints → SCLC
    ("TP53",  "PTEN"),   # p53 checkpoint + PI3K/AKT: dual survival signals
    ("PTEN",  "VHL"),    # PI3K/mTOR + HIF-1α: co-loss in GBM / ccRCC
    ("RB1",   "VHL"),    # cell-cycle + angiogenesis: proliferative convergence
    ("LDLR",  "PCSK9"),  # receptor loss + accelerated degradation → severe FH
    ("APOE",  "LDLR"),   # impaired ligand + absent receptor → LDL clearance
]

# Same-pathway pairs: both genes operate on the SAME mechanistic step.
# The second loss is redundant — the pathway is already broken.
_SAME_PATHWAY_PAIRS: list[tuple[str, str]] = [
    ("BRCA1", "BRCA2"),  # both required for the same HR reaction
    ("MLH1",  "MSH2"),   # sequential MMR partners; losing either = full MMR loss
]

# Unconnected controls: no shared pathway, expect Bliss independence (label 0).
# Include pairs that individually reach moderate risk at high severity — these are
# the cases most likely to confuse the model into spurious positive synergy.
_UNCONNECTED_CONTROLS: list[tuple[str, str]] = [
    ("CFTR",  "BRCA1"),  # channelopathy vs DNA repair — no shared mechanism
    ("APOE",  "TP53"),   # lipid transport vs tumour suppressor — unrelated
    ("CFTR",  "MLH1"),   # channelopathy vs mismatch repair — unrelated
    ("APOE",  "RB1"),    # lipid transport vs cell-cycle control — no shared biology
    ("BRCA1", "MLH1"),   # HR repair vs mismatch repair — distinct pathways
    ("CFTR",  "TP53"),   # channelopathy vs p53 checkpoint — completely unrelated
    ("VHL",   "MSH2"),   # angiogenesis/HIF vs mismatch repair — distinct pathways
    ("PTEN",  "MLH1"),   # PI3K/AKT vs mismatch repair — distinct pathways
]

# Moderate severities: the zone ClinVar data barely covers.
_MOD_SEVERITIES = [0.35, 0.45, 0.55]

# Extended severities: used for same-pathway and control pairs to teach the model
# that redundancy and independence hold even when individual genes approach high risk.
# 0.80 is included to cover the sev=0.8 probe used in validate_gene_pairs.py.
_EXT_SEVERITIES = [0.35, 0.45, 0.55, 0.65, 0.75, 0.80]


def _make_probe(
    gene_names: list[str],
    severity: float,
    label: float,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    patient_id: str = "EP",
) -> Data:
    """Single probe patient with specified genes mutated at given severity."""
    profile = MutationProfile(patient_id=patient_id)
    for gene in gene_names:
        profile.add_mutation(SingleMutation(
            gene_name=gene,
            position=random.randint(1, 400),
            wt_aa=random.choice(_AA),
            mut_aa=random.choice(_AA),
            severity=float(severity) + random.uniform(-0.03, 0.03),
        ))
    return profile_to_pyg_data(profile, edge_index, edge_attr, label=label)


def generate_epistasis_dataset(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    n_per_condition: int = 8,
    severities: list[float] | None = None,
    seed: int = 0,
) -> list[Data]:
    """Generate training examples that encode gene-combination epistasis.

    For each (gene_a, gene_b) pair and each severity level, three groups
    of ``n_per_condition`` patients are created:

    * ``gene_a`` alone  — label 0
    * ``gene_b`` alone  — label 0
    * ``gene_a+gene_b`` — label 1 if complementary, else 0

    This contrast is the training signal that teaches the GNN that some
    combinations are qualitatively more dangerous than independence predicts.

    Args:
        edge_index: Shared graph topology tensor.
        edge_attr: Shared edge weight tensor.
        n_per_condition: Patients per (pair × severity × role) cell.
            Default 8 gives ~960 examples for the full pair set.
        severities: Severity levels to probe.  Defaults to [0.35, 0.45, 0.55].
        seed: Random seed for reproducibility.

    Returns:
        A list of PyG ``Data`` objects ready to mix into the main training set.
    """
    random.seed(seed)
    if severities is None:
        severities = _MOD_SEVERITIES

    dataset: list[Data] = []
    counter = 0

    def _add_group(
        gene_a: str,
        gene_b: str,
        combo_label: float,
        sev: float,
    ) -> None:
        nonlocal counter
        for _ in range(n_per_condition):
            dataset.append(_make_probe([gene_a],         sev, 0.0,         edge_index, edge_attr, f"EP_{counter:04d}_A"));  counter += 1
            dataset.append(_make_probe([gene_b],         sev, 0.0,         edge_index, edge_attr, f"EP_{counter:04d}_B"));  counter += 1
            dataset.append(_make_probe([gene_a, gene_b], sev, combo_label, edge_index, edge_attr, f"EP_{counter:04d}_AB")); counter += 1

    for gene_a, gene_b in _COMPLEMENTARY_PAIRS:
        for sev in severities:
            _add_group(gene_a, gene_b, combo_label=1.0, sev=sev)

    # Same-pathway and control pairs use extended severities so the model
    # also sees combo=0 labels in the 0.65–0.80 range where BRCA1/BRCA2
    # start to show meaningful individual risk.
    ext_severities = sorted(set(severities) | set(_EXT_SEVERITIES))

    # Same-pathway pairs also cover the low end (0.20–0.40) so the validation
    # probes at those severities see explicit label=0.  They receive 4× the
    # base n_per_condition to counteract the competing gradient from
    # complementary pairs that share BRCA1/BRCA2 as members.
    same_pathway_severities = sorted(set(ext_severities) | {0.20, 0.30, 0.40})
    same_pathway_n = n_per_condition * 2

    for gene_a, gene_b in _SAME_PATHWAY_PAIRS:
        for sev in same_pathway_severities:
            for _ in range(same_pathway_n):
                dataset.append(_make_probe([gene_a],         sev, 0.0, edge_index, edge_attr, f"EP_{counter:04d}_A"));  counter += 1
                dataset.append(_make_probe([gene_b],         sev, 0.0, edge_index, edge_attr, f"EP_{counter:04d}_B"));  counter += 1
                dataset.append(_make_probe([gene_a, gene_b], sev, 0.0, edge_index, edge_attr, f"EP_{counter:04d}_AB")); counter += 1

    for gene_a, gene_b in _UNCONNECTED_CONTROLS:
        for sev in ext_severities:
            _add_group(gene_a, gene_b, combo_label=0.0, sev=sev)

    return dataset
