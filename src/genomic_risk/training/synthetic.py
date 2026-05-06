"""
training/synthetic.py
=====================
Biologically-realistic synthetic patient generator.

Biological realism upgrades (v2)
---------------------------------
In addition to the original features (incomplete penetrance, healthy carriers,
overlapping severity ranges, noise mutations), this version adds:

* **Gene co-occurrence correlations** — In real tumours, DNA-repair defects
  accumulate secondary mutations.  A sick patient who carries a BRCA1/2 mutation
  has a higher-than-random probability of also carrying a TP53 mutation, because
  BRCA1/2 loss impairs homologous recombination and allows TP53 to sustain
  secondary hits without being repaired.  Similarly, MLH1/MSH2 co-mutation is
  the mechanistic basis of Lynch syndrome.  These correlations mean the model
  must learn combinatorial patterns rather than individual gene signals.

* **Two-hit dosage simulation** — For classical tumour suppressors (following
  Knudson's hypothesis), sick patients have a chance of receiving a *second
  allele hit* on the same gene, represented as an additional mutation entry.
  This drives the zygosity feature (Feature 4) to 1.0, correctly encoding
  biallelic inactivation.

* **Pathway-coherent mutation assignment** — Secondary mutations in sick
  patients are drawn from the same biological pathway as the primary hit,
  not at random across all genes.  This encodes the real biology: tumours
  tend to accumulate multiple defects within a single pathway.
"""

from __future__ import annotations

import random

from genomic_risk.config import GENE_PANEL
from genomic_risk.data.models import MutationProfile, SingleMutation

_AMINO_ACIDS: list[str] = list("ACDEFGHIKLMNPQRSTVWY")

# Penetrance and carrier probabilities
_PENETRANCE_PROB = 0.65
_SECONDARY_PROB  = 0.25
_CARRIER_PROB    = 0.15

# Co-occurrence probability: if gene A is mutated in a sick patient,
# how likely is gene B to also carry a pathogenic mutation?
# Based on co-mutation frequencies in TCGA tumour databases.
_CO_OCCURRENCE: dict[str, list[tuple[str, float]]] = {
    "BRCA1": [("TP53", 0.45), ("PTEN", 0.20)],     # BRCA1-mutant breast cancer frequently co-mutates TP53
    "BRCA2": [("TP53", 0.40), ("RB1",  0.15)],     # BRCA2-mutant pancreatic cancer co-mutates TP53
    "TP53":  [("RB1",  0.25), ("PTEN", 0.20)],     # TP53 loss pairs with RB1 in small-cell lung cancer
    "MLH1":  [("MSH2", 0.30)],                      # Lynch syndrome: both MMR genes can be affected
    "MSH2":  [("MLH1", 0.30)],
    "LDLR":  [("PCSK9", 0.35)],                     # Severe FH: compound heterozygosity
    "PCSK9": [("LDLR",  0.35)],
    "PTEN":  [("TP53",  0.30)],                     # PTEN+TP53 co-deletion in glioblastoma
}

# Two-hit probability: given a tumour-suppressor mutation, probability of
# simulating a second-allele hit (biallelic inactivation).
_TWO_HIT_GENES = {"BRCA1", "BRCA2", "RB1", "VHL", "MLH1", "MSH2", "PTEN"}
_TWO_HIT_PROB  = 0.30   # 30 % of sick carriers have both alleles inactivated


def generate_synthetic_patient(
    patient_id: str,
    is_sick: bool,
) -> MutationProfile:
    """Generate a biologically-realistic synthetic patient profile.

    Sick patients:
    * 65 % chance of 1–2 mutations per high-risk gene (BRCA1, BRCA2, TP53)
      with severity [0.45, 1.0].
    * Gene co-occurrence: if a primary gene is mutated, correlated genes
      have an elevated chance of also being mutated (pathway coherence).
    * Two-hit simulation: for classical tumour suppressors, 30 % chance of
      a second allele hit (zygosity → 1.0), encoding biallelic inactivation.
    * 25 % chance of secondary pathway mutations (MLH1, MSH2, PTEN, RB1).

    Healthy patients:
    * 15 % chance of carrying a high-risk variant at lower severity [0.20, 0.65].
    * 25 % chance of benign variants in metabolic genes (APOE, PCSK9, etc.).

    All patients:
    * 0–2 universal background noise mutations (severity ≤ 0.25).

    Args:
        patient_id: Unique string identifier.
        is_sick: True for disease-positive patient.

    Returns:
        A MutationProfile with biologically structured mutations.
    """
    profile = MutationProfile(patient_id=patient_id)
    mutated_genes: set[str] = set()

    def _add(gene: str, severity_lo: float, severity_hi: float, n: int = 1) -> None:
        for _ in range(n):
            profile.add_mutation(
                SingleMutation(
                    gene_name=gene,
                    position=random.randint(1, 400),
                    wt_aa=random.choice(_AMINO_ACIDS),
                    mut_aa=random.choice(_AMINO_ACIDS),
                    severity=random.uniform(severity_lo, severity_hi),
                )
            )
        mutated_genes.add(gene)

    if is_sick:
        # ---- Primary high-risk mutations ----
        for gene in ("BRCA1", "BRCA2", "TP53"):
            if random.random() < _PENETRANCE_PROB:
                _add(gene, 0.45, 1.0, n=random.randint(1, 2))

                # Two-hit: simulate biallelic inactivation for tumour suppressors
                if gene in _TWO_HIT_GENES and random.random() < _TWO_HIT_PROB:
                    _add(gene, 0.60, 1.0, n=1)   # second allele hit

        # ---- Co-occurrence: pathway-coherent secondary mutations ----
        for primary_gene in list(mutated_genes):
            for co_gene, co_prob in _CO_OCCURRENCE.get(primary_gene, []):
                if co_gene not in mutated_genes and random.random() < co_prob:
                    _add(co_gene, 0.40, 0.90)

        # ---- Additional secondary mutations ----
        for gene in ("MLH1", "MSH2", "PTEN", "RB1"):
            if gene not in mutated_genes and random.random() < _SECONDARY_PROB:
                _add(gene, 0.40, 0.85)

    else:  # healthy
        for gene in ("BRCA1", "BRCA2", "TP53"):
            if random.random() < _CARRIER_PROB:
                _add(gene, 0.20, 0.65)   # carrier: lower severity, heterozygous only

        for gene in ("APOE", "PCSK9", "LDLR", "VHL", "CFTR"):
            if random.random() < _SECONDARY_PROB:
                _add(gene, 0.00, 0.50)

    # ---- Universal background noise ----
    for gene in random.sample(GENE_PANEL, k=random.randint(0, 2)):
        _add(gene, 0.00, 0.25)

    return profile
