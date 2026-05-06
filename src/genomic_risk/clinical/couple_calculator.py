"""
clinical/couple_calculator.py
==============================
Estimate the disease risk of a couple's potential offspring via Monte Carlo
Mendelian simulation.

Biological model
----------------
Every human carries **two copies** of each autosomal gene (diploid).  During
reproduction, each parent transmits exactly **one** copy to the child via
meiotic segregation (Mendel's First Law).  The probability of transmitting a
mutant allele is proportional to the parent's *dosage* — how many of their two
copies are mutated:

    dosage 0 = both copies wild-type   → 0 % transmission probability
    dosage 1 = one copy mutated        → 50 % transmission probability (heterozygous)
    dosage 2 = both copies mutated     → 100 % transmission probability (homozygous)

A child's dosage for gene G is therefore:

    child_dosage(G) = allele_transmitted_from_parent_A + allele_transmitted_from_parent_B

where each allele transmission is an independent Bernoulli trial with
``p = parent_dosage / 2``.

Approach
--------
We run ``n_simulations`` independent Mendelian draws to sample the
*distribution* of possible child genotypes.  Each simulated child's profile is
scored by the trained GNN.  The result is a full probability distribution over
offspring disease risk, summarised by mean, standard deviation, and 90 %
confidence interval (5th–95th percentile).

This approach naturally handles:
* Autosomal dominant risk (one mutant copy sufficient)
* Autosomal recessive risk (requires two mutant copies — only likely if *both*
  parents are carriers)
* Complex polygenic risk (the GNN integrates multi-gene dosage)

Limitations
-----------
* X-linked inheritance is not modelled here (sex of the child is not tracked).
* Structural variants, copy-number variations, and mosaicism are out of scope.
* Penetrance is encoded implicitly in the GNN's training data, not in the
  Mendelian sampling itself.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch

from genomic_risk.config import GENE_PANEL, GENE_TO_IDX
from genomic_risk.data.models import MutationProfile, SingleMutation
from genomic_risk.graph.converter import profile_to_pyg_data
from genomic_risk.models.gnn import EpistasisGNN

logger = logging.getLogger(__name__)


@dataclass
class CoupleRiskResult:
    """Summary statistics from a Monte Carlo couple risk analysis.

    Attributes:
        mean_risk: Mean predicted disease probability across all simulated
            offspring.
        std_risk: Standard deviation of the risk distribution.
        p5: 5th percentile (optimistic scenario).
        p95: 95th percentile (pessimistic scenario).
        risk_distribution: Full array of per-simulation risk scores.
    """

    mean_risk: float
    std_risk: float
    p5: float
    p95: float
    risk_distribution: np.ndarray = field(repr=False)

    def __str__(self) -> str:
        return (
            f"Offspring Risk Assessment\n"
            f"  Mean:            {self.mean_risk * 100:.1f}%\n"
            f"  Std dev:        ±{self.std_risk * 100:.1f}%\n"
            f"  5th percentile:  {self.p5 * 100:.1f}%  (optimistic)\n"
            f"  95th percentile: {self.p95 * 100:.1f}%  (pessimistic)\n"
        )


def _extract_dosage_vector(profile: MutationProfile) -> np.ndarray:
    """Convert a :class:`~genomic_risk.data.models.MutationProfile` to a dosage vector.

    Dosage encodes how many mutant alleles the individual carries for each gene
    in the panel:

    * 0 → no mutations detected
    * 1 → heterozygous (one copy mutated)
    * 2 → homozygous mutant (both copies mutated — inferred from high severity)

    Severity ≥ 0.8 is treated as a second allele hit (homozygous proxy); lower
    severity counts as a single heterozygous allele.

    Args:
        profile: The parent's mutation profile.

    Returns:
        An int8 numpy array of shape ``(len(GENE_PANEL),)`` with values in
        {0, 1, 2}.
    """
    dosage = np.zeros(len(GENE_PANEL), dtype=np.int8)

    for mut in profile.mutations:
        if mut.gene_name not in GENE_TO_IDX:
            continue
        idx = GENE_TO_IDX[mut.gene_name]
        # High severity ≥ 0.8 counted as a second allele (homozygous proxy)
        if mut.severity >= 0.8:
            dosage[idx] = min(int(dosage[idx]) + 1, 2)
        else:
            # At least heterozygous
            dosage[idx] = max(int(dosage[idx]), 1)

    return dosage


def _mendelian_sample(
    dosage_a: np.ndarray,
    dosage_b: np.ndarray,
) -> np.ndarray:
    """Simulate one offspring's genotype via Mendelian segregation.

    Each gene's allele from each parent is transmitted with probability
    ``dosage / 2`` (since the parent has two copies and transmits one at
    random).

    Args:
        dosage_a: Dosage vector for Parent A.
        dosage_b: Dosage vector for Parent B.

    Returns:
        An int8 numpy array of shape ``(len(GENE_PANEL),)`` with values in
        {0, 1, 2} representing the child's dosage.
    """
    # Each binomial draw = did this parent transmit a mutant allele?
    allele_from_a = np.random.binomial(1, dosage_a / 2.0).astype(np.int8)
    allele_from_b = np.random.binomial(1, dosage_b / 2.0).astype(np.int8)
    return (allele_from_a + allele_from_b).astype(np.int8)


def _dosage_to_profile(dosage: np.ndarray, patient_id: str) -> MutationProfile:
    """Convert a dosage vector back to a :class:`~genomic_risk.data.models.MutationProfile`.

    Maps dosage values to severity:
    * dosage 1 (heterozygous) → severity 0.5
    * dosage 2 (homozygous)   → severity 1.0

    Args:
        dosage: Child dosage vector of shape ``(len(GENE_PANEL),)``.
        patient_id: ID to assign to the generated profile.

    Returns:
        A :class:`~genomic_risk.data.models.MutationProfile`.
    """
    profile = MutationProfile(patient_id=patient_id)
    for gene_idx, dose in enumerate(dosage):
        if dose > 0:
            profile.add_mutation(
                SingleMutation(
                    gene_name=GENE_PANEL[gene_idx],
                    position=0,
                    wt_aa="?",
                    mut_aa="?",
                    severity=float(dose) / 2.0,  # 1→0.5, 2→1.0
                )
            )
    return profile


def calculate_couple_risk(
    parent_a: MutationProfile,
    parent_b: MutationProfile,
    model: EpistasisGNN,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    n_simulations: int = 5_000,
) -> CoupleRiskResult:
    """Estimate offspring disease risk via Monte Carlo Mendelian simulation.

    Simulates ``n_simulations`` possible children by independently drawing
    one allele per gene from each parent.  Each simulated child's genotype is
    converted to a :class:`~genomic_risk.data.models.MutationProfile` and
    scored by the GNN.

    Args:
        parent_a: Mutation profile for Parent A.
        parent_b: Mutation profile for Parent B.
        model: A trained :class:`~genomic_risk.models.EpistasisGNN`.
        edge_index: Graph edge index (from
            :func:`~genomic_risk.graph.converter.networkx_to_pyg_template`).
        edge_attr: Graph edge attributes.
        n_simulations: Number of child genotypes to simulate (default 5 000).
            Increasing to 10 000 tightens the confidence interval without
            significantly increasing runtime.

    Returns:
        A :class:`CoupleRiskResult` with the full risk distribution and
        summary statistics.
    """
    dosage_a = _extract_dosage_vector(parent_a)
    dosage_b = _extract_dosage_vector(parent_b)

    risk_scores: list[float] = []
    model.eval()

    logger.info("Running %d offspring simulations…", n_simulations)

    with torch.no_grad():
        for sim_i in range(n_simulations):
            child_dosage = _mendelian_sample(dosage_a, dosage_b)
            child_profile = _dosage_to_profile(child_dosage, f"child_{sim_i}")
            child_data = profile_to_pyg_data(child_profile, edge_index, edge_attr)
            child_data.batch = torch.zeros(child_data.x.size(0), dtype=torch.long)

            risk_scores.append(model(child_data).item())

    scores = np.array(risk_scores, dtype=np.float32)

    return CoupleRiskResult(
        mean_risk=float(np.mean(scores)),
        std_risk=float(np.std(scores)),
        p5=float(np.percentile(scores, 5)),
        p95=float(np.percentile(scores, 95)),
        risk_distribution=scores,
    )
