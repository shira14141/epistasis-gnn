"""
pipeline.py
===========
End-to-end entry point: raw DNA coding sequences → disease risk + dangerous combinations.

This module bridges the DNA-level input (what a sequencing instrument produces)
to the GNN-level input (a MutationProfile graph).  The path is:

    DNA coding sequence (string)
        |
        v  translate_and_validate_dna()          [data/dna.py]
    Patient protein sequence
        |
        v  _find_amino_acid_differences()
    List of (position, ref_aa, patient_aa) differences
        |
        v  build into SingleMutation objects     [data/models.py]
    MutationProfile
        |
        v  profile_to_pyg_data()                 [graph/converter.py]
    PyG Data object
        |
        v  EpistasisGNN.forward()                [models/gnn.py]
    Risk probability + Bliss synergy analysis    [analysis/explainability.py]

Input contract
--------------
The caller provides one coding DNA sequence per gene — i.e. the messenger RNA
sequence (exons only, no introns) written in DNA notation (T not U), oriented
5'->3', starting from the first ATG of the open reading frame.  This is exactly
the sequence stored in NCBI RefSeq NM_* records.

Severity assignment for novel variants
---------------------------------------
Because the ClinVar severity lookup is keyed by (gene, chromosomal_position)
and the DNA pipeline works with protein-level positions, variants identified
here do not automatically hit the ClinVar table.  Novel variants are assigned
a severity of 0.55 — slightly above 0.5 (maximum uncertainty) to flag them
as candidates for follow-up, consistent with the "Uncertain_significance"
interpretation in clinical reporting.
"""

from __future__ import annotations

import itertools
import logging
from typing import Optional

import torch

from genomic_risk.analysis.explainability import _bliss_expected, _risk_for_genes
from genomic_risk.config import KNOWN_EPISTATIC_PAIRS
from genomic_risk.data.dna import translate_and_validate_dna
from genomic_risk.data.models import MutationProfile, SingleMutation
from genomic_risk.graph.converter import profile_to_pyg_data
from genomic_risk.models.gnn import EpistasisGNN

logger = logging.getLogger(__name__)

# Severity applied to variants not found in the ClinVar lookup.
# 0.55 is just above the 0.5 uncertainty midpoint — it flags the variant
# as potentially significant without overstating evidence.
_NOVEL_SEVERITY: float = 0.55


# ---------------------------------------------------------------------------
# Step 1 — protein-level comparison
# ---------------------------------------------------------------------------

def _find_amino_acid_differences(
    patient_protein: str,
    reference_protein: str,
) -> list[tuple[int, str, str]]:
    """Compare patient and reference protein sequences position by position.

    Returns:
        List of ``(1-based position, reference_aa, patient_aa)`` for every
        position where the sequences differ.  Positions with an unknown codon
        (``'X'`` in the translation) are skipped.

    Note:
        If the sequences have different lengths (i.e. the patient DNA contains
        an insertion or deletion), only the overlapping prefix is compared and
        a warning is logged.  Full indel support requires a pairwise aligner
        (e.g. Bio.Align.PairwiseAligner), which is left as a future extension.
    """
    differences: list[tuple[int, str, str]] = []

    if len(patient_protein) != len(reference_protein):
        logger.warning(
            "Sequence length mismatch: patient=%d aa, reference=%d aa. "
            "Only the overlapping region is compared — insertion/deletion "
            "variants beyond the shorter sequence are not captured.",
            len(patient_protein), len(reference_protein),
        )

    for i, (ref_aa, pat_aa) in enumerate(
        zip(reference_protein, patient_protein)
    ):
        if pat_aa == ref_aa:
            continue
        if pat_aa == "X":
            continue  # unknown codon — not a reliable variant call
        differences.append((i + 1, ref_aa, pat_aa))

    return differences


# ---------------------------------------------------------------------------
# Step 2 — DNA → SingleMutation list
# ---------------------------------------------------------------------------

def dna_to_mutations(
    gene_name: str,
    dna_sequence: str,
    reference_protein: str,
    novel_severity: float = _NOVEL_SEVERITY,
) -> tuple[list[SingleMutation], list[str]]:
    """Translate one gene's coding DNA and identify mutations vs the reference.

    Args:
        gene_name: HGNC gene symbol (e.g. ``'BRCA1'``).
        dna_sequence: Raw DNA coding sequence.  Any casing; spaces stripped.
        reference_protein: Wild-type protein sequence for this gene.
        novel_severity: Severity score assigned to each identified variant
            (default 0.55 — uncertain significance).

    Returns:
        ``(mutations, warnings)`` where ``mutations`` is a list of
        :class:`~genomic_risk.data.models.SingleMutation` objects and
        ``warnings`` is a list of biological warning strings (empty = clean).
    """
    patient_protein, translation_warnings = translate_and_validate_dna(dna_sequence)

    if not patient_protein:
        return [], translation_warnings + [
            f"{gene_name}: translation produced an empty protein — "
            "check that the sequence starts with ATG and contains a stop codon."
        ]

    differences = _find_amino_acid_differences(patient_protein, reference_protein)

    mutations: list[SingleMutation] = []
    for position, wt_aa, mut_aa in differences:
        mutations.append(
            SingleMutation(
                gene_name=gene_name,
                position=position,
                wt_aa=wt_aa,
                mut_aa=mut_aa,
                severity=novel_severity,
                in_clinvar=False,
                clinvar_significance="unknown",
            )
        )

    return mutations, translation_warnings


# ---------------------------------------------------------------------------
# Step 3 — build MutationProfile from multiple genes
# ---------------------------------------------------------------------------

def profile_from_dna(
    gene_dna_dict: dict[str, str],
    reference_sequences: dict[str, str],
    patient_id: str = "dna_patient",
    novel_severity: float = _NOVEL_SEVERITY,
) -> tuple[MutationProfile, dict[str, list[str]]]:
    """Build a :class:`~genomic_risk.data.models.MutationProfile` from raw DNA.

    Args:
        gene_dna_dict: ``{gene_name: dna_coding_sequence}`` for each gene
            whose sequence is available for this patient.
        reference_sequences: ``{gene_name: reference_protein}`` — the
            wild-type reference for each gene.
        patient_id: Identifier for the resulting profile.
        novel_severity: Severity assigned to all discovered variants.

    Returns:
        ``(profile, warnings_by_gene)`` where ``profile`` is the assembled
        :class:`~genomic_risk.data.models.MutationProfile` and
        ``warnings_by_gene`` is a ``{gene: [warning_strings]}`` dict.
    """
    profile = MutationProfile(patient_id=patient_id)
    warnings_by_gene: dict[str, list[str]] = {}

    for gene, dna in gene_dna_dict.items():
        ref_protein = reference_sequences.get(gene)
        if ref_protein is None:
            warnings_by_gene[gene] = [
                f"No reference sequence available for '{gene}' — gene skipped."
            ]
            logger.warning("Skipping %s: no reference sequence provided.", gene)
            continue

        mutations, warnings = dna_to_mutations(
            gene, dna, ref_protein, novel_severity
        )
        warnings_by_gene[gene] = warnings

        for mut in mutations:
            profile.add_mutation(mut)

    return profile, warnings_by_gene


# ---------------------------------------------------------------------------
# Step 4 — score + analyse combinations
# ---------------------------------------------------------------------------

def analyse_dna_patient(
    gene_dna_dict: dict[str, str],
    model: EpistasisGNN,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    reference_sequences: dict[str, str],
    patient_id: str = "dna_patient",
    synergy_severity: float = 0.3,
    top_k: int = 10,
    novel_severity: float = _NOVEL_SEVERITY,
) -> dict:
    """Full pipeline: DNA sequences to risk probability and dangerous combinations.

    Runs in three stages:

    1. **Mutation detection** — translate each gene's DNA, compare to the
       reference protein, collect amino-acid differences.

    2. **Patient scoring** — convert the assembled
       :class:`~genomic_risk.data.models.MutationProfile` to a PyG graph and
       pass it through the trained GNN to get a risk probability.

    3. **Combination analysis** — for every pair (and every triplet, if ≥3
       genes are mutated) among the patient's mutated genes, compute the Bliss
       synergy at ``synergy_severity``.  Pairs/triplets are ranked by synergy
       descending so the most dangerous combinations appear first.

    Args:
        gene_dna_dict: ``{gene_name: dna_coding_sequence}`` for this patient.
        model: Trained :class:`~genomic_risk.models.EpistasisGNN`.
        edge_index: Graph edge index tensor from the gene interaction graph.
        edge_attr: Graph edge attribute tensor.
        reference_sequences: ``{gene_name: reference_protein}`` lookup.
        patient_id: Identifier string for the generated profile.
        synergy_severity: Probe severity used in the Bliss analysis (default
            0.3 — the moderate zone where synergy is most informative).
        top_k: Maximum number of combinations to return per rank (pairs and
            triplets separately).
        novel_severity: Severity assigned to all novel variants from DNA.

    Returns:
        A dict with keys:

        ``patient_id``
            The patient identifier string.

        ``mutations``
            List of :class:`~genomic_risk.data.models.SingleMutation` objects
            found by comparing patient DNA to the reference.

        ``warnings``
            ``{gene: [warning_strings]}`` for translation or alignment issues.

        ``risk``
            Float in [0, 1] — predicted disease probability for this patient.

        ``pairwise``
            List of up to ``top_k`` tuples, each:
            ``(genes, combined_risk, [ind_risks], bliss_expected, synergy, is_known)``
            sorted by synergy descending.

        ``triplets``
            Same structure but for 3-gene combinations.  Empty list if fewer
            than 3 genes are mutated.
    """
    profile, warnings = profile_from_dna(
        gene_dna_dict,
        reference_sequences,
        patient_id=patient_id,
        novel_severity=novel_severity,
    )

    # ── Patient-level risk ────────────────────────────────────────────────
    data = profile_to_pyg_data(profile, edge_index, edge_attr)
    data.batch = torch.zeros(data.x.size(0), dtype=torch.long)

    model.eval()
    with torch.no_grad():
        risk: float = model(data).item()

    # ── Combination analysis among mutated genes ──────────────────────────
    mutated_genes = profile.get_genes_with_mutations()

    if not mutated_genes:
        return {
            "patient_id": patient_id,
            "mutations": [],
            "warnings": warnings,
            "risk": risk,
            "pairwise": [],
            "triplets": [],
        }

    # Cache individual risks at synergy_severity (avoids redundant GNN calls)
    ind_cache: dict[str, float] = {
        g: _risk_for_genes(model, [g], edge_index, edge_attr, synergy_severity)
        for g in mutated_genes
    }

    # Pairwise Bliss synergy
    pairwise: list[tuple] = []
    for g1, g2 in itertools.combinations(mutated_genes, 2):
        combined = _risk_for_genes(
            model, [g1, g2], edge_index, edge_attr, synergy_severity
        )
        expected = _bliss_expected([ind_cache[g1], ind_cache[g2]])
        synergy = combined - expected
        is_known = frozenset({g1, g2}) in KNOWN_EPISTATIC_PAIRS
        pairwise.append(((g1, g2), combined, [ind_cache[g1], ind_cache[g2]], expected, synergy, is_known))

    pairwise.sort(key=lambda r: r[4], reverse=True)

    # Triplet Bliss synergy
    triplets: list[tuple] = []
    for g1, g2, g3 in itertools.combinations(mutated_genes, 3):
        combined = _risk_for_genes(
            model, [g1, g2, g3], edge_index, edge_attr, synergy_severity
        )
        expected = _bliss_expected([ind_cache[g1], ind_cache[g2], ind_cache[g3]])
        synergy = combined - expected
        triplets.append(((g1, g2, g3), combined, [ind_cache[g1], ind_cache[g2], ind_cache[g3]], expected, synergy))

    triplets.sort(key=lambda r: r[4], reverse=True)

    return {
        "patient_id": patient_id,
        "mutations": profile.mutations,
        "warnings": warnings,
        "risk": risk,
        "pairwise": pairwise[:top_k],
        "triplets": triplets[:top_k],
    }
