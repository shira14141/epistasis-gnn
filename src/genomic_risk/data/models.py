"""
data/models.py
==============
Core data structures that flow through the entire pipeline.

Biological context
------------------
A *mutation* in this project is a point substitution at the amino-acid level
(missense) or a chromosomal-position variant from ClinVar.  Each mutation is
described by:
  - which gene it resides in
  - its position within that gene
  - the wild-type vs mutant amino acid (or 'N/A' for nucleotide variants)
  - a severity score [0, 1] derived either synthetically or from ClinVar

A *patient profile* aggregates all detected mutations across all genes for
one individual.  The profile is the primary object consumed by the feature
engineering and GNN modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SingleMutation:
    """One point mutation in one gene.

    Args:
        gene_name: HGNC gene symbol, e.g. ``'BRCA1'``.
        position: 1-based position within the protein (amino-acid coordinate)
            or chromosomal position (VCF coordinate) when sourced from ClinVar.
        wt_aa: Wild-type amino acid (single letter) or ``'N/A'`` for nucleotide
            variants.
        mut_aa: Mutant amino acid (single letter) or ``'N/A'`` for nucleotide
            variants.
        severity: Pathogenicity score in [0.0, 1.0].  0 = benign, 1 = highly
            pathogenic.  Set from ClinVar evidence when available; otherwise
            derived synthetically.
        in_clinvar: Whether this variant was looked up in the ClinVar database.
        clinvar_significance: The raw ClinVar ClinicalSignificance string, e.g.
            ``'Pathogenic'``, ``'Likely_benign'``.  ``'unknown'`` if not in
            ClinVar.

    Raises:
        ValueError: If ``severity`` is outside [0, 1], ``position`` is not
            positive, or ``wt_aa`` / ``mut_aa`` are not exactly one character
            (unless they are the sentinel ``'N/A'``).
    """

    gene_name: str
    position: int
    wt_aa: str
    mut_aa: str
    severity: float = 0.5
    in_clinvar: bool = False
    clinvar_significance: str = "unknown"

    def __post_init__(self) -> None:
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError(
                f"severity must be in [0.0, 1.0], got {self.severity}"
            )
        if self.position < 0:
            raise ValueError(
                f"position must be non-negative, got {self.position}"
            )
        if self.wt_aa != "N/A" and len(self.wt_aa) != 1:
            raise ValueError(
                f"wt_aa must be a single character or 'N/A', got '{self.wt_aa}'"
            )
        if self.mut_aa != "N/A" and len(self.mut_aa) != 1:
            raise ValueError(
                f"mut_aa must be a single character or 'N/A', got '{self.mut_aa}'"
            )

    def __str__(self) -> str:
        change = (
            f"{self.wt_aa}{self.position}{self.mut_aa}"
            if self.wt_aa != "N/A"
            else f"pos={self.position}"
        )
        source = "ClinVar" if self.in_clinvar else "novel"
        return (
            f"{self.gene_name}:{change}  sev={self.severity:.3f}  [{source}]"
        )


@dataclass
class MutationProfile:
    """All detected mutations for one patient across all genes.

    This is the primary object that flows through the full pipeline:
    ``MutationProfile → feature_matrix → PyG Data → GNN → risk_score``

    Args:
        patient_id: Unique identifier string for the patient.
        mutations: List of :class:`SingleMutation` objects.  Do not modify
            this list directly; use :meth:`add_mutation` instead.
    """

    patient_id: str
    mutations: list[SingleMutation] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Mutation management
    # ------------------------------------------------------------------

    def add_mutation(self, mutation: SingleMutation) -> None:
        """Append one :class:`SingleMutation` to this profile.

        Args:
            mutation: The mutation to add.
        """
        self.mutations.append(mutation)

    def mutation_count(self) -> int:
        """Return the total number of mutations in the profile."""
        return len(self.mutations)

    def get_genes_with_mutations(self) -> list[str]:
        """Return a sorted list of unique gene names that carry mutations."""
        return sorted({m.gene_name for m in self.mutations})

    # ------------------------------------------------------------------
    # Quality metrics
    # ------------------------------------------------------------------

    def clinvar_coverage(self) -> float:
        """Fraction of mutations backed by ClinVar evidence.

        Returns:
            A float in [0, 1].  Returns 0.0 if the profile has no mutations.
        """
        if not self.mutations:
            return 0.0
        return sum(1 for m in self.mutations if m.in_clinvar) / len(self.mutations)

    def mean_severity(self) -> float:
        """Mean severity across all mutations.  Returns 0.0 for empty profiles."""
        if not self.mutations:
            return 0.0
        return sum(m.severity for m in self.mutations) / len(self.mutations)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def summary(self) -> None:
        """Print a human-readable summary of this mutation profile."""
        coverage_pct = self.clinvar_coverage() * 100
        print(f"\nMutation Profile: {self.patient_id}")
        print(
            f"  Total mutations: {self.mutation_count()} | "
            f"ClinVar coverage: {coverage_pct:.0f}%"
        )
        if not self.mutations:
            print("  (no mutations)")
            return
        for m in self.mutations:
            source_tag = "ClinVar" if m.in_clinvar else "Novel  "
            print(
                f"  {m.gene_name:8s}  pos {m.position:8}  "
                f"sev={m.severity:.3f}  [{source_tag}] {m.clinvar_significance}"
            )


# ---------------------------------------------------------------------------
# Bridge: BLAST alignment → MutationProfile
# ---------------------------------------------------------------------------

def blast_result_to_mutations(
    gene_name: str,
    query_seq: str,
    sbjct_seq: str,
    start_pos: int,
) -> list[SingleMutation]:
    """Convert a pairwise BLAST alignment into a list of :class:`SingleMutation`.

    Compares a patient protein sequence (``query_seq``) to the wild-type
    reference (``sbjct_seq``).  Every position where the two differ — and
    neither character is a gap (``'-'``) — becomes a :class:`SingleMutation`
    with ``severity=0.5`` (unknown; should be updated via ClinVar lookup).

    Args:
        gene_name: HGNC symbol of the gene being aligned.
        query_seq: Patient protein sequence from ``hsp.query`` (BLAST output).
        sbjct_seq: Wild-type reference sequence from ``hsp.sbjct`` (BLAST output).
        start_pos: Alignment start position in the reference (``hsp.sbjct_start``).

    Returns:
        A list of :class:`SingleMutation` objects, one per mismatched position.

    Raises:
        ValueError: If ``query_seq`` and ``sbjct_seq`` have different lengths.
    """
    if len(query_seq) != len(sbjct_seq):
        raise ValueError(
            f"Alignment sequences must have equal length: "
            f"{len(query_seq)} vs {len(sbjct_seq)}"
        )

    mutations: list[SingleMutation] = []
    for i, (q_char, d_char) in enumerate(zip(query_seq, sbjct_seq)):
        if q_char != d_char and "-" not in (q_char, d_char):
            mutations.append(
                SingleMutation(
                    gene_name=gene_name,
                    position=start_pos + i,
                    wt_aa=d_char,
                    mut_aa=q_char,
                    severity=0.5,  # placeholder; enrich via ClinVar lookup
                )
            )
    return mutations
