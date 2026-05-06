"""
data/dna.py
===========
DNA sequence validation and translation utilities.

These functions form the upstream entry point of the pipeline: raw DNA
sequences enter here and exit as amino-acid (protein) strings that can be
compared against reference sequences via BLAST.

Biological terminology
----------------------
* **Codon**: a triplet of DNA bases (e.g. ``ATG``) that encodes one amino acid.
* **Start codon**: ``ATG`` — encodes methionine (M) and marks the beginning of
  a protein-coding region.
* **Stop codon**: ``TAA``, ``TAG``, or ``TGA`` — signals the end of translation.
* **Frameshift mutation**: a deletion or insertion that shifts the reading frame
  (i.e. the sequence length is no longer divisible by 3), disrupting every
  downstream codon.
* **Nonsense mutation**: a point substitution that creates a premature stop
  codon, truncating the protein.
"""

from __future__ import annotations

from Bio.Data import CodonTable

# Load the standard genetic code once at module import time.
# codon_map  : e.g. {'ATG': 'M', 'GCT': 'A', ...}
# stop_codons: {'TAA', 'TAG', 'TGA'}
_standard_table = CodonTable.unambiguous_dna_by_name["Standard"]
_CODON_MAP: dict[str, str] = _standard_table.forward_table
_STOP_CODONS: frozenset[str] = frozenset(_standard_table.stop_codons)
_VALID_BASES: frozenset[str] = frozenset("ACGT")


def _validate_sequence(dna: str) -> list[str]:
    """Run biological validity checks on a cleaned (uppercase, no spaces) DNA string.

    Checks:
    1. Length divisible by 3 (each codon = 3 bases).
    2. Only valid DNA bases (A, C, G, T).

    Args:
        dna: Cleaned DNA string.

    Returns:
        A list of issue strings.  An empty list means no issues were found.
    """
    issues: list[str] = []

    if len(dna) % 3 != 0:
        issues.append(
            f"Critical: length ({len(dna)}) is not divisible by 3 — likely a frameshift."
        )

    invalid = set(dna) - _VALID_BASES
    if invalid:
        issues.append(f"Error: invalid characters found: {sorted(invalid)}")

    return issues


def translate_and_validate_dna(
    dna_sequence: str,
) -> tuple[str, list[str]]:
    """Translate a raw DNA string to a protein sequence with biological validation.

    Processes the sequence codon by codon.  Translation halts at the first stop
    codon encountered; an incomplete terminal codon is silently skipped.

    Args:
        dna_sequence: Raw DNA string (any casing, spaces and leading/trailing
            whitespace are removed automatically).

    Returns:
        A tuple ``(protein_seq, issues)`` where:

        * ``protein_seq`` — the translated amino-acid sequence (e.g. ``'MGIVK'``).
          Unknown codons are represented as ``'X'``.
        * ``issues`` — list of error/warning strings.  Empty = valid input.

    Example:
        >>> protein, issues = translate_and_validate_dna("ATGGCCTAA")
        >>> protein
        'MA'
        >>> issues
        []
    """
    dna = dna_sequence.upper().replace(" ", "").strip()
    issues = _validate_sequence(dna)

    amino_acids: list[str] = []

    for i in range(0, len(dna), 3):
        codon = dna[i : i + 3]
        if len(codon) < 3:
            break  # incomplete terminal codon — skip silently

        if codon in _STOP_CODONS:
            if i < len(dna) - 3:
                issues.append(
                    f"Warning: early stop codon at position {i} — likely a nonsense mutation."
                )
            break

        aa = _CODON_MAP.get(codon)
        if aa is None:
            amino_acids.append("X")
            issues.append(f"Error: codon '{codon}' at position {i} could not be translated.")
        else:
            amino_acids.append(aa)

    return "".join(amino_acids), issues
