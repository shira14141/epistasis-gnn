"""
scripts/test_dna_input.py
==========================
Demonstrate the DNA-sequence entry point for the EpistasisGNN.

Two synthetic test patients are constructed from raw DNA coding sequences.
Each patient's DNA is translated, compared to its reference protein, mutations
are identified, and the trained model scores the patient and ranks dangerous
gene combinations by Bliss synergy.

Test patients
-------------
Patient A (HIGH-RISK):  BRCA1 p.E10K  +  TP53 p.P8R  +  PTEN p.V9E
  Three mutations across three complementary tumour-suppressor pathways.
  Expected: elevated risk, strong positive pairwise and triplet synergies.

Patient B (LOW-RISK):   CFTR p.S18F only
  A single mutation in the channelopathy gene, unrelated to cancer pathways.
  Expected: low risk, no dangerous combinations.

Reference sequences
-------------------
The first 60 amino acids of each gene's canonical NCBI RefSeq protein are
embedded directly here so the test runs offline without an NCBI query.
For real patient analysis with full-length sequences, use::

    from genomic_risk.data.reference import load_reference_sequences
    refs = load_reference_sequences()   # fetches + caches from NCBI on first call

Requires
--------
best_model.pt in the working directory (produced by scripts/run_pipeline.py).
"""

from __future__ import annotations

import io
import sys

# Windows consoles may use legacy encodings that cannot render special chars.
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch

from genomic_risk.config import N_FEATURES_PER_GENE
from genomic_risk.graph.builder import build_interaction_graph
from genomic_risk.graph.converter import networkx_to_pyg_template
from genomic_risk.models.gnn import EpistasisGNN
from genomic_risk.pipeline import analyse_dna_patient

# ---------------------------------------------------------------------------
# Embedded reference proteins — first 60 aa of each gene's canonical isoform.
# Source: NCBI RefSeq (public domain).
#   BRCA1  NP_009225.1   BRCA2  NP_000050.3   TP53   NP_000537.3
#   CFTR   NP_000483.3   PTEN   NP_000305.3
# ---------------------------------------------------------------------------
_REFS: dict[str, str] = {
    "BRCA1": "MDLSALRVEEVQNVINAMQKILECPICLELIKEPVSTKCDHIFCKFCMLKLLNQKKGPSQ",
    "BRCA2": "MPIGSKERPTFFEIFKTRCNKADLTHSQISLSAGLNLSQEKNAQFEASLNQDISTEIQSL",
    "TP53":  "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",
    "CFTR":  "MQRSPLEKASVVSKLFFSWTRPILRKGYRQELLESFEEALKTQALLGLLGVGSAIAYTAM",
    "PTEN":  "MTAIIKEIVSRNKRRYQEDGFDLDLTYIYPNIIAMGFPAERLEGVYRNNIDDVVRFLDSK",
}

# ---------------------------------------------------------------------------
# Codon table — most-frequent human codons for each amino acid.
# Used to back-translate reference proteins into test DNA sequences.
# ---------------------------------------------------------------------------
_CODON: dict[str, str] = {
    "A": "GCC", "C": "TGC", "D": "GAC", "E": "GAG",
    "F": "TTC", "G": "GGC", "H": "CAC", "I": "ATC",
    "K": "AAG", "L": "CTG", "M": "ATG", "N": "AAC",
    "P": "CCC", "Q": "CAG", "R": "CGG", "S": "AGC",
    "T": "ACC", "V": "GTG", "W": "TGG", "Y": "TAC",
}
_STOP = "TAA"


def _back_translate(protein: str) -> str:
    """Protein sequence -> DNA coding sequence using preferred human codons."""
    return "".join(_CODON.get(aa, "NNN") for aa in protein) + _STOP


def _mutate_protein(protein: str, position: int, new_aa: str) -> tuple[str, str]:
    """Return (mutated_protein, original_aa) with ``new_aa`` at 1-based ``position``."""
    lst = list(protein)
    if not 1 <= position <= len(lst):
        raise ValueError(
            f"Position {position} is out of range for protein of length {len(lst)}."
        )
    original = lst[position - 1]
    lst[position - 1] = new_aa
    return "".join(lst), original


def _make_patient_dna(
    mutations_spec: dict[str, list[tuple[int, str]]],
) -> tuple[dict[str, str], list[str]]:
    """Build ``{gene: dna}`` by introducing specified mutations into references.

    Args:
        mutations_spec: ``{gene: [(position_1based, new_aa), ...]}``

    Returns:
        ``(gene_dna_dict, mutation_labels)`` where ``mutation_labels`` lists
        each introduced change in the form ``"BRCA1 p.E10K"``.
    """
    gene_dna: dict[str, str] = {}
    labels: list[str] = []

    for gene, muts in mutations_spec.items():
        ref = _REFS.get(gene)
        if ref is None:
            raise ValueError(f"No embedded reference for gene '{gene}'.")
        protein = ref
        for pos, new_aa in muts:
            protein, orig_aa = _mutate_protein(protein, pos, new_aa)
            labels.append(f"{gene}  p.{orig_aa}{pos}{new_aa}")
        gene_dna[gene] = _back_translate(protein)

    # Also add reference DNA (no mutations) for all genes used as reference
    # so the pipeline can check every gene in the dict.
    return gene_dna, labels


# ---------------------------------------------------------------------------
# Report formatter
# ---------------------------------------------------------------------------

def _print_report(result: dict, introduced: list[str]) -> None:
    width = 66

    print()
    print("=" * width)
    print(f"  PATIENT: {result['patient_id']}")
    print("=" * width)

    # -- Introduced mutations (ground truth) --------------------------------
    print("\n  Mutations introduced into patient DNA:")
    for label in introduced:
        print(f"    {label}")

    # -- Detected mutations -------------------------------------------------
    print("\n  Mutations detected by pipeline (DNA vs reference comparison):")
    if result["mutations"]:
        for m in result["mutations"]:
            print(
                f"    {m.gene_name:6s}  p.{m.wt_aa}{m.position}{m.mut_aa}"
                f"   severity={m.severity:.2f}  ClinVar={'yes' if m.in_clinvar else 'no'}"
            )
    else:
        print("    (no mutations found — patient matches reference)")

    # -- Translation warnings -----------------------------------------------
    all_warnings = [
        w for ws in result["warnings"].values() for w in ws
    ]
    if all_warnings:
        print("\n  Warnings:")
        for w in all_warnings:
            print(f"    [!] {w}")

    # -- Risk score ---------------------------------------------------------
    risk_pct = result["risk"] * 100
    bar_len = int(risk_pct / 2)
    bar = "#" * bar_len + "-" * (50 - bar_len)
    print(f"\n  Predicted disease risk:  {risk_pct:5.1f}%")
    print(f"  [{bar}]")

    # -- Pairwise combinations ----------------------------------------------
    if result["pairwise"]:
        print(f"\n  Pairwise Bliss Synergy (probe severity=0.3):")
        print(f"  {'Pair':<22} {'Combined':>9} {'Expected':>9} {'Synergy':>9}  Known?")
        print(f"  {'-'*56}")
        for genes, combined, _, expected, synergy, is_known in result["pairwise"]:
            known_str = " (*)" if is_known else ""
            pair_str = " + ".join(genes)
            sign = "+" if synergy >= 0 else ""
            print(
                f"  {pair_str:<22} {combined*100:>8.1f}%"
                f" {expected*100:>8.1f}%"
                f" {sign}{synergy*100:>7.2f}%"
                f"{known_str}"
            )
    else:
        print("\n  No pairwise combinations (fewer than 2 genes mutated).")

    # -- Triplet combinations -----------------------------------------------
    if result["triplets"]:
        print(f"\n  Triplet Bliss Synergy (probe severity=0.3):")
        print(f"  {'Triplet':<32} {'Combined':>9} {'Expected':>9} {'Synergy':>9}")
        print(f"  {'-'*62}")
        for genes, combined, _, expected, synergy in result["triplets"]:
            triplet_str = " + ".join(genes)
            sign = "+" if synergy >= 0 else ""
            print(
                f"  {triplet_str:<32} {combined*100:>8.1f}%"
                f" {expected*100:>8.1f}%"
                f" {sign}{synergy*100:>7.2f}%"
            )

    print("\n  (*) = known epistatic pair from literature")
    print("=" * width)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not __import__("pathlib").Path("best_model.pt").exists():
        print("ERROR: best_model.pt not found.  Run scripts/run_pipeline.py first.")
        sys.exit(1)

    print("Loading trained model and gene interaction graph...")
    model = EpistasisGNN(in_channels=N_FEATURES_PER_GENE)
    model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
    model.eval()

    gene_graph = build_interaction_graph()
    edge_index, edge_attr = networkx_to_pyg_template(gene_graph)

    # -----------------------------------------------------------------------
    # Patient A — HIGH RISK
    # BRCA1 p.E10K  (HR repair RING domain — reduces BARD1 interaction)
    # TP53  p.P8R   (transactivation domain — disrupts MDM2 binding groove)
    # PTEN  p.V9E   (N-terminal phosphatase domain — reduces membrane targeting)
    # Three complementary tumour-suppressor mutations.
    # -----------------------------------------------------------------------
    patient_a_spec = {
        "BRCA1": [(10, "K")],   # E10K
        "TP53":  [(8,  "R")],   # P8R
        "PTEN":  [(9,  "E")],   # V9E
    }
    patient_a_dna, patient_a_labels = _make_patient_dna(patient_a_spec)

    result_a = analyse_dna_patient(
        gene_dna_dict      = patient_a_dna,
        model              = model,
        edge_index         = edge_index,
        edge_attr          = edge_attr,
        reference_sequences= _REFS,
        patient_id         = "Patient-A  [HIGH-RISK: BRCA1 + TP53 + PTEN]",
    )
    _print_report(result_a, patient_a_labels)

    # -----------------------------------------------------------------------
    # Patient B — LOW RISK
    # CFTR p.S18F  (N-terminal TM0 region — trafficking effect only)
    # Single mutation in the channelopathy gene — no cancer pathway involvement.
    # -----------------------------------------------------------------------
    patient_b_spec = {
        "CFTR": [(18, "F")],    # S18F
    }
    patient_b_dna, patient_b_labels = _make_patient_dna(patient_b_spec)

    result_b = analyse_dna_patient(
        gene_dna_dict      = patient_b_dna,
        model              = model,
        edge_index         = edge_index,
        edge_attr          = edge_attr,
        reference_sequences= _REFS,
        patient_id         = "Patient-B  [LOW-RISK: CFTR only]",
    )
    _print_report(result_b, patient_b_labels)

    # -----------------------------------------------------------------------
    # Summary comparison
    # -----------------------------------------------------------------------
    print()
    print("SUMMARY")
    print("-" * 40)
    print(f"  Patient A risk: {result_a['risk']*100:.1f}%  ({len(result_a['mutations'])} mutations detected)")
    print(f"  Patient B risk: {result_b['risk']*100:.1f}%  ({len(result_b['mutations'])} mutations detected)")
    if result_a["pairwise"]:
        top = result_a["pairwise"][0]
        print(
            f"  Most dangerous combination (A): "
            f"{' + '.join(top[0])}  synergy={top[4]*100:+.1f}%"
        )
    print()


if __name__ == "__main__":
    main()
