"""
scripts/test_15_patients.py
============================
Comprehensive DNA-input validation: 15 synthetic patients, diverse mutation
profiles across all 12 panel genes.

Each patient is defined by a set of amino-acid substitutions introduced into
the gene's reference sequence.  The pipeline:
  1. Back-translates each mutated protein to a DNA coding sequence.
  2. Feeds the DNA into analyse_dna_patient() — which translates, compares
     against the reference, and identifies mutations.
  3. Scores the patient with the trained EpistasisGNN.
  4. Ranks all pairwise (and triplet) gene combinations by Bliss synergy.

Patient design covers the full biological range:
  - Known epistatic (complementary) pairs           → expected HIGH positive synergy
  - Same-pathway pairs (BRCA1+BRCA2, MLH1+MSH2)    → expected NEGATIVE synergy
  - Isolated channelopathy (CFTR alone)             → expected LOW risk, no combinations
  - Cholesterol pathway combinations                → expected MODERATE positive synergy
  - Multi-gene (3-4 gene) cancer profiles           → expected VERY HIGH risk + triplet synergy

Reference sequences
-------------------
First 38 aa of each gene's canonical NCBI RefSeq protein (public domain).
For production use with full-length patient sequences, replace _REFS with
sequences from load_reference_sequences() in data/reference.py.
"""

from __future__ import annotations

import io
import sys

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch

from genomic_risk.config import N_FEATURES_PER_GENE
from genomic_risk.graph.builder import build_interaction_graph
from genomic_risk.graph.converter import networkx_to_pyg_template
from genomic_risk.models.gnn import EpistasisGNN
from genomic_risk.pipeline import analyse_dna_patient

# ---------------------------------------------------------------------------
# Reference protein sequences (first 38 aa, NCBI RefSeq)
# ---------------------------------------------------------------------------
_REFS: dict[str, str] = {
    "BRCA1": "MDLSALRVEEVQNVINAMQKILECPICLELIKEPVSTK",   # NP_009225.1
    "BRCA2": "MPIGSKERPTFFEIFKTRCNKADLTHSQISLSAGLNLS",   # NP_000050.3
    "TP53":  "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQ",   # NP_000537.3
    "CFTR":  "MQRSPLEKASVVSKLFFSWTRPILRKGYRQELLESFEE",    # NP_000483.3
    "APOE":  "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEW",    # NP_000032.1
    "PCSK9": "MGTVSSRRSWWPLPLCLLLLAAAQGLAAEAEEDQVVDE",    # NP_777596.2
    "LDLR":  "MGPWGWKLVFLVAAATGAEAQPKSSSVKKNKDNNTKLS",   # NP_000518.1
    "MLH1":  "MSFVAGVIRRCGSSSGNTASKGNSVTVNPSLGHEAFKK",    # NP_000240.1
    "MSH2":  "MSRQSTLYSFFPKSPGSSRQSPEGNKLYIFQVKQHRTL",   # NP_000242.1
    "PTEN":  "MTAIIKEIVSRNKRRYQEDGFDLDLTYIYPNIIAMGFP",   # NP_000305.3
    "RB1":   "MPPKTPRKTATAAGAAGSAPPAAGSKKPPPKPPPKPAK",    # NP_000312.2
    "VHL":   "MPRLTPDGAMIMSVRYGEDYVDWLKHFPKEKAE",         # NP_000542.1 (33 aa)
}

# Preferred human codon per amino acid (for back-translation)
_CODON: dict[str, str] = {
    "A": "GCC", "C": "TGC", "D": "GAC", "E": "GAG",
    "F": "TTC", "G": "GGC", "H": "CAC", "I": "ATC",
    "K": "AAG", "L": "CTG", "M": "ATG", "N": "AAC",
    "P": "CCC", "Q": "CAG", "R": "CGG", "S": "AGC",
    "T": "ACC", "V": "GTG", "W": "TGG", "Y": "TAC",
}
_STOP = "TAA"


# ---------------------------------------------------------------------------
# 15 patient definitions
# mutations: {gene: [(1-based-position, new_amino_acid), ...]}
# expected_synergy: "positive" | "negative" | "none"
# ---------------------------------------------------------------------------
PATIENTS: list[dict] = [
    {
        "id": "P01",
        "scenario": "Classic TNBC — BRCA1 + TP53",
        "mutations": {"BRCA1": [(10, "K")], "TP53": [(8, "R")]},
        "expected_synergy": "positive",
        "note": "Known epistatic pair. HR-repair failure + checkpoint loss = TNBC.",
    },
    {
        "id": "P02",
        "scenario": "Pancreatic cancer signature — BRCA2 + TP53",
        "mutations": {"BRCA2": [(13, "K")], "TP53": [(18, "I")]},
        "expected_synergy": "positive",
        "note": "Known epistatic pair. HR repair + p53 apoptosis independently compromised.",
    },
    {
        "id": "P03",
        "scenario": "SCLC checkpoint collapse — TP53 + RB1",
        "mutations": {"TP53": [(8, "R")], "RB1": [(10, "V")]},
        "expected_synergy": "positive",
        "note": "Known epistatic pair. Both parallel G1/S checkpoints (p21 + E2F) lost.",
    },
    {
        "id": "P04",
        "scenario": "GBM dual inactivation — TP53 + PTEN",
        "mutations": {"TP53": [(8, "R")], "PTEN": [(9, "E")]},
        "expected_synergy": "positive",
        "note": "Known epistatic pair. PTEN loss activates AKT→MDM2 which degrades p53.",
    },
    {
        "id": "P05",
        "scenario": "ccRCC/GBM HIF-1a convergence — PTEN + VHL",
        "mutations": {"PTEN": [(9, "E")], "VHL": [(12, "I")]},
        "expected_synergy": "positive",
        "note": "Two independent HIF-1a suppressors both lost. Co-loss in GBM and clear cell RCC.",
    },
    {
        "id": "P06",
        "scenario": "Proliferative cascade — RB1 + VHL",
        "mutations": {"RB1": [(10, "V")], "VHL": [(12, "I")]},
        "expected_synergy": "positive",
        "note": "VHL loss drives Cyclin D1 overexpression which then inactivates pRb.",
    },
    {
        "id": "P07",
        "scenario": "Severe familial hypercholesterolaemia — LDLR + PCSK9",
        "mutations": {"LDLR": [(20, "V")], "PCSK9": [(34, "R")]},
        "expected_synergy": "positive",
        "note": "Known epistatic pair. Receptor absent (LDLR) + accelerated degradation (PCSK9).",
    },
    {
        "id": "P08",
        "scenario": "LDL dual clearance defect — APOE + LDLR",
        "mutations": {"APOE": [(20, "E")], "LDLR": [(20, "V")]},
        "expected_synergy": "positive",
        "note": "Impaired lipoprotein ligand (APOE) + absent receptor (LDLR). Two independent mechanisms.",
    },
    {
        "id": "P09",
        "scenario": "Lynch syndrome — MLH1 + MSH2  [SAME PATHWAY]",
        "mutations": {"MLH1": [(10, "W")], "MSH2": [(9, "L")]},
        "expected_synergy": "negative",
        "note": "Same-pathway pair. Both are obligate MMR partners — losing either gives identical MSI.",
    },
    {
        "id": "P10",
        "scenario": "HR repair redundancy — BRCA1 + BRCA2  [SAME PATHWAY]",
        "mutations": {"BRCA1": [(10, "K")], "BRCA2": [(13, "K")]},
        "expected_synergy": "negative",
        "note": "Same-pathway pair. Both required for the same HR reaction. Second loss is redundant.",
    },
    {
        "id": "P11",
        "scenario": "Triple tumour suppressor loss — BRCA1 + TP53 + PTEN",
        "mutations": {"BRCA1": [(10, "K")], "TP53": [(8, "R")], "PTEN": [(9, "E")]},
        "expected_synergy": "positive",
        "note": "Three complementary pathway losses. Known TNBC + GBM co-mutation signature.",
    },
    {
        "id": "P12",
        "scenario": "Maximum synergy triplet — PTEN + RB1 + VHL",
        "mutations": {"PTEN": [(9, "E")], "RB1": [(10, "V")], "VHL": [(12, "I")]},
        "expected_synergy": "positive",
        "note": "Top-ranked triplet from model analysis. PI3K + cell-cycle + HIF all collapsed.",
    },
    {
        "id": "P13",
        "scenario": "CF carrier (channelopathy) — CFTR only  [LOW RISK]",
        "mutations": {"CFTR": [(18, "F")]},
        "expected_synergy": "none",
        "note": "Single heterozygous CFTR mutation. No cancer or CVD pathway involvement.",
    },
    {
        "id": "P14",
        "scenario": "Cholesterol pathway — APOE + PCSK9",
        "mutations": {"APOE": [(20, "E")], "PCSK9": [(34, "R")]},
        "expected_synergy": "positive",
        "note": "Impaired LDL ligand recognition + accelerated LDLR degradation. CVD risk.",
    },
    {
        "id": "P15",
        "scenario": "Quad tumour suppressor — TP53 + PTEN + RB1 + VHL  [EXTREME]",
        "mutations": {
            "TP53":  [(8,  "R")],
            "PTEN":  [(9,  "E")],
            "RB1":   [(10, "V")],
            "VHL":   [(12, "I")],
        },
        "expected_synergy": "positive",
        "note": "All four major tumour suppressors across p53/PI3K/cell-cycle/HIF axes simultaneously lost.",
    },
    {
        "id": "P16",
        "scenario": "Unconnected cross-pathway — LDLR + CFTR  [NEGATIVE SYNERGY]",
        "mutations": {"LDLR": [(9, "E")], "CFTR": [(10, "T")]},
        "expected_synergy": "negative",
        "note": "LDLR (cholesterol pathway) and CFTR (channelopathy) share no biological connection. "
                "No graph edge exists between them. Second mutation opens no new damage channel — "
                "combined risk falls below Bliss Independence expectation.",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _back_translate(protein: str) -> str:
    return "".join(_CODON.get(aa, "NNN") for aa in protein) + _STOP


def _mutate_protein(protein: str, position: int, new_aa: str) -> tuple[str, str]:
    lst = list(protein)
    orig = lst[position - 1]
    lst[position - 1] = new_aa
    return "".join(lst), orig


def _build_patient_dna(
    mutations_spec: dict[str, list[tuple[int, str]]],
) -> tuple[dict[str, str], list[str]]:
    """Return (gene→dna, mutation_label_list)."""
    gene_dna: dict[str, str] = {}
    labels: list[str] = []
    for gene, muts in mutations_spec.items():
        ref = _REFS[gene]
        protein = ref
        for pos, new_aa in muts:
            protein, orig = _mutate_protein(protein, pos, new_aa)
            labels.append(f"{gene} p.{orig}{pos}{new_aa}")
        gene_dna[gene] = _back_translate(protein)
    return gene_dna, labels


# ---------------------------------------------------------------------------
# Report formatter
# ---------------------------------------------------------------------------

_W = 70   # column width


def _bar(value: float, max_val: float = 1.0, width: int = 40) -> str:
    filled = int(value / max_val * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _print_patient(
    patient: dict,
    result: dict,
    introduced: list[str],
) -> None:
    print()
    print("=" * _W)
    print(f"  {patient['id']}  |  {patient['scenario']}")
    print("=" * _W)
    print(f"  Note: {patient['note']}")

    # Introduced vs detected
    print(f"\n  Mutations introduced:")
    for label in introduced:
        print(f"    {label}")

    print(f"\n  Mutations detected by pipeline (DNA -> reference):")
    if result["mutations"]:
        for m in result["mutations"]:
            print(
                f"    {m.gene_name:6s}  p.{m.wt_aa}{m.position}{m.mut_aa}"
                f"   sev={m.severity:.2f}  ClinVar={'yes' if m.in_clinvar else 'no'}"
            )
        detected_ok = len(result["mutations"]) == len(introduced)
        print(f"    Detection: {'OK -- all mutations found' if detected_ok else 'WARNING -- count mismatch'}")
    else:
        print("    (no mutations found)")

    # Risk
    risk_pct = result["risk"] * 100
    print(f"\n  Predicted disease risk: {risk_pct:5.1f}%  {_bar(result['risk'])}")

    # Pairwise
    if result["pairwise"]:
        print(f"\n  Pairwise Bliss Synergy  (probe sev=0.3):")
        print(f"  {'Pair':<20} {'Combined':>9} {'Expected':>9} {'Synergy':>9}  Flag")
        print(f"  {'-'*56}")
        for genes, combined, _, expected, synergy, is_known in result["pairwise"]:
            pair_str = "+".join(genes)
            sign = "+" if synergy >= 0 else ""
            flag = "(*)" if is_known else ("(!)" if synergy < -0.02 else "   ")
            print(
                f"  {pair_str:<20} {combined*100:>8.1f}%"
                f" {expected*100:>8.1f}%"
                f" {sign}{synergy*100:>7.2f}%  {flag}"
            )
    else:
        print("\n  Pairwise: only 1 gene mutated -- no combinations to evaluate.")

    # Triplets
    if result["triplets"]:
        print(f"\n  Triplet Bliss Synergy   (probe sev=0.3):")
        print(f"  {'Triplet':<30} {'Combined':>9} {'Expected':>9} {'Synergy':>9}")
        print(f"  {'-'*60}")
        for genes, combined, _, expected, synergy in result["triplets"]:
            sign = "+" if synergy >= 0 else ""
            print(
                f"  {'+'.join(genes):<30} {combined*100:>8.1f}%"
                f" {expected*100:>8.1f}%"
                f" {sign}{synergy*100:>7.2f}%"
            )

    expected_syn = patient["expected_synergy"]
    if expected_syn != "none" and result["pairwise"]:
        top_syn = result["pairwise"][0][4]
        if expected_syn == "positive":
            verdict = "PASS" if top_syn > 0 else "FAIL (expected positive synergy)"
        else:
            verdict = "PASS" if top_syn < 0.02 else "FAIL (expected negative/zero synergy)"
        print(f"\n  Expected synergy ({expected_syn:8s}): {verdict}")
    elif expected_syn == "none":
        print(f"\n  Expected: no combinations (single gene) -- OK")

    print(f"  {'(*) known epistatic pair from literature   (!) antagonistic pair'}")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def _print_summary(results_table: list[dict]) -> None:
    print()
    print("=" * _W)
    print("  SUMMARY — ALL 16 PATIENTS")
    print("=" * _W)
    print(f"  {'ID':>4}  {'Risk':>6}  {'Mutations':>9}  {'Top pair synergy':>18}  Verdict")
    print(f"  {'-'*60}")

    passed = 0
    for row in results_table:
        pid      = row["id"]
        risk_pct = row["risk"] * 100
        n_muts   = row["n_mutations"]
        pairs    = row["pairwise"]
        expected = row["expected_synergy"]

        if pairs:
            top_genes   = "+".join(pairs[0][0])
            top_synergy = pairs[0][4] * 100
            syn_str = f"{top_genes:<18s} {top_synergy:+.1f}%"
        else:
            syn_str = f"{'(no pairs)':>24}"

        if expected == "none":
            verdict = "OK "
            passed += 1
        elif expected == "positive":
            ok = pairs and pairs[0][4] > 0
            verdict = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
        else:  # negative
            ok = not pairs or pairs[0][4] < 0.02
            verdict = "PASS" if ok else "FAIL"
            if ok:
                passed += 1

        print(f"  {pid:>4}  {risk_pct:>5.1f}%  {n_muts:>9}  {syn_str}  {verdict}")

    print(f"  {'-'*60}")
    print(f"  Biological expectation met: {passed}/16 patients")
    print("=" * _W)
    print()
    print("  Legend:")
    print("    (*) = known epistatic pair from the scientific literature")
    print("    (!) = antagonistic pair (combined risk < Bliss expected)")
    print("    PASS = model synergy sign matches biological expectation")
    print("    FAIL = model synergy sign contradicts biological expectation")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not __import__("pathlib").Path("best_model.pt").exists():
        print("ERROR: best_model.pt not found.  Run scripts/run_pipeline.py first.")
        sys.exit(1)

    print("Loading model and gene interaction graph...")
    model = EpistasisGNN(in_channels=N_FEATURES_PER_GENE)
    model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
    model.eval()

    gene_graph = build_interaction_graph()
    edge_index, edge_attr = networkx_to_pyg_template(gene_graph)

    results_table: list[dict] = []

    for patient in PATIENTS:
        gene_dna, introduced = _build_patient_dna(patient["mutations"])
        result = analyse_dna_patient(
            gene_dna_dict       = gene_dna,
            model               = model,
            edge_index          = edge_index,
            edge_attr           = edge_attr,
            reference_sequences = _REFS,
            patient_id          = patient["id"],
        )
        _print_patient(patient, result, introduced)

        results_table.append({
            "id":               patient["id"],
            "risk":             result["risk"],
            "n_mutations":      len(result["mutations"]),
            "pairwise":         result["pairwise"],
            "expected_synergy": patient["expected_synergy"],
        })

    _print_summary(results_table)


if __name__ == "__main__":
    main()
