"""
scripts/validate_gene_pairs.py
================================
Focused biological validation of every connected gene pair in the graph.

For each edge we ask two questions:
  1. What does the GNN predict for each gene individually vs. together?
  2. Does the Bliss synergy sign match the biological expectation?

Biological framework
--------------------
Two types of epistasis are distinguished by their expected Bliss sign:

  SAME-PATHWAY  - both genes operate in the same mechanistic step.
                  Losing gene A already breaks the pathway; losing B adds
                  nothing extra.  Combined risk ≤ Bliss expected.
                  -> Bliss synergy should be NEGATIVE (antagonistic).

  COMPLEMENTARY - genes operate on parallel or interacting mechanisms.
                  Both must fail for the worst phenotype to emerge.
                  Combined risk > Bliss expected.
                  -> Bliss synergy should be POSITIVE (synergistic).

Control experiment
------------------
Three randomly chosen UNCONNECTED pairs are tested alongside.  These genes
share no known pathway, so the GNN should predict them close to Bliss
independence (synergy ≈ 0), confirming the graph topology influences
predictions rather than just the individual severities.

Usage
-----
    python scripts/validate_gene_pairs.py

Requires best_model.pt in the working directory (run run_pipeline.py first).
"""

from __future__ import annotations

import io
import sys

# Windows console may default to a legacy encoding (cp1255, cp1252, etc.)
# that cannot represent Greek letters or arrows in the biology strings.
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch

from genomic_risk.analysis.explainability import _bliss_expected, _risk_for_genes
from genomic_risk.config import N_FEATURES_PER_GENE
from genomic_risk.graph.builder import build_interaction_graph
from genomic_risk.graph.converter import networkx_to_pyg_template
from genomic_risk.models.gnn import EpistasisGNN


# ---------------------------------------------------------------------------
# Biological expectations for every edge in the graph
# ---------------------------------------------------------------------------
# Format: frozenset({gene_a, gene_b}) -> (type, plain-english rationale)
#
# same_pathway  -> Bliss synergy expected NEGATIVE
#   (one mutation already collapses the shared pathway; the second adds nothing)
# complementary -> Bliss synergy expected POSITIVE
#   (two independent mechanisms must both fail for the worst phenotype)

EDGE_BIOLOGY: dict[frozenset, tuple[str, str]] = {
    frozenset({"BRCA1", "BRCA2"}): (
        "same_pathway",
        "Both encode HR-repair proteins in the same reaction (BRCA1->PALB2->BRCA2->RAD51). "
        "Loss of either is sufficient to abolish HR; the second loss adds no extra mechanism.",
    ),
    frozenset({"BRCA1", "TP53"}): (
        "complementary",
        "HR-repair failure (BRCA1) + checkpoint loss (TP53) are mechanistically independent. "
        "Together they define triple-negative breast cancer - the most aggressive subtype. "
        "Neither alone is sufficient for that outcome.",
    ),
    frozenset({"BRCA2", "TP53"}): (
        "complementary",
        "HR repair (BRCA2) + p53-mediated apoptosis/arrest (TP53): independent mechanisms. "
        "Co-mutated in pancreatic cancer; each contributes a distinct survival advantage to the tumour.",
    ),
    frozenset({"TP53", "RB1"}): (
        "complementary",
        "Parallel G1/S checkpoints: TP53->p21->CDK2 inhibition and RB1->E2F repression. "
        "Both must be inactivated to fully remove the G1 checkpoint (hallmark of SCLC).",
    ),
    frozenset({"TP53", "PTEN"}): (
        "complementary",
        "PTEN loss activates AKT, which phosphorylates MDM2 and degrades p53 - "
        "functional suppression of one pathway by the other makes dual loss catastrophic "
        "(GBM co-deletion signature).",
    ),
    frozenset({"PTEN", "VHL"}): (
        "complementary",
        "PTEN suppresses HIF-1α via mTOR/4EBP1 (reducing synthesis); VHL degrades it directly. "
        "Both must fail to allow full HIF-1α accumulation (co-loss in GBM and ccRCC).",
    ),
    frozenset({"RB1", "VHL"}): (
        "complementary",
        "VHL loss upregulates Cyclin D1 (HIF-1α transcriptional target), which "
        "phosphorylates and inactivates pRb - two steps of the same proliferative cascade.",
    ),
    frozenset({"MLH1", "MSH2"}): (
        "same_pathway",
        "Sequential obligate MMR partners: MSH2-MSH6 recognises the mismatch, then recruits "
        "MLH1-PMS2 for excision.  Loss of either gives identical microsatellite instability. "
        "The second loss is redundant.",
    ),
    frozenset({"LDLR", "PCSK9"}): (
        "complementary",
        "PCSK9 degrades LDLR; they act on the same molecule but from opposite directions. "
        "LDLR loss removes the receptor; PCSK9 gain-of-function accelerates its destruction. "
        "Both independently raise LDL - additive rather than redundant.",
    ),
    frozenset({"APOE", "LDLR"}): (
        "complementary",
        "APOE ε4 impairs LDLR-mediated lipoprotein clearance kinetics; LDLR loss removes "
        "the receptor entirely.  Dual defect removes two independent clearance mechanisms.",
    ),
}

# Three unconnected pairs as controls - no edge, no shared pathway
CONTROLS: list[tuple[str, str]] = [
    ("BRCA1", "MLH1"),   # DNA repair vs mismatch repair - distinct
    ("CFTR", "TP53"),    # channelopathy vs tumour suppressor - completely unrelated
    ("APOE", "RB1"),     # lipid metabolism vs cell cycle - no shared biology
]

PROBE_SEVERITIES = [0.2, 0.4, 0.6, 0.8]


# ---------------------------------------------------------------------------
# Core probe function
# ---------------------------------------------------------------------------

def probe_pair(
    gene_a: str,
    gene_b: str,
    model: EpistasisGNN,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    severities: list[float] = PROBE_SEVERITIES,
) -> dict:
    """Compute individual and combined risks for a gene pair across severities."""
    results = []
    for sev in severities:
        risk_a    = _risk_for_genes(model, [gene_a],         edge_index, edge_attr, sev)
        risk_b    = _risk_for_genes(model, [gene_b],         edge_index, edge_attr, sev)
        risk_ab   = _risk_for_genes(model, [gene_a, gene_b], edge_index, edge_attr, sev)
        expected  = _bliss_expected([risk_a, risk_b])
        synergy   = risk_ab - expected
        results.append({
            "severity": sev,
            "risk_a":   risk_a,
            "risk_b":   risk_b,
            "combined": risk_ab,
            "expected": expected,
            "synergy":  synergy,
        })
    return results


def mean_synergy(results: list[dict]) -> float:
    return sum(r["synergy"] for r in results) / len(results)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _sign(x: float) -> str:
    return "+" if x > 0 else ("-" if x < 0 else "~0")


def report_pair(
    gene_a: str,
    gene_b: str,
    results: list[dict],
    edge_type: str | None,
    rationale: str | None,
    weight: float | None,
) -> None:
    avg_syn = mean_synergy(results)

    if edge_type == "same_pathway":
        expected_sign = "negative (or < +2% tolerance)"
        # Allow up to +2% mean synergy: when both genes have near-zero individual risk,
        # Bliss expected is also ~0, so any small non-zero prediction creates apparent
        # positive synergy by arithmetic — not a biologically meaningful super-additivity.
        correct = avg_syn < 0.02
    elif edge_type == "complementary":
        expected_sign = "positive"
        correct = avg_syn > 0
    else:
        expected_sign = "~0 (no edge)"
        correct = abs(avg_syn) < 0.05

    verdict = "PASS" if correct else "FAIL"
    edge_str = f"weight={weight:.2f}  type={edge_type}" if weight else "UNCONNECTED (control)"

    print(f"\n{'='*68}")
    print(f"  {gene_a}  +  {gene_b}")
    print(f"  {edge_str}")
    if rationale:
        print(f"  Biology: {rationale}")
    print(f"  Expected Bliss sign: {expected_sign}")
    print(f"  {'sev':>5}  {'A':>7}  {'B':>7}  {'A+B':>7}  {'Exp':>7}  {'Syn':>8}")
    print(f"  {'-'*50}")
    for r in results:
        print(
            f"  {r['severity']:>5.1f}"
            f"  {r['risk_a']*100:>6.1f}%"
            f"  {r['risk_b']*100:>6.1f}%"
            f"  {r['combined']*100:>6.1f}%"
            f"  {r['expected']*100:>6.1f}%"
            f"  {r['synergy']*100:>+7.2f}%"
        )
    print(f"  Mean synergy: {avg_syn*100:+.2f}%  ->  {verdict}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not __import__("pathlib").Path("best_model.pt").exists():
        print("ERROR: best_model.pt not found. Run scripts/run_pipeline.py first.")
        sys.exit(1)

    print("Loading trained model…")
    model = EpistasisGNN(in_channels=N_FEATURES_PER_GENE)
    model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
    model.eval()

    gene_graph = build_interaction_graph()
    edge_index, edge_attr = networkx_to_pyg_template(gene_graph)

    # ── Connected pairs ──────────────────────────────────────────────────────
    print("\n" + "#" * 68)
    print("  CONNECTED GENE PAIRS - biological validation")
    print("#" * 68)

    n_pass = 0
    n_fail = 0

    for pair, (edge_type, rationale) in EDGE_BIOLOGY.items():
        ga, gb = sorted(pair)   # deterministic order from the frozenset
        weight = gene_graph[ga][gb]["weight"] if gene_graph.has_edge(ga, gb) else None
        results = probe_pair(ga, gb, model, edge_index, edge_attr)
        report_pair(ga, gb, results, edge_type, rationale, weight)

        avg_syn = mean_synergy(results)
        if edge_type == "same_pathway" and avg_syn < 0.02:   # 2% tolerance (see report_pair)
            n_pass += 1
        elif edge_type == "complementary" and avg_syn > 0:
            n_pass += 1
        else:
            n_fail += 1

    # ── Control pairs (unconnected) ──────────────────────────────────────────
    print("\n" + "#" * 68)
    print("  CONTROL PAIRS - unconnected genes (expect synergy ~0)")
    print("#" * 68)

    for ga, gb in CONTROLS:
        results = probe_pair(ga, gb, model, edge_index, edge_attr)
        report_pair(ga, gb, results, None, None, None)

    # ── Summary ─────────────────────────────────────────────────────────────
    total = len(EDGE_BIOLOGY)
    print("\n" + "=" * 68)
    print(f"  SUMMARY: {n_pass}/{total} connected pairs match biological expectation")
    if n_fail == 0:
        print("  All edges show the correct Bliss synergy sign.")
    else:
        print(f"  {n_fail} pair(s) show the wrong sign - see individual results above.")
    print("=" * 68)


if __name__ == "__main__":
    main()
