"""
analysis/explainability.py
===========================
Four complementary methods to interpret a trained EpistasisGNN.

Method 1 — Gene Importance (ablation sweep)
--------------------------------------------
For each gene, its feature vector is zeroed out and the risk drop is measured
across a *sweep* of severity levels (not just the patient's own severity).
This eliminates the ceiling effect: when a patient is already at ~100% risk,
removing one gene still leaves the model at ~100%, so the naive difference
is zero.  By sweeping severities 0.1–0.9 we expose the model's full
sensitivity profile for each gene.

Method 2 — k-way Combination Analysis (Bliss Independence Synergy)
--------------------------------------------------------------------
For k = 2 (pairs) and k = 3 (triplets) we test every C(n, k) combination
of genes.  Synergy is quantified using the **Bliss Independence model**
— the standard pharmacological framework for measuring drug combination
effects, directly applicable to gene co-mutation:

    Expected risk under independence (k genes):
        E(g₁ … gₖ) = 1 − ∏ᵢ (1 − risk(gᵢ alone))

    Bliss synergy:
        synergy = actual_combined − expected

Interpretation:
  +0.10 → 10 % extra risk beyond what the genes contribute independently
           (true epistasis — the hallmark of dangerous combinations)
   0.00 → genes act completely independently (additive model fits)
  −0.10 → antagonistic — less dangerous together than separately

This formula is bounded and correct even when individual risks are high,
fixing the -100 % artifact from the old additive formula.

Method 3 — Attention Weight Extraction
----------------------------------------
Reads the learned attention weights from conv1.  High attention on edge
A → B means gene A's embedding was strongly updated by gene B's mutational
state — a mechanistic signature of the model's internal epistasis detection.

Method 4 — Pathway-level Importance
-------------------------------------
Simultaneously zeros all genes in a pathway and measures the risk drop.
Works correctly even when individual gene ablation hits the ceiling.
"""

from __future__ import annotations

import itertools
from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

from genomic_risk.config import (
    GENE_PANEL,
    GENE_TO_IDX,
    KNOWN_EPISTATIC_PAIRS,
    N_FEATURES_PER_GENE,
    PATHWAYS,
)
from genomic_risk.data.models import MutationProfile, SingleMutation
from genomic_risk.graph.converter import profile_to_pyg_data
from genomic_risk.models.gnn import EpistasisGNN


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _add_batch(data: Data) -> Data:
    """Attach a zero batch tensor for single-sample inference."""
    clone = data.clone()
    clone.batch = torch.zeros(clone.x.size(0), dtype=torch.long)
    return clone


def _predict_single(model: EpistasisGNN, data: Data) -> float:
    """Forward pass on one graph; return scalar risk."""
    model.eval()
    with torch.no_grad():
        return model(_add_batch(data)).item()


def _risk_for_genes(
    model: EpistasisGNN,
    gene_names: list[str],
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    severity: float,
) -> float:
    """Score a minimal patient carrying exactly ``gene_names`` at ``severity``."""
    profile = MutationProfile(patient_id="_probe")
    for gene in gene_names:
        profile.add_mutation(
            SingleMutation(gene_name=gene, position=1,
                           wt_aa="A", mut_aa="V", severity=severity)
        )
    d = profile_to_pyg_data(profile, edge_index, edge_attr)
    return _predict_single(model, d)


def _bliss_expected(individual_risks: list[float]) -> float:
    """Compute the Bliss-Independence expected combined risk.

    Under the Bliss model, genes (or drugs) are assumed to act on
    independent biological targets.  The probability of at least one
    target being inactivated is:

        E = 1 − ∏ (1 − pᵢ)

    This equals the probability of A OR B OR … under independence, and is
    always bounded to [0, 1] — eliminating the -100 % artifact of the
    naive additive formula pA + pB − (interaction term ignored).

    Args:
        individual_risks: List of per-gene risk scores, each in [0, 1].

    Returns:
        Expected combined risk under independence, in [0, 1].
    """
    product_of_complements = 1.0
    for p in individual_risks:
        product_of_complements *= (1.0 - p)
    return 1.0 - product_of_complements


# ---------------------------------------------------------------------------
# Method 1: Gene importance — ablation sweep
# ---------------------------------------------------------------------------

def mutation_importance(
    model: EpistasisGNN,
    data: Data,
    gene_panel: Optional[list[str]] = None,
) -> dict[str, float]:
    """Measure each gene's contribution via ablation on the given patient.

    To avoid the ceiling effect (patient already at ~100 % risk → removing
    one gene has no apparent effect), this function returns the raw ablation
    delta.  Use :func:`mutation_importance_sweep` for a severity-independent
    view.

    Args:
        model: Trained EpistasisGNN.
        data: PyG Data for one patient.
        gene_panel: Gene names.  Defaults to ``GENE_PANEL``.

    Returns:
        ``{gene: importance}`` sorted descending.  Positive = risk-increasing.
    """
    if gene_panel is None:
        gene_panel = GENE_PANEL

    baseline = _predict_single(model, data)
    importances: dict[str, float] = {}

    for gene_idx, gene_name in enumerate(gene_panel):
        copy = data.clone()
        copy.batch = torch.zeros(copy.x.size(0), dtype=torch.long)
        copy.x[gene_idx] = torch.zeros(N_FEATURES_PER_GENE)
        model.eval()
        with torch.no_grad():
            importances[gene_name] = baseline - model(copy).item()

    return dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))


def mutation_importance_sweep(
    model: EpistasisGNN,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    gene_panel: Optional[list[str]] = None,
    severities: Optional[list[float]] = None,
) -> dict[str, list[float]]:
    """Profile each gene's risk contribution across a range of severities.

    Builds a minimal patient with exactly one gene mutated at each severity
    level and records the predicted risk.  The resulting curves show how
    sensitive the model is to each gene, independent of ceiling effects.

    Args:
        model: Trained EpistasisGNN.
        edge_index: Graph edge index template.
        edge_attr: Graph edge attribute template.
        gene_panel: Gene names.  Defaults to ``GENE_PANEL``.
        severities: Severity levels to probe.  Defaults to
            ``[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]``.

    Returns:
        ``{gene_name: [risk_at_sev_0, risk_at_sev_1, ...]}``.
    """
    if gene_panel is None:
        gene_panel = GENE_PANEL
    if severities is None:
        severities = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    sweep: dict[str, list[float]] = {}
    for gene in gene_panel:
        risks = [
            _risk_for_genes(model, [gene], edge_index, edge_attr, sev)
            for sev in severities
        ]
        sweep[gene] = risks
    return sweep


# ---------------------------------------------------------------------------
# Method 2: k-way combination analysis (Bliss synergy)
# ---------------------------------------------------------------------------

def find_dangerous_combinations(
    model: EpistasisGNN,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    gene_panel: Optional[list[str]] = None,
    severity: float = 0.5,
    top_k: int = 10,
    k: int = 2,
) -> list[tuple]:
    """Score all C(n, k) gene combinations and rank by Bliss synergy.

    Uses the **Bliss Independence** model to measure epistasis — the extra
    risk a combination produces beyond what each gene contributes independently.
    severity=0.5 is used by default (midpoint) to avoid sigmoid saturation.

    Args:
        model: Trained EpistasisGNN.
        edge_index: Graph edge index template.
        edge_attr: Graph edge attribute template.
        gene_panel: Gene names.  Defaults to ``GENE_PANEL``.
        severity: Mutation severity for probe variants.  Use 0.4–0.6 to avoid
            ceiling effects that invalidate the synergy calculation.
        top_k: How many results to return (ranked by Bliss synergy descending).
        k: Combination size — 2 for pairs, 3 for triplets.

    Returns:
        List of tuples, each containing:
        ``(gene_tuple, combined_risk, individual_risks, bliss_expected, bliss_synergy)``
        sorted by ``bliss_synergy`` descending.

        ``gene_tuple``       — tuple of k gene names
        ``combined_risk``    — GNN score with all k genes mutated
        ``individual_risks`` — list of k individual-gene scores
        ``bliss_expected``   — expected risk under independence
        ``bliss_synergy``    — combined_risk − bliss_expected
                               (positive = true epistasis)
    """
    if gene_panel is None:
        gene_panel = GENE_PANEL

    # Cache individual risks to avoid redundant GNN calls
    individual_cache: dict[str, float] = {}
    for gene in gene_panel:
        individual_cache[gene] = _risk_for_genes(
            model, [gene], edge_index, edge_attr, severity
        )

    results: list[tuple] = []

    for combo in itertools.combinations(gene_panel, k):
        combined_risk = _risk_for_genes(
            model, list(combo), edge_index, edge_attr, severity
        )
        ind_risks = [individual_cache[g] for g in combo]
        expected  = _bliss_expected(ind_risks)
        synergy   = combined_risk - expected

        # Flag if this pair is in the known epistasis reference set
        is_known = (
            k == 2 and frozenset(combo) in KNOWN_EPISTATIC_PAIRS
        )

        results.append((combo, combined_risk, ind_risks, expected, synergy, is_known))

    results.sort(key=lambda r: r[4], reverse=True)   # sort by Bliss synergy
    return results[:top_k]


def build_synergy_matrix(
    model: EpistasisGNN,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    gene_panel: Optional[list[str]] = None,
    severity: float = 0.5,
) -> np.ndarray:
    """Compute the full pairwise Bliss synergy matrix.

    Returns an (n_genes × n_genes) matrix where entry [i, j] is the Bliss
    synergy between gene i and gene j.  The diagonal is zero (a gene with
    itself).

    Args:
        model: Trained EpistasisGNN.
        edge_index: Graph edge index template.
        edge_attr: Graph edge attribute template.
        gene_panel: Gene names.
        severity: Probe severity (use 0.4–0.6 to avoid ceiling effects).

    Returns:
        Symmetric float32 numpy array of shape ``(n, n)``.
    """
    if gene_panel is None:
        gene_panel = GENE_PANEL

    n = len(gene_panel)
    matrix = np.zeros((n, n), dtype=np.float32)

    individual_risks = {
        g: _risk_for_genes(model, [g], edge_index, edge_attr, severity)
        for g in gene_panel
    }

    for i, gene_a in enumerate(gene_panel):
        for j, gene_b in enumerate(gene_panel):
            if i >= j:
                continue
            combined = _risk_for_genes(
                model, [gene_a, gene_b], edge_index, edge_attr, severity
            )
            expected = _bliss_expected([individual_risks[gene_a], individual_risks[gene_b]])
            synergy  = float(combined - expected)
            matrix[i, j] = synergy
            matrix[j, i] = synergy

    return matrix


# ---------------------------------------------------------------------------
# Method 3: Attention weight extraction
# ---------------------------------------------------------------------------

def get_attention_weights(
    model: EpistasisGNN,
    data: Data,
    gene_panel: Optional[list[str]] = None,
) -> list[tuple[str, str, float]]:
    """Extract the learned attention weights from Layer 1 (conv1).

    Attention weights show which gene-gene connections the model focused on
    most during the forward pass — a mechanistic explanation of how the
    biological graph topology influenced the prediction.

    Args:
        model: Trained EpistasisGNN.
        data: PyG Data for one patient.
        gene_panel: Gene names.

    Returns:
        List of ``(source_gene, target_gene, avg_attention_weight)`` tuples,
        sorted by weight descending.  Averaged across all attention heads.
    """
    if gene_panel is None:
        gene_panel = GENE_PANEL

    model.eval()
    data_copy = _add_batch(data)

    with torch.no_grad():
        _, (edge_index_out, alpha) = model.conv1(
            data_copy.x,
            data_copy.edge_index,
            edge_attr=data_copy.edge_attr,
            return_attention_weights=True,
        )

    avg_alpha = alpha.mean(dim=1).numpy()

    attention_edges: list[tuple[str, str, float]] = []
    for k in range(edge_index_out.shape[1]):
        src = edge_index_out[0, k].item()
        dst = edge_index_out[1, k].item()
        if src < len(gene_panel) and dst < len(gene_panel):
            attention_edges.append(
                (gene_panel[src], gene_panel[dst], float(avg_alpha[k]))
            )

    attention_edges.sort(key=lambda t: t[2], reverse=True)
    return attention_edges


# ---------------------------------------------------------------------------
# Method 4: Pathway-level importance
# ---------------------------------------------------------------------------

def pathway_importance(
    model: EpistasisGNN,
    data: Data,
    pathways: Optional[dict[str, list[str]]] = None,
) -> dict[str, float]:
    """Risk drop when all genes in each pathway are simultaneously zeroed.

    Works correctly even when individual gene ablation hits the sigmoid ceiling,
    because removing all pathway members at once produces a large enough drop
    to measure reliably.

    Args:
        model: Trained EpistasisGNN.
        data: PyG Data for one patient.
        pathways: ``{pathway_name: [gene_names]}``.  Defaults to ``PATHWAYS``.

    Returns:
        ``{pathway_name: importance}`` sorted descending.
    """
    if pathways is None:
        pathways = PATHWAYS

    baseline = _predict_single(model, data)
    results: dict[str, float] = {}

    for pathway_name, genes in pathways.items():
        copy = data.clone()
        copy.batch = torch.zeros(copy.x.size(0), dtype=torch.long)
        for gene in genes:
            if gene in GENE_TO_IDX:
                copy.x[GENE_TO_IDX[gene]] = torch.zeros(N_FEATURES_PER_GENE)
        model.eval()
        with torch.no_grad():
            results[pathway_name] = baseline - model(copy).item()

    return dict(sorted(results.items(), key=lambda kv: kv[1], reverse=True))
