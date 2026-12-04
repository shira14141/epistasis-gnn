"""
scripts/run_pipeline.py
=======================
End-to-end demonstration of the genomic-risk pipeline.

Usage::

    python scripts/run_pipeline.py

Plots produced
--------------
1. Gene Interaction Graph
2. Training Loss + Test AUC curves
3. Gene Sensitivity Sweep (risk vs. severity for each gene individually)
4. Epistasis Synergy Heatmap (Bliss Independence model, severity=0.5)
5. Top Pairwise Combinations ranked by Bliss synergy
6. Top Triplet Combinations ranked by Bliss synergy
7. Offspring Risk Distribution (couple calculator)

Set ``USE_CLINVAR = True`` to train on real NIH ClinVar data instead of
synthetic data (downloads ~100 MB on first run, cached afterwards).
"""

from __future__ import annotations

import os
import logging
import random

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from genomic_risk.analysis.explainability import (
    build_synergy_matrix,
    find_dangerous_combinations,
    mutation_importance,
    mutation_importance_sweep,
    pathway_importance,
)
from genomic_risk.clinical.couple_calculator import calculate_couple_risk
from genomic_risk.config import GENE_PANEL, KNOWN_EPISTATIC_PAIRS
from genomic_risk.data.models import MutationProfile, SingleMutation
from genomic_risk.graph.builder import build_interaction_graph
from genomic_risk.graph.converter import networkx_to_pyg_template, profile_to_pyg_data
from genomic_risk.models.gnn import EpistasisGNN
from genomic_risk.training.epistasis_data import generate_epistasis_dataset
from genomic_risk.training.synthetic import generate_synthetic_patient
from genomic_risk.training.trainer import TrainingConfig, train

IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

# ── Configuration ──────────────────────────────────────────────────────────────
USE_CLINVAR = True
SEED        = 42
N_PER_CLASS = 500

# Severity used for ALL combinatorics probes.
# 0.3 chosen for real ClinVar data: low enough that individual gene risks stay
# in the 5–20 % range so Bliss can detect super-additivity.  0.5 saturates
# individual scores to 40–45 %, making all combinations appear antagonistic.
PROBE_SEVERITY = 0.3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Plotting helpers ───────────────────────────────────────────────────────────

def plot_gene_graph(gene_graph: nx.Graph) -> None:
    """Gene interaction graph with pathway colour coding."""
    pathway_colours = {
        "DNA_repair":         "#E74C3C",
        "cell_cycle":         "#E67E22",
        "tumor_suppression":  "#9B59B6",
        "mismatch_repair":    "#2ECC71",
        "cholesterol":        "#3498DB",
    }
    pos = nx.spring_layout(gene_graph, seed=42, k=2.2)
    plt.figure(figsize=(13, 8))
    plt.title("Gene Interaction Graph — 12-Gene Panel", fontsize=14, fontweight="bold", pad=16)

    edge_groups: dict[str, list] = {}
    for u, v, data in gene_graph.edges(data=True):
        pw = data.get("pathway", "other")
        edge_groups.setdefault(pw, []).append((u, v))

    for pw, edges in edge_groups.items():
        nx.draw_networkx_edges(gene_graph, pos, edgelist=edges,
                               width=2.0, edge_color=pathway_colours.get(pw, "#95A5A6"), alpha=0.75)

    nx.draw_networkx_nodes(gene_graph, pos, node_size=1600, node_color="#F0F3F4",
                           edgecolors="#2C3E50", linewidths=1.5)
    nx.draw_networkx_labels(gene_graph, pos, font_size=9, font_weight="bold")

    edge_weight_labels = {
        (u, v): f"{data['weight']:.2f}"
        for u, v, data in gene_graph.edges(data=True)
    }
    nx.draw_networkx_edge_labels(
        gene_graph, pos,
        edge_labels=edge_weight_labels,
        font_size=8,
        font_color="#2C3E50",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
    )

    legend_handles = [
        mpatches.Patch(color=c, label=pw.replace("_", " ").title())
        for pw, c in pathway_colours.items()
    ]
    plt.legend(handles=legend_handles, loc="upper left", fontsize=9, title="Pathway")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "gene_interaction_graph.png"), dpi=150)
    plt.show()


def plot_training_curves(result) -> None:
    """Training loss and test AUC side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Progress", fontsize=14, fontweight="bold")

    axes[0].plot(range(1, len(result.train_losses) + 1), result.train_losses,
                 color="#2196F3", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].set_title("Training Loss", fontweight="bold")
    axes[0].grid(alpha=0.3)

    if result.test_aucs:
        auc_epochs, auc_values = zip(*result.test_aucs)
        axes[1].plot(auc_epochs, auc_values, color="#4CAF50", linewidth=2,
                     marker="o", markersize=4, label="Test AUC")
        axes[1].axhline(y=0.5, color="red", linestyle="--", alpha=0.6, label="Random (0.5)")
        axes[1].axvline(x=result.best_epoch, color="orange", linestyle=":",
                        linewidth=1.5, label=f"Best epoch ({result.best_epoch})")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("AUC-ROC")
        axes[1].set_title("Test AUC over Training", fontweight="bold")
        axes[1].set_ylim(0.4, 1.05)
        axes[1].legend(fontsize=9)
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "training_curves.png"), dpi=150)
    plt.show()


def plot_sensitivity_sweep(sweep: dict[str, list[float]], severities: list[float]) -> None:
    """Risk vs. severity for each gene — the ceiling-effect-free importance view."""
    # Group genes by their max risk to separate high-impact from low-impact
    high_genes = sorted(sweep, key=lambda g: max(sweep[g]), reverse=True)[:6]
    low_genes  = [g for g in GENE_PANEL if g not in high_genes]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Gene Sensitivity Sweep\n(Risk vs. Mutation Severity — single-gene probes)",
                 fontsize=13, fontweight="bold")

    colours = plt.cm.tab10(np.linspace(0, 1, 6))

    for ax, genes, title in [
        (axes[0], high_genes, "Top-6 Most Influential Genes"),
        (axes[1], low_genes,  "Remaining Genes"),
    ]:
        for i, gene in enumerate(genes):
            colour = colours[i % len(colours)]
            ax.plot(severities, sweep[gene], marker="o", markersize=4,
                    linewidth=2, label=gene, color=colour)
        ax.set_xlabel("Mutation Severity", fontsize=11)
        ax.set_ylabel("Predicted Disease Risk", fontsize=11)
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, linewidth=1)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "gene_sensitivity_sweep.png"), dpi=150)
    plt.show()


def plot_synergy_heatmap(synergy_matrix: np.ndarray, gene_panel: list[str]) -> None:
    """Bliss Independence pairwise synergy heatmap."""
    n = len(gene_panel)
    fig, ax = plt.subplots(figsize=(11, 9))

    # Symmetric colour scale centred on zero; values ~[-0.2, +0.2] expected
    vmax = max(0.05, float(np.abs(synergy_matrix).max()))
    im = ax.imshow(synergy_matrix * 100, cmap="RdYlGn", vmin=-vmax * 100, vmax=vmax * 100)
    plt.colorbar(im, ax=ax, label="Bliss Synergy (%)")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(gene_panel, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(gene_panel, fontsize=9)

    for i in range(n):
        for j in range(n):
            if i != j and abs(synergy_matrix[i, j]) > 0.001:
                val = synergy_matrix[i, j] * 100
                ax.text(j, i, f"{val:+.1f}", ha="center", va="center",
                        fontsize=7, color="black")

    # Highlight known epistatic pairs with a border
    for fs in KNOWN_EPISTATIC_PAIRS:
        pair = list(fs)
        if len(pair) == 2 and pair[0] in gene_panel and pair[1] in gene_panel:
            i, j = gene_panel.index(pair[0]), gene_panel.index(pair[1])
            for (ri, rj) in [(i, j), (j, i)]:
                ax.add_patch(plt.Rectangle(
                    (rj - 0.5, ri - 0.5), 1, 1,
                    fill=False, edgecolor="blue", linewidth=2.5, linestyle="--"
                ))

    ax.set_title(
        f"Epistasis Synergy Heatmap — Bliss Independence Model (severity={PROBE_SEVERITY})\n"
        "Green = dangerous synergy  |  Red = antagonistic  |  Blue border = known epistatic pair",
        fontweight="bold", fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "synergy_heatmap.png"), dpi=150)
    plt.show()


def plot_combination_bars(
    pairs: list[tuple],
    triplets: list[tuple],
) -> None:
    """Bar charts of top-15 pairs and triplets ranked by Bliss synergy."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 7))
    fig.suptitle(f"Top Gene Combinations by Bliss Synergy (probe severity={PROBE_SEVERITY})",
                 fontsize=13, fontweight="bold")

    for ax, combos, label in [
        (axes[0], pairs[:15],    "Pairwise"),
        (axes[1], triplets[:15], "Triplet"),
    ]:
        labels    = [" + ".join(c[0]) for c in combos]
        synergies = [c[4] * 100 for c in combos]
        combined  = [c[1] * 100 for c in combos]
        known     = [c[5] if len(c) > 5 else False for c in combos]

        n_pos = sum(1 for s in synergies if s > 0)
        n_neg = len(synergies) - n_pos
        subtitle = (
            f"{n_pos} synergistic  |  {n_neg} antagonistic"
            if n_pos > 0
            else f"all {n_neg} antagonistic at this severity"
        )

        colours = ["#27AE60" if s > 0 else "#E74C3C" for s in synergies]
        bars = ax.barh(labels[::-1], synergies[::-1], color=colours[::-1], alpha=0.85)

        for bar, is_known in zip(bars, known[::-1]):
            if is_known:
                bar.set_edgecolor("navy")
                bar.set_linewidth(2.5)

        ax.axvline(x=0, color="black", linewidth=0.9)
        ax.set_xlabel("Bliss Synergy (%)")
        ax.set_title(f"Top-15 {label} Combinations\n{subtitle}", fontweight="bold")
        ax.grid(alpha=0.3, axis="x")

        # Annotation: right of bar for positive, left for negative
        x_range = ax.get_xlim()[1] - ax.get_xlim()[0]
        pad = x_range * 0.01
        for bar, comb_r in zip(bars, combined[::-1]):
            w = bar.get_width()
            if w >= 0:
                ax.text(w + pad, bar.get_y() + bar.get_height() / 2,
                        f"risk={comb_r:.0f}%", va="center", ha="left",
                        fontsize=7, color="#333")
            else:
                ax.text(w - pad, bar.get_y() + bar.get_height() / 2,
                        f"risk={comb_r:.0f}%", va="center", ha="right",
                        fontsize=7, color="#333")

    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "combination_bars.png"), dpi=150)
    plt.show()


def plot_couple_risk(risk_result) -> None:
    """Offspring risk distribution histogram."""
    plt.figure(figsize=(10, 5))
    plt.hist(risk_result.risk_distribution, bins=50, color="#FF6B6B", alpha=0.75, edgecolor="white")
    plt.axvline(risk_result.mean_risk, color="darkred", linestyle="--", linewidth=2,
                label=f"Mean: {risk_result.mean_risk * 100:.1f}%")
    plt.axvline(risk_result.p5,  color="green",  linestyle=":", linewidth=2,
                label=f"P5: {risk_result.p5 * 100:.1f}%")
    plt.axvline(risk_result.p95, color="orange", linestyle=":", linewidth=2,
                label=f"P95: {risk_result.p95 * 100:.1f}%")
    plt.xlabel("Predicted Disease Risk", fontsize=12)
    plt.ylabel("Simulated Offspring Count", fontsize=12)
    plt.title("Offspring Risk Distribution (5 000 Monte Carlo Simulations)", fontsize=13)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "couple_risk.png"), dpi=150)
    plt.show()


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # ── Step 1: Gene interaction graph ────────────────────────────────────────
    logger.info("Building gene interaction graph…")
    gene_graph = build_interaction_graph()
    edge_index, edge_attr = networkx_to_pyg_template(gene_graph)
    logger.info("Graph: %d nodes, %d edges", gene_graph.number_of_nodes(), gene_graph.number_of_edges())
    plot_gene_graph(gene_graph)

    # ── Step 2: Dataset ───────────────────────────────────────────────────────
    if USE_CLINVAR:
        from genomic_risk.data.clinvar import (
            build_severity_lookup, build_variant_pools,
            download_clinvar, generate_clinvar_patient, load_clinvar_panel,
        )
        clinvar_path = download_clinvar()
        clinvar_df   = load_clinvar_panel(clinvar_path)
        severity_lookup, _ = build_severity_lookup(clinvar_df)
        pathogenic_pool, benign_pool, uncertain_pool = build_variant_pools(clinvar_df)

        logger.info("Building ClinVar dataset (%d per class)…", N_PER_CLASS)
        dataset = []
        for i in range(N_PER_CLASS):
            sick    = generate_clinvar_patient(f"SICK_{i:03d}", True, pathogenic_pool, benign_pool, uncertain_pool)
            healthy = generate_clinvar_patient(f"HEALTHY_{i:03d}", False, pathogenic_pool, benign_pool, uncertain_pool)
            dataset.append(profile_to_pyg_data(sick,    edge_index, edge_attr, label=1.0, severity_lookup=severity_lookup))
            dataset.append(profile_to_pyg_data(healthy, edge_index, edge_attr, label=0.0, severity_lookup=severity_lookup))
    else:
        logger.info("Generating %d synthetic patients per class…", N_PER_CLASS)
        dataset = []
        for i in range(N_PER_CLASS):
            sick    = generate_synthetic_patient(f"SICK_{i:03d}",    is_sick=True)
            healthy = generate_synthetic_patient(f"HEALTHY_{i:03d}", is_sick=False)
            dataset.append(profile_to_pyg_data(sick,    edge_index, edge_attr, label=1.0))
            dataset.append(profile_to_pyg_data(healthy, edge_index, edge_attr, label=0.0))

    # Add epistasis-specific training examples.
    # These teach the model that complementary gene pairs at moderate severity
    # are dangerous (label=1) while each gene alone or same-pathway pairs are not.
    # This fills the 0.35–0.55 severity gap that ClinVar data leaves empty.
    epistasis_examples = generate_epistasis_dataset(edge_index, edge_attr, seed=SEED)
    logger.info("Epistasis training examples: %d", len(epistasis_examples))

    random.shuffle(dataset)
    split = int(0.8 * len(dataset))
    clinvar_train = dataset[:split]          # real patients only — used for warmup
    test_data     = dataset[split:]
    train_data    = clinvar_train + epistasis_examples   # full mix for main training
    logger.info("Dataset: %d train (%d ClinVar + %d epistasis), %d test",
                len(train_data), len(clinvar_train), len(epistasis_examples), len(test_data))

    # ── Step 3: Train ─────────────────────────────────────────────────────────
    from genomic_risk.config import N_FEATURES_PER_GENE
    model  = EpistasisGNN(in_channels=N_FEATURES_PER_GENE, hidden_channels=32, heads=4)
    config = TrainingConfig(n_epochs=150, batch_size=16, seed=SEED,
                            curriculum_warmup_epochs=30)
    # warmup_data = real ClinVar patients only.  The trainer uses this for the
    # first 30 epochs so the model learns sick/healthy discrimination before
    # the full synthetic epistasis corpus is introduced.
    result = train(model, train_data, test_data, config, warmup_data=clinvar_train)
    logger.info("Best AUC: %.4f at epoch %d", result.best_auc, result.best_epoch)
    plot_training_curves(result)

    # ── Step 4: Gene sensitivity sweep ────────────────────────────────────────
    logger.info("Running gene sensitivity sweep…")
    severities = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    sweep = mutation_importance_sweep(model, edge_index, edge_attr, severities=severities)
    plot_sensitivity_sweep(sweep, severities)

    # ── Step 5: Ablation on sample patient ────────────────────────────────────
    sample_profile = MutationProfile(patient_id="DEMO_P001")
    sample_profile.add_mutation(SingleMutation("BRCA1", 34,  "E", "K", severity=0.85))
    sample_profile.add_mutation(SingleMutation("TP53",  248, "R", "W", severity=0.90))
    sample_data = profile_to_pyg_data(sample_profile, edge_index, edge_attr)

    print("\n" + "=" * 62)
    print("EXPLAINABILITY — Sample Patient P001 (BRCA1 + TP53 mutations)")
    print("=" * 62)

    importances = mutation_importance(model, sample_data)
    print("\nGene Importance (patient ablation):")
    for gene, score in importances.items():
        bar = "#" * int(abs(score) * 40)
        direction = "^ risk" if score > 0 else "v risk"
        print(f"  {gene:8s}  {score:+.4f}  {direction}  {bar}")

    path_imp = pathway_importance(model, sample_data)
    print("\nPathway Importance (simultaneous ablation):")
    for pathway, score in path_imp.items():
        print(f"  {pathway:22s}  {score:+.4f}")

    # ── Step 6: Pairwise + triplet combinatorics ──────────────────────────────
    logger.info("Computing pairwise Bliss synergy (severity=%.1f)…", PROBE_SEVERITY)
    pairs = find_dangerous_combinations(
        model, edge_index, edge_attr, severity=PROBE_SEVERITY, top_k=66, k=2
    )

    logger.info("Computing triplet Bliss synergy…")
    triplets = find_dangerous_combinations(
        model, edge_index, edge_attr, severity=PROBE_SEVERITY, top_k=220, k=3
    )

    print("\nTop-10 Pairwise Combinations (Bliss Synergy):")
    print(f"  {'Genes':22s} | {'Combined':>10s} | {'Expected':>10s} | {'Synergy':>10s} | Known?")
    print("  " + "-" * 70)
    for combo, comb_r, _, exp, syn, is_known in pairs[:10]:
        flag = " ★" if is_known else "  "
        print(f"  {' + '.join(combo):22s} | {comb_r*100:>9.1f}% | {exp*100:>9.1f}% | {syn*100:>+9.2f}%{flag}")

    print("\nTop-10 Triplet Combinations (Bliss Synergy):")
    print(f"  {'Genes':34s} | {'Combined':>10s} | {'Expected':>10s} | {'Synergy':>10s}")
    print("  " + "-" * 75)
    for row in triplets[:10]:
        combo, comb_r, exp, syn = row[0], row[1], row[3], row[4]
        print(f"  {' + '.join(combo):34s} | {comb_r*100:>9.1f}% | {exp*100:>9.1f}% | {syn*100:>+9.2f}%")

    # ── Step 7: Synergy heatmap ───────────────────────────────────────────────
    logger.info("Building synergy heatmap…")
    syn_matrix = build_synergy_matrix(model, edge_index, edge_attr, severity=PROBE_SEVERITY)
    plot_synergy_heatmap(syn_matrix, GENE_PANEL)
    plot_combination_bars(pairs, triplets)

    # ── Step 8: Couple calculator ─────────────────────────────────────────────
    parent_a = MutationProfile(patient_id="Parent_A")
    parent_a.add_mutation(SingleMutation("BRCA1", 34,  "E", "K", severity=0.85))
    parent_a.add_mutation(SingleMutation("TP53",  248, "R", "W", severity=0.90))

    parent_b = MutationProfile(patient_id="Parent_B")
    parent_b.add_mutation(SingleMutation("BRCA2", 101, "V", "L", severity=0.45))

    risk_result = calculate_couple_risk(
        parent_a, parent_b, model, edge_index, edge_attr, n_simulations=5_000
    )
    print("\n" + "=" * 62)
    print("COUPLE RISK CALCULATOR")
    print("=" * 62)
    print(risk_result)
    plot_couple_risk(risk_result)


if __name__ == "__main__":
    main()
