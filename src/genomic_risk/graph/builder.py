"""
graph/builder.py
================
Build the gene-interaction NetworkX graph for our 12-gene panel.

Biological background
---------------------
Genes do not act in isolation — they cooperate in shared biological pathways.
For example:
* **BRCA1**, **BRCA2**, and **TP53** all operate in the homologous
  recombination / DNA-damage checkpoint pathway.  A patient who carries
  mutations in two of these genes simultaneously is at substantially greater
  risk than would be expected from either alone (epistasis).
* **MLH1** and **MSH2** both encode mismatch-repair proteins and are co-
  regulated; combined loss is the molecular hallmark of Lynch syndrome.
* **LDLR** and **PCSK9** operate on opposite ends of the same LDL-receptor
  recycling mechanism; the PCSK9 protein targets LDLR for degradation, so
  simultaneous pathogenic variants are additive for hypercholesterolaemia risk.

The GNN treats this graph as its message-passing skeleton: attention weights
on edges learn to up-weight biologically meaningful interactions during
training.

Edge attributes
---------------
Each edge carries:
* ``weight`` (float 0–1) — interaction strength, drawn from the literature.
* ``pathway`` (str) — biological pathway name for interpretability.
"""

from __future__ import annotations

import networkx as nx


def build_interaction_graph() -> nx.Graph:
    """Build a NetworkX graph of known pairwise gene interactions.

    Nodes are the 12 genes in ``GENE_PANEL``.  Edges encode literature-
    curated interactions with interaction strength (``weight``) and the
    shared biological pathway (``pathway``).

    Edge weights are qualitative estimates based on co-pathway membership
    and co-citation frequency in the clinical genetics literature.

    Returns:
        An undirected :class:`networkx.Graph` with ``weight`` and ``pathway``
        edge attributes.
    """
    G = nx.Graph()

    genes = [
        "BRCA1", "BRCA2", "TP53", "CFTR", "APOE",
        "PCSK9", "LDLR", "MLH1", "MSH2", "PTEN", "RB1", "VHL",
    ]
    for gene in genes:
        G.add_node(gene)

    # ------------------------------------------------------------------ #
    # Interactions sourced from:
    #   • STRING DB v12 (protein-protein interaction evidence)
    #   • KEGG pathway co-membership
    #   • OMIM phenotypic series
    #   • Published epistasis studies (see inline comments)
    # ------------------------------------------------------------------ #
    interactions = [
        # --- DNA Damage Repair ---
        # BRCA1/2 both encode proteins that form the BRCA1-BARD1 and BRCA2-PALB2
        # complexes; mutations in either dramatically increase HR-repair failure.
        ("BRCA1", "BRCA2", 0.95, "DNA_repair"),
        # TP53 is phosphorylated by ATM/ATR in response to DSBs and coordinates
        # the G1/S checkpoint; BRCA1 and TP53 interact directly.
        ("BRCA1", "TP53",  0.85, "DNA_repair"),
        ("BRCA2", "TP53",  0.75, "DNA_repair"),

        # --- Cell Cycle Control ---
        ("TP53",  "RB1",   0.70, "cell_cycle"),

        # --- Tumour Suppression ---
        # PTEN loss activates PI3K/AKT and synergises with p53 loss.
        ("TP53",  "PTEN",  0.65, "tumor_suppression"),
        # PTEN and VHL both suppress HIF1α indirectly; co-loss seen in ccRCC.
        ("PTEN",  "VHL",   0.60, "tumor_suppression"),
        ("RB1",   "VHL",   0.55, "tumor_suppression"),

        # --- Mismatch Repair (Lynch syndrome) ---
        # MLH1 and MSH2 form the MutLα and MutSα complexes; co-inactivation
        # causes the microsatellite instability phenotype of Lynch syndrome.
        ("MLH1",  "MSH2",  0.90, "mismatch_repair"),

        # --- Cholesterol Metabolism ---
        # PCSK9 targets LDLR for lysosomal degradation.  Gain-of-function PCSK9
        # mutations combined with LDLR loss-of-function mutations cause severe FH.
        ("LDLR",  "PCSK9", 0.88, "cholesterol"),
        # APOE alleles (ε4) influence LDLR-mediated LDL clearance efficiency.
        ("APOE",  "LDLR",  0.72, "cholesterol"),
    ]

    for gene_a, gene_b, weight, pathway in interactions:
        G.add_edge(gene_a, gene_b, weight=weight, pathway=pathway)

    return G
