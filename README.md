# 🧬 Epistasis-GNN: combinatorial genetic disease risk with Graph Neural Networks

Most genetic risk tools score mutations one at a time. Real disease risk often depends on **combinations**: a mild mutation in *BRCA1* may be harmless on its own but dangerous together with a mutation in *TP53* (positive epistasis). Two mutations in the same repair step, such as *MLH1* and *MSH2*, can add almost nothing beyond either one alone (redundancy).

This project models a patient's genome as a **gene-interaction graph** and uses a **Graph Attention Network** to predict disease risk. It then ranks which gene combinations drive that risk, measured against a Bliss Independence baseline.

![Gene interaction graph](docs/images/gene_interaction_graph.png)

## What it does

1. **Takes raw DNA coding sequences** per gene, translates them to protein with biological validation (start/stop codons, frameshifts), and finds amino-acid changes against reference sequences.
2. **Scores each mutation's severity** from NIH ClinVar clinical significance and review status.
3. **Builds a patient graph**: 12 gene nodes, each with 5 features, connected by weighted, literature-based biological interactions.
4. **Predicts disease risk** with a 2-layer GAT and pathway-level pooling.
5. **Explains the prediction**: gene importance sweeps, pathway importance, attention weights, and Bliss synergy for every gene pair and triplet.
6. **Estimates offspring risk for a couple** with a Monte Carlo simulation of Mendelian inheritance.

## Gene panel

| Gene | Condition | Pathway |
|---|---|---|
| BRCA1, BRCA2 | Hereditary breast / ovarian cancer | DNA repair (homologous recombination) |
| TP53 | Li-Fraumeni syndrome | DNA-damage checkpoint |
| MLH1, MSH2 | Lynch syndrome | Mismatch repair |
| PTEN | Cowden syndrome | Tumour suppression (PI3K) |
| RB1 | Retinoblastoma | Tumour suppression (cell cycle) |
| VHL | Von Hippel-Lindau syndrome | Tumour suppression (HIF) |
| LDLR, PCSK9 | Familial hypercholesterolaemia | Cholesterol |
| APOE | Alzheimer's risk | Cholesterol / lipid metabolism |
| CFTR | Cystic fibrosis | Chloride channel |

Inheritance mode, Knudson two-hit status and penetrance for each gene are kept in a single config file (`src/genomic_risk/config.py`).

## Architecture

```
Raw DNA per gene
   │  translate + validate            (data/dna.py)
   ▼
Amino-acid differences vs reference   (pipeline.py)
   │  ClinVar severity scoring        (data/clinvar.py)
   ▼
MutationProfile ──► 12 × 5 feature matrix   (data/features.py)
   │  gene-interaction graph          (graph/builder.py, graph/converter.py)
   ▼
GATConv 5→32×4 heads ─ LayerNorm ─ ELU ─ Dropout   (+ EdgeDropout in training)
GATConv 128→32 ─ LayerNorm ─ ELU
   │  pathway pooling (one vector per pathway, concatenated)
   ▼
MLP → 64 → 16 → 1 → sigmoid = P(disease)
   │
   ▼
Explainability: gene/pathway importance, attention, Bliss synergy ranking
```

### Node features (per gene)

| # | Feature |
|---|---|
| 0 | Gene carries any mutation (0/1) |
| 1 | Mean severity of its mutations |
| 2 | Normalised mutation count |
| 3 | Severity of the worst mutation |
| 4 | Zygosity proxy: 0 wild type, 0.5 one hit, 1.0 two hits (encodes Knudson's two-hit hypothesis) |

## Key design decisions

- **EdgeDropout.** Edge weights are randomly zeroed during training. Without this, the model can reach low loss from node features alone and ignore the graph, which defeats the point of modelling interactions.
- **Pathway pooling instead of global mean pooling.** Each biological pathway gets its own pooled vector, so "DNA repair disrupted" and "cholesterol pathway disrupted" stay separate signals for the classifier.
- **Interaction weights inside attention.** `GATConv(edge_dim=1)` feeds the biological interaction strength into the attention coefficients.
- **Epistasis-aware training data.** ClinVar labels alone only teach "high severity = sick". A synthetic dataset (`training/epistasis_data.py`) adds probe patients that explicitly show combination effects.
- **Bliss Independence for synergy.** Synergy = observed combined risk − (1 − (1 − pA)(1 − pB)). Positive values mean the combination is more dangerous than independent effects; negative values mean redundancy.
- **Training.** Focal loss for class imbalance, gradient clipping, ReduceLROnPlateau, AUC-ROC monitoring and early stopping with best-model checkpointing (`training/trainer.py`).

## Couple risk calculator

`clinical/couple_calculator.py` converts each parent's profile into a per-gene allele dosage, simulates many offspring with Mendelian segregation (each parent passes one copy of each gene), scores every simulated child with the trained model, and reports the offspring risk distribution.

![Offspring risk distribution](docs/images/couple_risk.png)

## Results and visualisations

| | |
|---|---|
| ![Training curves](docs/images/training_curves.png) | ![Synergy heatmap](docs/images/synergy_heatmap.png) |
| Training loss and test AUC | Pairwise Bliss synergy |
| ![Gene sensitivity sweep](docs/images/gene_sensitivity_sweep.png) | ![Top combinations](docs/images/combination_bars.png) |
| Risk vs. severity per gene | Top pairs and triplets by synergy |

## Project structure

```
src/genomic_risk/
  config.py              gene panel, metadata, feature and scoring constants
  pipeline.py            raw DNA → mutations → risk + dangerous combinations
  data/                  DNA translation, ClinVar parsing, feature engineering, data models
  graph/                 interaction graph and conversion to PyTorch Geometric
  models/gnn.py          EpistasisGNN (GAT + pathway pooling)
  training/              synthetic + epistasis data, training loop
  analysis/              explainability and Bliss synergy
  clinical/              couple (offspring) risk calculator
scripts/
  run_pipeline.py        end-to-end demo that produces all plots
  validate_gene_pairs.py biological validation of every connected gene pair
  test_dna_input.py      DNA-input demo on two patients
  test_15_patients.py    DNA-input validation on 15 synthetic patients
best_model.pt            trained model weights
```

## Getting started

```bash
pip install -r requirements.txt   # torch, torch_geometric, networkx, biopython, scikit-learn, pandas, matplotlib
pip install -e .
python scripts/run_pipeline.py
```

By default (`USE_CLINVAR = True` in `scripts/run_pipeline.py`) the demo trains on the NIH ClinVar variant summary, which is downloaded on first run and not stored in the repository. Set it to `False` to train on synthetic data only.

## Limitations

- Research and learning project, not a clinical tool.
- A 12-gene panel and literature-based interaction weights. Real epistasis spans thousands of genes.
- Training relies partly on synthetic patients, so learned synergies reflect the biological assumptions encoded in the data generator.
- DNA input assumes coding sequences aligned to the reference protein. Non-coding and structural variants are out of scope.

## Tech stack

Python · PyTorch · PyTorch Geometric (GAT) · NetworkX · Biopython · scikit-learn · pandas · NumPy · Matplotlib
