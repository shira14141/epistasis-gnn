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
evaluation/
  run_evaluation.py      baselines, graph ablations, LOPO, circularity, calibration
  clinvar_validation.py  external check against real ClinVar single-variant data
  results.json           recorded results and seeds for the tables above
tests/
  test_evaluation.py     unit tests for the evaluation harness
best_model.pt            trained model weights
```

## Getting started

```bash
pip install -r requirements.txt   # torch, torch_geometric, networkx, biopython, scikit-learn, pandas, matplotlib
pip install -e .
python scripts/run_pipeline.py
```

By default (`USE_CLINVAR = True` in `scripts/run_pipeline.py`) the demo trains on the NIH ClinVar variant summary, which is downloaded on first run and not stored in the repository. Set it to `False` to train on synthetic data only.

## Evaluation: does the graph actually help?

`evaluation/run_evaluation.py` benchmarks the GAT against no-graph
baselines and graph ablations on the synthetic contrast data that
mirrors `training/epistasis_data.py` (n=2,700, 8.9% positive;
stratified 5-fold CV x 2 repeats, seeds 0 and 1; GAT trained 20
epochs; full numbers and seeds in `evaluation/results.json`).
Reproduce with:

```bash
python evaluation/run_evaluation.py --epochs 20 --n-per-condition 10
```

| Model | CV AUC | CV PR-AUC | Leave-one-pair-out AUC | ECE (out-of-fold) |
|---|---|---|---|---|
| Max severity only | 0.376 ± 0.017 | 0.067 | — | — |
| Logistic regression | 0.955 ± 0.006 | 0.732 | 0.794 | 0.022 |
| Logistic + pairwise products | 1.000 ± 0.000 | 1.000 | 0.816 | 0.003 |
| MLP (64) | 1.000 ± 0.000 | 1.000 | 0.787 | 0.004 |
| GAT (curated graph) | 1.000 ± 0.000 | 1.000 | 0.980 | 0.084 |
| GAT (shuffled edges) | 0.990 ± 0.006 | 0.923 | 0.984 | 0.119 |
| GAT (no edges) | 1.000 ± 0.000 | 1.000 | 1.000 | 0.008 |

Leave-one-pair-out (LOPO) holds out one complementary pair's combined
cases from training and asks whether the model still flags that unseen
combination. For graph models the held-out pair's edge is removed from
the graph before that round (both directions; for the shuffled graph,
after shuffling), so the graph cannot leak the tested combination.
ECE is expected calibration error of the predicted probabilities
(lower is better).

What this shows, honestly:

- **In-distribution, the graph is not necessary.** Every model that can
  represent interactions (logistic + pairwise products, MLP, and all
  three GAT variants) saturates at AUC 1.000 on the synthetic rule.
  Pathway pooling preserves gene identity, so even the no-edges GAT
  can memorise which combinations are positive. "The GNN is accurate"
  is therefore not evidence that the graph helps.
- **Wrong edges do hurt.** Shuffling the graph's endpoints drops CV
  AUC to 0.990 and PR-AUC to 0.923, so the model really is using the
  wiring it is given — for better or worse.
- **Unseen combinations are where architecture matters — but not
  because of the curated edges.** With the held-out pair's edge
  removed from the graph, LOPO AUC for the curated-graph GAT drops
  from 1.000 (the leaky protocol, edge present) to 0.980, still far
  above the no-graph baselines (0.787–0.816). However, the shuffled
  graph scores the same (0.984) and the no-edges GAT is perfect
  (1.000): the generalisation advantage comes from the architecture
  (pathway pooling preserves gene identity, and each gene's propensity
  is learned from its other pairs), not from the specific curated
  wiring. The remaining graph prior is also inherent: the other edges'
  weights come from the same curated knowledge that defined the
  complementary pairs.
- **Ranking is not calibration — but Platt scaling fixes most of
  it.** The curated-graph GAT ranks perfectly yet has raw ECE 0.084
  (class-weighted training inflates probabilities), versus 0.003 for
  logistic + pairwise. Fitting Platt scaling on a held-out
  calibration slice of each training fold (never on test data) cuts
  the GAT's ECE from 0.073 to 0.007 and its Brier score from 0.0417
  to 0.0012 in that protocol (logistic + pairwise: 0.003 → 0.001).
  Until recalibration is applied, outputs should not be read as
  literal disease probabilities.

### Circularity check: change the labelling rule

Training labels come from the generator's own assumptions, so we also
trained on the original rule and tested on a shifted rule (complementary
pair positive only at severity >= 0.50; a single mutation positive at
>= 0.80; same-pathway pair positive at >= 0.65), and vice versa:

| Model | Train original, test original | Train original, test shifted | Train shifted, test original |
|---|---|---|---|
| Logistic regression | 0.956 | 0.555 | 0.796 |
| Logistic + pairwise products | 1.000 | 0.435 | 0.729 |
| MLP (64) | 1.000 | 0.428 | 0.752 |
| GAT (curated graph) | 1.000 | 0.491 | 0.613 |
| GAT (shuffled edges) | 0.995 | 0.384 | 0.490 |
| GAT (no edges) | 1.000 | 0.502 | 0.619 |

Under shifted assumptions every model collapses to roughly chance
(AUC 0.384–0.555). That is the clearest statement of what these
numbers are: the models learn the generator's rule extremely well,
including generalising it to unseen pairs, but that is not clinical
validity. Real validation needs real patient data, which this project
does not have.

### External check: ClinVar (single variants only)

`evaluation/clinvar_validation.py` runs the one external check the
public data actually supports. ClinVar classifies **single variants**,
not patient outcomes for variant pairs, so it cannot serve as an
external test set for the pair model — and it is not used as one here.
What it can check is (a) how much real classified evidence exists for
each panel gene, and (b) whether the generator's per-gene severity
assumptions line up with real ClinVar classifications. Source: NCBI
ClinVar `variant_summary.txt.gz` (file dated 2026-12-15, MD5
`2695614285848a7e59f03cce90280fc3`), GRCh38 rows only; the raw file is
processed locally and not committed. Reproduce with:

```bash
python -m evaluation.clinvar_validation --summary /path/to/variant_summary.txt.gz
```

Coverage across the panel: 80,053 GRCh38 rows — 21,808
Pathogenic/Likely-pathogenic, 21,277 Benign/Likely-benign, 21,415
uncertain significance, 12,958 conflicting and 2,595 other. The
"pathogenic fraction" below is P/LP ÷ (P/LP + B/LB); VUS and
conflicting classifications are excluded from it. "Assumed severity"
is the mean severity at which the synthetic generator probes the gene.

| Gene | ClinVar rows | P/LP | B/LB | Pathogenic fraction | Assumed severity |
|---|---|---|---|---|---|
| BRCA1 | 15,633 | 4,325 | 3,760 | 0.535 | 0.537 |
| BRCA2 | 21,863 | 5,797 | 5,905 | 0.495 | 0.483 |
| TP53 | 3,969 | 1,171 | 1,170 | 0.500 | 0.521 |
| MLH1 | 6,373 | 1,963 | 1,675 | 0.540 | 0.559 |
| MSH2 | 8,266 | 2,199 | 2,289 | 0.490 | 0.533 |
| PTEN | 4,199 | 1,345 | 920 | 0.594 | 0.521 |
| RB1 | 4,751 | 977 | 1,521 | 0.391 | 0.521 |
| VHL | 2,168 | 448 | 591 | 0.431 | 0.521 |
| LDLR | 4,669 | 2,066 | 1,020 | 0.669 | 0.450 |
| PCSK9 | 1,570 | 18 | 602 | 0.029 | 0.450 |
| APOE | 299 | 19 | 119 | 0.138 | 0.563 |
| CFTR | 6,293 | 1,480 | 1,705 | 0.465 | 0.592 |

What this shows, honestly:

- **Coverage is real but uneven.** The cancer-panel genes carry
  thousands of classified variants each, while APOE has only 299 rows
  (138 classified P/LP or B/LB) and PCSK9 only 18 P/LP variants — real
  evidence for parts of the panel is thin.
- **The generator's severity assumptions do not track ClinVar.** The
  Spearman rank correlation between assumed severity and the ClinVar
  pathogenic fraction across the 12 genes is ρ = −0.089 (p = 0.78) —
  effectively no relationship. The gene with the highest real
  pathogenic fraction, LDLR (0.669), is probed at the joint-lowest
  assumed severity, and PCSK9's classified variants are almost all
  benign (fraction 0.029) at the same assumed severity. With n = 12
  this is a coarse check, and the fraction also reflects which
  variants get submitted to ClinVar (ascertainment), not a gene's
  population-level pathogenicity — but there is no support here for
  treating the generator's per-gene severities as empirically
  calibrated.
- **What this does not prove:** anything about pairs. No public
  dataset used here links variant *combinations* in a patient to a
  clinical outcome, so the synergy/redundancy claims of the pair model
  remain validated only against the generator's own assumptions. A
  real external test still requires patient-level data with variant
  pairs and outcomes.

## Limitations

- Research and learning project, not a clinical tool.
- A 12-gene panel and literature-based interaction weights. Real epistasis spans thousands of genes.
- Training relies partly on synthetic patients, so learned synergies reflect the biological assumptions encoded in the data generator. The evaluation above quantifies this: under a shifted labelling rule, AUC collapses to roughly chance.
- The curated graph's edge weights come from the same curated knowledge that defined the complementary pairs. The LOPO protocol removes the tested pair's edge, but the remaining graph is still prior knowledge, not de-novo discovery.
- Predicted probabilities are not calibrated out of the box (raw ECE 0.084 out-of-fold for the curated-graph GAT); Platt scaling fitted on held-out data reduces this to 0.007, but until it is applied, do not read outputs as literal disease risks.
- External validation is only partial. All model evaluation data is synthetic. A ClinVar check at the single-variant level has been run (see "External check: ClinVar" above): it confirms panel coverage but finds no correlation (Spearman ρ = −0.089) between the generator's per-gene severity assumptions and real ClinVar pathogenic fractions. ClinVar does not label variant pairs in patients, so the pair model itself still has no external validation; that requires patient-level data with variant pairs and clinical outcomes, which this project does not have.
- DNA input assumes coding sequences aligned to the reference protein. Non-coding and structural variants are out of scope.

## Tech stack

Python · PyTorch · PyTorch Geometric (GAT) · NetworkX · Biopython · scikit-learn · pandas · NumPy · Matplotlib
