"""
config.py
=========
Central configuration for the genomic-risk package.

All constants shared across modules live here — changing the gene panel,
feature dimensions, or scoring weights requires editing exactly one file.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Gene panel
# ---------------------------------------------------------------------------
GENE_PANEL: list[str] = [
    "BRCA1",   # Hereditary breast/ovarian cancer — DNA-damage repair
    "BRCA2",   # Hereditary breast/ovarian cancer — DNA-damage repair
    "TP53",    # Li-Fraumeni syndrome; universal tumour-suppressor
    "CFTR",    # Cystic fibrosis — chloride-channel regulator
    "APOE",    # Alzheimer's risk; lipid metabolism
    "PCSK9",   # Familial hypercholesterolaemia — LDL-receptor regulation
    "LDLR",    # Familial hypercholesterolaemia — LDL receptor
    "MLH1",    # Lynch syndrome — mismatch-repair
    "MSH2",    # Lynch syndrome — mismatch-repair
    "PTEN",    # Cowden syndrome — tumour suppressor / PI3K pathway
    "RB1",     # Retinoblastoma — cell-cycle checkpoint
    "VHL",     # Von Hippel-Lindau syndrome — HIF-pathway regulation
]

GENE_TO_IDX: dict[str, int] = {gene: idx for idx, gene in enumerate(GENE_PANEL)}

# ---------------------------------------------------------------------------
# Gene biological metadata
# ---------------------------------------------------------------------------
# Used by the couple calculator (inheritance-aware risk) and the synthetic
# data generator (two-hit model, co-occurrence correlations).
#
# Fields:
#   inheritance : "autosomal_dominant" | "autosomal_recessive" | "codominant"
#   two_hit     : True if BOTH alleles must be inactivated for disease
#                 (Knudson two-hit hypothesis — applies to classical tumour
#                 suppressors like RB1, BRCA1/2).  False for dominant-negative
#                 and gain-of-function mutations (TP53, PCSK9).
#   penetrance  : Estimated lifetime disease risk for a pathogenic carrier
#                 (literature-derived; used to weight simulation probability).
GENE_METADATA: dict[str, dict] = {
    "BRCA1": {
        "inheritance": "autosomal_dominant",
        "two_hit": True,
        "penetrance": 0.72,   # 72 % lifetime breast-cancer risk (NEJM 2017)
    },
    "BRCA2": {
        "inheritance": "autosomal_dominant",
        "two_hit": True,
        "penetrance": 0.69,   # 69 % lifetime breast-cancer risk (NEJM 2017)
    },
    "TP53": {
        "inheritance": "autosomal_dominant",
        "two_hit": False,     # dominant-negative: one mutant copy poisons the tetramer
        "penetrance": 0.50,   # Li-Fraumeni: ~50 % cancer risk by age 40
    },
    "CFTR": {
        "inheritance": "autosomal_recessive",
        "two_hit": True,      # CF requires two loss-of-function alleles
        "penetrance": 1.00,   # biallelic loss → cystic fibrosis is certain
    },
    "APOE": {
        "inheritance": "codominant",
        "two_hit": False,     # ε4/ε4 doubles risk; ε3/ε4 intermediate
        "penetrance": 0.15,   # ε4 homozygotes: ~15× Alzheimer's risk increase
    },
    "PCSK9": {
        "inheritance": "autosomal_dominant",
        "two_hit": False,     # gain-of-function: one copy sufficient
        "penetrance": 0.85,
    },
    "LDLR": {
        "inheritance": "autosomal_dominant",
        "two_hit": False,     # heterozygous FH already causes hypercholesterolaemia
        "penetrance": 0.80,
    },
    "MLH1": {
        "inheritance": "autosomal_dominant",
        "two_hit": True,
        "penetrance": 0.70,   # Lynch syndrome CRC lifetime risk
    },
    "MSH2": {
        "inheritance": "autosomal_dominant",
        "two_hit": True,
        "penetrance": 0.70,
    },
    "PTEN": {
        "inheritance": "autosomal_dominant",
        "two_hit": True,
        "penetrance": 0.85,   # Cowden syndrome — multiple cancer types
    },
    "RB1": {
        "inheritance": "autosomal_dominant",
        "two_hit": True,      # prototype Knudson two-hit gene
        "penetrance": 0.90,   # heritable retinoblastoma: ~90 % penetrance
    },
    "VHL": {
        "inheritance": "autosomal_dominant",
        "two_hit": True,
        "penetrance": 0.95,   # nearly all carriers develop haemangioblastomas
    },
}

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
# 5 numerical features per gene node (increased from 4).
#
# Feature 0: binary — gene carries any mutation?               {0, 1}
# Feature 1: mean severity across all mutations               [0, 1]
# Feature 2: mutation count normalised by MAX_MUTATIONS       [0, 1]
# Feature 3: severity of the single worst mutation            [0, 1]
# Feature 4: zygosity proxy — min(count, 2) / 2              {0, 0.5, 1.0}
#            0   = wildtype (no mutations)
#            0.5 = heterozygous (one hit — haploinsufficiency)
#            1.0 = compound heterozygous / homozygous (two-hit)
#            This encodes Knudson's two-hit hypothesis directly as a feature.
N_FEATURES_PER_GENE: int = 5

MAX_MUTATIONS_PER_GENE: int = 10

# ---------------------------------------------------------------------------
# ClinVar severity scoring
# ---------------------------------------------------------------------------
CLNSIG_TO_SCORE: dict[str, float] = {
    "Pathogenic":                                   1.00,
    "Pathogenic/Likely_pathogenic":                 0.90,
    "Likely_pathogenic":                            0.75,
    "Uncertain_significance":                       0.40,
    "Conflicting_interpretations_of_pathogenicity": 0.45,
    "not_provided":                                 0.40,
    "Likely_benign":                                0.15,
    "Benign/Likely_benign":                         0.05,
    "Benign":                                       0.00,
}

REVIEW_STATUS_CONFIDENCE: dict[str, float] = {
    "practice guideline":                                          1.00,
    "reviewed by expert panel":                                    0.95,
    "criteria provided, multiple submitters, no conflicts":        0.85,
    "criteria provided, conflicting interpretations":              0.65,
    "criteria provided, single submitter":                         0.70,
    "no assertion criteria provided":                              0.55,
    "no classification provided":                                  0.50,
    "no classifications from unflagged records":                   0.50,
}

# ---------------------------------------------------------------------------
# Gene interaction pathways
# ---------------------------------------------------------------------------
PATHWAYS: dict[str, list[str]] = {
    "DNA Repair":        ["BRCA1", "BRCA2", "TP53"],
    "Mismatch Repair":   ["MLH1", "MSH2"],
    "Tumor Suppression": ["PTEN", "VHL", "RB1"],
    "Cholesterol":       ["LDLR", "PCSK9", "APOE"],
}

# Known gene pairs with documented epistatic interactions (used as a
# biological ground-truth reference when evaluating synergy scores).
KNOWN_EPISTATIC_PAIRS: set[frozenset] = {
    frozenset({"BRCA1", "TP53"}),   # BRCA1 loss + TP53 loss → aggressive TNBC
    frozenset({"BRCA2", "TP53"}),   # co-mutation in pancreatic cancer
    frozenset({"BRCA1", "PTEN"}),   # co-deletion in breast cancer
    frozenset({"MLH1",  "MSH2"}),   # Lynch syndrome compound deficiency
    frozenset({"LDLR",  "PCSK9"}),  # severe FH — additive LDL elevation
    frozenset({"TP53",  "RB1"}),    # synthetic lethality context
    frozenset({"PTEN",  "TP53"}),   # PI3K + p53 dual inactivation
}
