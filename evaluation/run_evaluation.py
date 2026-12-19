"""Reproducible evaluation: does the graph actually help?

This script was added to answer the first question a reviewer should ask
about this project: does the gene-interaction graph add anything over
models that never see a graph?

It evaluates, on the synthetic contrast data that mirrors
``training/epistasis_data.py`` (same complementary / same-pathway /
control pairs, severities and labels):

1. Stratified 5-fold cross-validation (2 repeats, seeds 0 and 1) for
   no-graph baselines (max severity, logistic regression, logistic
   regression + all pairwise products, MLP) and for a GAT with the
   project's architecture in three graph variants: the curated
   interaction graph, a shuffled-edge graph (same weights, randomised
   endpoints) and no edges at all (self-loops only).
2. Leave-one-pair-out (LOPO): can a model flag a complementary pair it
   never saw combined during training? For graph models the held-out
   pair's edge is removed from the graph first, so the graph cannot
   leak the tested combination.
3. A circularity / assumption-shift check: train on the original
   labelling rule and test on a shifted rule (different severity
   thresholds, high-severity singles and same-pathway pairs become
   positive), and vice versa. This measures how much of the apparent
   performance is just re-learning the generator's assumptions.
4. Calibration: expected calibration error and Brier score from
   out-of-fold predictions, plus Platt scaling fitted on a held-out
   calibration slice of each training fold (never on test data),
   reported as ECE/Brier before and after.

Important honesty note: the labels come from the same rules used to
build the synthetic training probes, so every number here measures
learnability of that rule and generalisation across pairs/assumptions.
None of it is clinical validity.

The GAT here is a clean re-implementation of the architecture in
``src/genomic_risk/models/gnn.py`` (2-layer GAT, 32 hidden x 4 heads,
edge weights inside attention, EdgeDropout, pathway pooling, MLP head)
written directly in PyTorch so the evaluation is self-contained and
does not import the package under test.

Usage:
    python evaluation/run_evaluation.py [--quick] [--out evaluation/results.json]

Seeds are fixed everywhere; the JSON output records them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GENES = ["BRCA1", "BRCA2", "TP53", "CFTR", "APOE", "PCSK9",
         "LDLR", "MLH1", "MSH2", "PTEN", "RB1", "VHL"]
IDX = {g: i for i, g in enumerate(GENES)}

COMPLEMENTARY = [("BRCA1", "TP53"), ("BRCA2", "TP53"), ("TP53", "RB1"),
                 ("TP53", "PTEN"), ("PTEN", "VHL"), ("RB1", "VHL"),
                 ("LDLR", "PCSK9"), ("APOE", "LDLR")]
SAME_PATHWAY = [("BRCA1", "BRCA2"), ("MLH1", "MSH2")]
CONTROLS = [("CFTR", "BRCA1"), ("APOE", "TP53"), ("CFTR", "MLH1"),
            ("APOE", "RB1"), ("BRCA1", "MLH1"), ("CFTR", "TP53"),
            ("VHL", "MSH2"), ("PTEN", "MLH1")]

# Curated interaction graph, mirroring graph/builder.py (undirected).
EDGES = [("BRCA1", "BRCA2", 0.95), ("BRCA1", "TP53", 0.85),
         ("BRCA2", "TP53", 0.75), ("TP53", "RB1", 0.70),
         ("TP53", "PTEN", 0.65), ("PTEN", "VHL", 0.60),
         ("RB1", "VHL", 0.55), ("MLH1", "MSH2", 0.90),
         ("LDLR", "PCSK9", 0.88), ("APOE", "LDLR", 0.72)]

# Pathway pooling groups, mirroring models/gnn.py.
PATHWAY_INDICES = [[0, 1], [2], [7, 8], [9, 10, 11], [4, 5, 6], [3]]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def _conditions():
    """(genes, severity, original_label, tag) conditions, as in the probes."""
    conds = []
    for a, b in COMPLEMENTARY:
        for sev in (0.35, 0.45, 0.55):
            conds += [((a,), sev, 0, "single"), ((b,), sev, 0, "single"),
                      ((a, b), sev, 1, f"comp:{a}+{b}")]
    for a, b in SAME_PATHWAY:
        for sev in (0.20, 0.30, 0.35, 0.40, 0.45, 0.55, 0.65, 0.75, 0.80):
            conds += [((a,), sev, 0, "single"), ((b,), sev, 0, "single"),
                      ((a, b), sev, 0, "negpair")]
    for a, b in CONTROLS:
        for sev in (0.35, 0.45, 0.55, 0.65, 0.75, 0.80):
            conds += [((a,), sev, 0, "single"), ((b,), sev, 0, "single"),
                      ((a, b), sev, 0, "negpair")]
    return conds


def shifted_label(genes, sev):
    """Alternative labelling rule used only for the circularity check.

    Different assumptions from the generator: a complementary pair is
    positive only at severity >= 0.50, a single very severe mutation
    (>= 0.80) is positive on its own, and a same-pathway pair becomes
    positive at severity >= 0.65.
    """
    pair = frozenset(genes)
    if len(genes) == 1:
        return int(sev >= 0.80)
    if pair in {frozenset(p) for p in COMPLEMENTARY}:
        return int(sev >= 0.50)
    if pair in {frozenset(p) for p in SAME_PATHWAY}:
        return int(sev >= 0.65)
    return int(sev >= 0.80)


def build_dataset(seed=0, n_per_condition=40, rule="original"):
    """Return X (n x 12 severities), y, tags. Deterministic given seed."""
    rng = np.random.default_rng(seed)
    X, y, tags = [], [], []
    for genes, sev, label, tag in _conditions():
        lab = label if rule == "original" else shifted_label(genes, sev)
        for _ in range(n_per_condition):
            row = np.zeros(len(GENES))
            for g in genes:
                row[IDX[g]] = sev + rng.uniform(-0.03, 0.03)
            X.append(row)
            y.append(lab)
            tags.append(tag)
    return np.array(X), np.array(y), np.array(tags)


def pairwise(X):
    pairs = [X[:, i] * X[:, j]
             for i, j in itertools.combinations(range(X.shape[1]), 2)]
    return np.hstack([X, np.array(pairs).T])


def bliss_synergy(p_pair, p_a, p_b):
    """Synergy over Bliss independence: >0 synergy, <0 redundancy."""
    return p_pair - (1.0 - (1.0 - p_a) * (1.0 - p_b))


def expected_calibration_error(y, p, n_bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.sum():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


# --------------------------------------------------------------------------
# GAT (clean re-implementation of the project architecture, plain PyTorch)
# --------------------------------------------------------------------------

def adjacency(variant="true", seed=0, drop_edges=None):
    """12x12 weighted adjacency with self-loops for a graph variant.

    ``drop_edges`` is a list of gene pairs whose edge (in both
    directions) is removed after the graph is built. The leak-free
    LOPO protocol uses it to delete the held-out complementary pair's
    edge, so the graph cannot encode the very combination being
    tested. For the shuffled variant the drop is applied after
    shuffling, which also removes the held-out edge if the shuffle
    happened to recreate it.
    """
    A = np.eye(len(GENES), dtype=np.float32)
    if variant == "none":
        edges = []
    else:
        edges = list(EDGES)
        if variant == "shuffled":
            rng = np.random.default_rng(seed)
            endpoints = [(a, b) for a, b, _ in edges]
            flat = [g for pair in endpoints for g in pair]
            rng.shuffle(flat)
            edges = [(flat[2 * i], flat[2 * i + 1], w)
                     for i, (_, _, w) in enumerate(edges)]
            edges = [(a, b, w) for a, b, w in edges if a != b]
        elif variant != "true":
            raise ValueError(variant)
    for a, b, w in edges:
        A[IDX[a], IDX[b]] = w
        A[IDX[b], IDX[a]] = w
    for a, b in (drop_edges or []):
        A[IDX[a], IDX[b]] = 0.0
        A[IDX[b], IDX[a]] = 0.0
    return A


def node_features(X):
    """Severity matrix -> (n, 12, 5) node features like data/features.py."""
    sev = X.astype(np.float32)
    mutated = (sev > 0).astype(np.float32)
    feats = np.stack([mutated, sev, mutated / 10.0, sev, mutated * 0.5],
                     axis=-1)
    return feats


class GATModel:
    """Train/predict wrapper; torch is imported lazily."""

    def __init__(self, variant="true", seed=0, epochs=25, lr=0.005,
                 dropout=0.3, edge_dropout=0.15, hidden=32, heads=4,
                 drop_edges=None):
        self.variant, self.seed, self.epochs = variant, seed, epochs
        self.lr, self.dropout, self.edge_dropout = lr, dropout, edge_dropout
        self.hidden, self.heads = hidden, heads
        self.drop_edges = list(drop_edges or [])

    def _build(self, torch, nn, F):
        hidden, heads = self.hidden, self.heads

        class GATLayer(nn.Module):
            def __init__(self, in_dim, out_dim, n_heads):
                super().__init__()
                self.out_dim, self.n_heads = out_dim, n_heads
                self.W = nn.Linear(in_dim, out_dim * n_heads, bias=False)
                self.a_src = nn.Parameter(torch.empty(n_heads, out_dim))
                self.a_dst = nn.Parameter(torch.empty(n_heads, out_dim))
                self.a_edge = nn.Parameter(torch.zeros(n_heads))
                nn.init.xavier_uniform_(self.a_src)
                nn.init.xavier_uniform_(self.a_dst)

            def forward(self, x, adj, edge_keep=None):
                # x: (B, N, in_dim); adj: (N, N) weights, 0 = no edge
                B, N, _ = x.shape
                h = self.W(x).view(B, N, self.n_heads, self.out_dim)
                h = h.permute(0, 2, 1, 3)                      # B,H,N,D
                src = (h * self.a_src[None, :, None, :]).sum(-1)   # B,H,N
                dst = (h * self.a_dst[None, :, None, :]).sum(-1)
                logits = src.unsqueeze(-1) + dst.unsqueeze(-2)     # B,H,N,N
                logits = logits + self.a_edge[None, :, None, None] * adj
                logits = F.leaky_relu(logits, 0.2)
                mask = adj > 0
                if edge_keep is not None:
                    mask = (mask.unsqueeze(0) & edge_keep).unsqueeze(1)
                else:
                    mask = mask.unsqueeze(0).unsqueeze(0)
                logits = logits.masked_fill(~mask, -1e9)
                attn = torch.softmax(logits, dim=-1)
                out = attn @ h                                     # B,H,N,D
                return out.permute(0, 2, 1, 3).reshape(B, N, -1)

        class Net(nn.Module):
            def __init__(self, dropout):
                super().__init__()
                self.conv1 = GATLayer(5, hidden, heads)
                self.norm1 = nn.LayerNorm(hidden * heads)
                self.conv2 = GATLayer(hidden * heads, hidden, 1)
                self.norm2 = nn.LayerNorm(hidden)
                self.dropout = dropout
                self.classifier = nn.Sequential(
                    nn.Linear(hidden * len(PATHWAY_INDICES), 64), nn.ReLU(),
                    nn.Dropout(dropout), nn.Linear(64, 16), nn.ReLU(),
                    nn.Linear(16, 1))

            def forward(self, x, adj, edge_keep=None):
                x = self.conv1(x, adj, edge_keep)
                x = F.elu(self.norm1(x))
                x = F.dropout(x, p=self.dropout, training=self.training)
                x = self.conv2(x, adj, edge_keep)
                x = F.elu(self.norm2(x))
                pooled = torch.cat(
                    [x[:, idx, :].mean(dim=1) for idx in PATHWAY_INDICES],
                    dim=1)
                return self.classifier(pooled).squeeze(-1)

        return Net(self.dropout)

    def fit_predict(self, X_train, y_train, X_test):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        adj = torch.tensor(adjacency(self.variant, seed=self.seed,
                                     drop_edges=self.drop_edges))
        Xtr = torch.tensor(node_features(X_train))
        Xte = torch.tensor(node_features(X_test))
        ytr = torch.tensor(y_train, dtype=torch.float32)
        net = self._build(torch, nn, F)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr,
                                weight_decay=1e-4)
        pos = float(y_train.sum())
        pos_weight = torch.tensor((len(y_train) - pos) / max(pos, 1.0))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        rng = np.random.default_rng(self.seed)
        n, batch = len(Xtr), 1024
        eye = torch.eye(len(GENES), dtype=torch.bool)
        for _ in range(self.epochs):
            net.train()
            order = rng.permutation(n)
            for start in range(0, n, batch):
                idx = torch.tensor(order[start:start + batch])
                edge_keep = None
                if self.edge_dropout > 0:
                    keep = torch.rand(len(idx), len(GENES), len(GENES)) \
                        > self.edge_dropout
                    edge_keep = keep | eye.unsqueeze(0)
                opt.zero_grad()
                logits = net(Xtr[idx], adj, edge_keep)
                loss = loss_fn(logits, ytr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        net.eval()
        with torch.no_grad():
            probs = []
            for start in range(0, len(Xte), 1024):
                logits = net(Xte[start:start + 1024], adj)
                probs.append(torch.sigmoid(logits).numpy())
        return np.concatenate(probs)


# --------------------------------------------------------------------------
# Model zoo
# --------------------------------------------------------------------------

def make_models(epochs=25):
    """name -> (fit_predict callable, is_probability)"""
    def sklearn_model(feat, make):
        def run(Xtr, ytr, Xte, drop_edges=None):
            m = make()
            m.fit(feat(Xtr), ytr)
            return m.predict_proba(feat(Xte))[:, 1]
        return run

    return {
        "Max severity only": (lambda Xtr, ytr, Xte: Xte.max(axis=1), False),
        "Logistic regression": (sklearn_model(
            lambda X: X,
            lambda: make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=1000))), True),
        "Logistic + pairwise products": (sklearn_model(
            pairwise,
            lambda: make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=1000))), True),
        "MLP (64)": (sklearn_model(
            lambda X: X,
            lambda: make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(64,), max_iter=500,
                              random_state=0))), True),
        "GAT (curated graph)": (
            lambda Xtr, ytr, Xte, drop_edges=None:
            GATModel("true", epochs=epochs, drop_edges=drop_edges)
            .fit_predict(Xtr, ytr, Xte), True),
        "GAT (shuffled edges)": (
            lambda Xtr, ytr, Xte, drop_edges=None:
            GATModel("shuffled", epochs=epochs, drop_edges=drop_edges)
            .fit_predict(Xtr, ytr, Xte), True),
        "GAT (no edges)": (
            lambda Xtr, ytr, Xte, drop_edges=None:
            GATModel("none", epochs=epochs, drop_edges=drop_edges)
            .fit_predict(Xtr, ytr, Xte), True),
    }


def _summary(values):
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "std": float(v.std()),
            "values": [float(x) for x in v]}


def run_cv(X, y, models, seeds=(0, 1)):
    results, oof = {}, {}
    for name, (run, is_prob) in models.items():
        aucs, aps = [], []
        oof_p = np.full(len(y), np.nan)
        for seed in seeds:
            skf = StratifiedKFold(5, shuffle=True, random_state=seed)
            for tr, te in skf.split(X, y):
                p = run(X[tr], y[tr], X[te])
                aucs.append(roc_auc_score(y[te], p))
                aps.append(average_precision_score(y[te], p))
                if seed == seeds[0]:
                    oof_p[te] = p
        entry = {"auc": _summary(aucs), "pr_auc": _summary(aps)}
        if is_prob:
            entry["ece_oof"] = expected_calibration_error(y, oof_p)
            entry["brier_oof"] = float(brier_score_loss(y, oof_p))
        results[name] = entry
        oof[name] = oof_p
        print(f"CV {name:32s} AUC {entry['auc']['mean']:.3f} "
              f"+- {entry['auc']['std']:.3f}  "
              f"PR-AUC {entry['pr_auc']['mean']:.3f}")
    return results


def run_lopo(X, y, tags, models):
    """Leak-free leave-one-pair-out.

    For graph models, the held-out pair's edge is removed from the
    graph (both directions, and after shuffling for the shuffled
    variant) before training and testing that round. Without this,
    the curated graph encodes the tested combination as an edge and
    the result partly measures the prior, not generalisation. Other
    edges keep weights from the same curated graph; that remaining
    prior knowledge is inherent to the project's design and is noted
    in the report.
    """
    results = {}
    for name, (run, _) in models.items():
        if name == "Max severity only":
            continue
        per_pair = {}
        for a, b in COMPLEMENTARY:
            held = tags == f"comp:{a}+{b}"
            # Test on the held-out pair vs all negatives; train without it.
            # Singles of both genes stay in training, as in a real
            # "unseen combination" scenario.
            test_mask = held | (y == 0)
            drop = [(a, b)] if name.startswith("GAT") else None
            p = run(X[~held], y[~held], X[test_mask], drop_edges=drop)
            per_pair[f"{a}+{b}"] = float(roc_auc_score(y[test_mask], p))
        results[name] = {"per_pair_auc": per_pair,
                         "mean_auc": float(np.mean(list(per_pair.values())))}
        print(f"LOPO {name:32s} mean AUC {results[name]['mean_auc']:.3f}")
    return results


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def platt_fit(p_cal, y_cal):
    """Fit Platt scaling (logistic regression on the logit of p)."""
    m = LogisticRegression(max_iter=1000)
    m.fit(_logit(p_cal).reshape(-1, 1), y_cal)
    return m


def platt_predict(model, p):
    return model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def run_calibration(X, y, models, names, seed=0):
    """Platt scaling fitted on a held-out slice, never on test data.

    Protocol: 5-fold CV (seed). Inside each training fold, a
    stratified 25% slice is held out as the calibration set; the
    model is trained on the remaining 75%, Platt scaling is fitted on
    the calibration slice only, and both raw and calibrated
    probabilities are evaluated on the untouched test fold. ECE and
    Brier are computed on the pooled out-of-fold test predictions.
    """
    results = {}
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for name in names:
        run, _ = models[name]
        raw = np.full(len(y), np.nan)
        cal = np.full(len(y), np.nan)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            sss = StratifiedShuffleSplit(1, test_size=0.25,
                                         random_state=seed + fold)
            sub_rel, cal_rel = next(sss.split(X[tr], y[tr]))
            sub, cal_idx = tr[sub_rel], tr[cal_rel]
            p_cal = run(X[sub], y[sub], X[cal_idx])
            p_te = run(X[sub], y[sub], X[te])
            platt = platt_fit(p_cal, y[cal_idx])
            raw[te] = p_te
            cal[te] = platt_predict(platt, p_te)
        results[name] = {
            "ece_before": expected_calibration_error(y, raw),
            "ece_after_platt": expected_calibration_error(y, cal),
            "brier_before": float(brier_score_loss(y, raw)),
            "brier_after_platt": float(brier_score_loss(y, cal)),
            "auc_raw": float(roc_auc_score(y, raw)),
            "auc_after_platt": float(roc_auc_score(y, cal)),
        }
        r = results[name]
        print(f"CAL {name:32s} ECE {r['ece_before']:.3f} -> "
              f"{r['ece_after_platt']:.3f}  Brier {r['brier_before']:.4f} "
              f"-> {r['brier_after_platt']:.4f}")
    return {
        "protocol": ("Platt scaling fitted per CV fold on a stratified "
                     "25% calibration slice of the training fold; "
                     "metrics on pooled out-of-fold test predictions, "
                     f"CV seed {seed}"),
        "models": results,
    }


def run_circularity(models, n_per_condition=20):
    """Train on one labelling rule, test on the other (fresh seed)."""
    Xtr, ytr, _ = build_dataset(seed=0, n_per_condition=n_per_condition,
                                rule="original")
    Xte_orig, yte_orig, _ = build_dataset(seed=123,
                                          n_per_condition=n_per_condition,
                                          rule="original")
    Xte_shift, yte_shift, _ = build_dataset(seed=123,
                                            n_per_condition=n_per_condition,
                                            rule="shifted")
    Xtr_shift, ytr_shift, _ = build_dataset(seed=0,
                                            n_per_condition=n_per_condition,
                                            rule="shifted")
    results = {}
    for name, (run, _) in models.items():
        if name == "Max severity only":
            continue
        p_same = run(Xtr, ytr, Xte_orig)
        p_shift = run(Xtr, ytr, Xte_shift)
        p_back = run(Xtr_shift, ytr_shift, Xte_orig)
        results[name] = {
            "train_original_test_original_auc":
                float(roc_auc_score(yte_orig, p_same)),
            "train_original_test_shifted_auc":
                float(roc_auc_score(yte_shift, p_shift)),
            "train_shifted_test_original_auc":
                float(roc_auc_score(yte_orig, p_back)),
        }
        r = results[name]
        print(f"CIRC {name:32s} same-rule {r['train_original_test_original_auc']:.3f} "
              f"shifted {r['train_original_test_shifted_auc']:.3f} "
              f"reverse {r['train_shifted_test_original_auc']:.3f}")
    return {
        "shifted_rule": ("complementary pair positive only at severity "
                         ">=0.50; single mutation positive at >=0.80; "
                         "same-pathway pair positive at >=0.65"),
        "test_positive_rate_original": float(yte_orig.mean()),
        "test_positive_rate_shifted": float(yte_shift.mean()),
        "models": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="fewer epochs / smaller data, for smoke-testing")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--n-per-condition", type=int, default=None)
    args = ap.parse_args()

    epochs = args.epochs or (10 if args.quick else 25)
    n_per = args.n_per_condition or (5 if args.quick else 20)
    X, y, tags = build_dataset(seed=0, n_per_condition=n_per)
    print(f"dataset n={len(y)} positives={int(y.sum())} ({y.mean():.1%})")
    models = make_models(epochs=epochs)

    report = {
        "data": {"n": int(len(y)), "positives": int(y.sum()),
                 "positive_rate": float(y.mean()),
                 "source": "synthetic contrast probes mirroring "
                           "training/epistasis_data.py; labels come from "
                           "the generator's own rules, so this measures "
                           "learnability/generalisation, not clinical "
                           "validity"},
        "seeds": {"data": 0, "cv_repeats": [0, 1], "gat": 0,
                  "circularity_test_data": 123},
        "gat_epochs": epochs,
    }
    out = Path(args.out)

    def checkpoint():
        out.write_text(json.dumps(report, indent=2) + "\n")

    report["cross_validation_5fold_x2"] = run_cv(X, y, models)
    checkpoint()
    report["leave_one_pair_out"] = {
        "protocol": ("held-out pair's combined cases excluded from "
                     "training; for GAT variants the held-out pair's "
                     "edge is also removed from the graph (both "
                     "directions, after shuffling where applicable) "
                     "so the graph cannot encode the tested pair"),
        "models": run_lopo(X, y, tags, models),
    }
    checkpoint()
    report["calibration_platt"] = run_calibration(
        X, y, models,
        names=["Logistic + pairwise products", "GAT (curated graph)"])
    checkpoint()
    report["circularity"] = run_circularity(models, n_per_condition=n_per)
    checkpoint()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
