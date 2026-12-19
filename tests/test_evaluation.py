"""Unit tests for the evaluation harness (evaluation/run_evaluation.py).

These test the data rules, graph variants and metrics that the reported
numbers rest on. They deliberately avoid training a GAT (slow); the one
torch-dependent check is skipped when torch is not installed.
"""

import numpy as np
import pytest

from evaluation.run_evaluation import (
    COMPLEMENTARY,
    GENES,
    IDX,
    adjacency,
    bliss_synergy,
    build_dataset,
    expected_calibration_error,
    node_features,
    pairwise,
    platt_fit,
    platt_predict,
    shifted_label,
)


def test_dataset_is_deterministic_and_shaped():
    X1, y1, tags1 = build_dataset(seed=0, n_per_condition=2)
    X2, y2, tags2 = build_dataset(seed=0, n_per_condition=2)
    assert X1.shape == (len(y1), len(GENES))
    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)
    assert (tags1 == tags2).all()
    # Only complementary pairs are positive under the original rule.
    assert set(tags1[y1 == 1]) == {f"comp:{a}+{b}" for a, b in COMPLEMENTARY}


def test_dataset_seed_changes_jitter_not_labels():
    _, y1, _ = build_dataset(seed=0, n_per_condition=2)
    _, y2, _ = build_dataset(seed=7, n_per_condition=2)
    assert np.array_equal(y1, y2)


def test_shifted_rule_differs_from_original():
    # Complementary pair at low severity: positive originally, not shifted.
    assert shifted_label(("BRCA1", "TP53"), 0.35) == 0
    assert shifted_label(("BRCA1", "TP53"), 0.55) == 1
    # Very severe single: negative originally, positive shifted.
    assert shifted_label(("BRCA1",), 0.80) == 1
    assert shifted_label(("BRCA1",), 0.55) == 0
    # Same-pathway pair becomes positive only at high severity.
    assert shifted_label(("MLH1", "MSH2"), 0.55) == 0
    assert shifted_label(("MLH1", "MSH2"), 0.75) == 1
    _, y_orig, _ = build_dataset(seed=0, n_per_condition=2, rule="original")
    _, y_shift, _ = build_dataset(seed=0, n_per_condition=2, rule="shifted")
    assert not np.array_equal(y_orig, y_shift)


def test_adjacency_variants():
    true = adjacency("true")
    assert true.shape == (12, 12)
    assert np.allclose(true, true.T)                 # undirected
    assert np.allclose(np.diag(true), 1.0)           # self-loops
    assert true[IDX["BRCA1"], IDX["TP53"]] == pytest.approx(0.85)
    assert true[IDX["CFTR"], IDX["BRCA1"]] == 0.0    # no such edge

    none = adjacency("none")
    assert np.array_equal(none, np.eye(12, dtype=np.float32))

    shuffled = adjacency("shuffled", seed=0)
    assert np.allclose(np.diag(shuffled), 1.0)
    # Same multiset of edge weights, different wiring.
    assert sorted(true[true > 0].tolist()) == \
        sorted(shuffled[shuffled > 0].tolist())
    assert not np.array_equal(true, shuffled)

    with pytest.raises(ValueError):
        adjacency("bogus")


def test_node_features():
    X = np.zeros((1, 12))
    X[0, IDX["TP53"]] = 0.55
    feats = node_features(X)
    assert feats.shape == (1, 12, 5)
    tp53 = feats[0, IDX["TP53"]]
    assert tp53[0] == 1.0            # mutated
    assert tp53[1] == pytest.approx(0.55)
    assert tp53[4] == 0.5            # zygosity proxy
    assert feats[0, IDX["CFTR"]].sum() == 0.0


def test_pairwise_products():
    X = np.zeros((2, 12))
    X[0, IDX["BRCA1"]] = 0.5
    X[0, IDX["TP53"]] = 0.4
    P = pairwise(X)
    assert P.shape == (2, 12 + 66)
    assert P[0, 12:].max() == pytest.approx(0.2)
    assert P[1].sum() == 0.0


def test_bliss_synergy_sign():
    # Pair risk above independence -> positive synergy.
    assert bliss_synergy(0.9, 0.3, 0.3) > 0
    # Pair risk below independence -> redundancy.
    assert bliss_synergy(0.4, 0.3, 0.3) < 0
    # Exactly independent -> zero.
    assert bliss_synergy(1 - 0.7 * 0.7, 0.3, 0.3) == pytest.approx(0.0)


def test_expected_calibration_error():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, y.astype(float)) == 0.0
    # Confident and wrong is badly calibrated.
    assert expected_calibration_error(y, 1.0 - y) > 0.9
    # Constant base-rate prediction is perfectly calibrated in one bin.
    assert expected_calibration_error(y, np.full(4, 0.5)) == pytest.approx(0.0)


def test_adjacency_drop_edges_removes_held_out_pair():
    # Leak-free LOPO: the held-out pair's edge must be gone, both ways,
    # while other edges and self-loops survive.
    a, b = COMPLEMENTARY[0]
    masked = adjacency("true", drop_edges=[(a, b)])
    assert masked[IDX[a], IDX[b]] == 0.0
    assert masked[IDX[b], IDX[a]] == 0.0
    assert np.allclose(np.diag(masked), 1.0)
    c, d, w = "MLH1", "MSH2", 0.90
    assert masked[IDX[c], IDX[d]] == pytest.approx(w)
    # Shuffled graph: dropping after the shuffle must also remove the
    # held-out edge even if the shuffle recreated it.
    shuf = adjacency("shuffled", seed=0, drop_edges=[(a, b)])
    assert shuf[IDX[a], IDX[b]] == 0.0
    assert shuf[IDX[b], IDX[a]] == 0.0
    # No-edges variant is unaffected by dropping.
    assert np.array_equal(adjacency("none", drop_edges=[(a, b)]),
                          np.eye(12, dtype=np.float32))


def test_platt_scaling_calibrates_overconfident_scores():
    rng = np.random.default_rng(0)
    # True probabilities, then deliberately overconfident raw scores.
    p_true = rng.uniform(0.02, 0.98, size=4000)
    y = (rng.uniform(size=4000) < p_true).astype(int)
    raw = np.clip(p_true ** 0.25, 1e-6, 1 - 1e-6)  # pushed toward 1
    y = np.where(p_true > 0.5, 1, y)  # keep signal strong and simple
    model = platt_fit(raw, y)
    cal = platt_predict(model, raw)
    assert np.all((cal >= 0) & (cal <= 1))
    # Monotone: Platt scaling must preserve ranking.
    order = np.argsort(raw)
    assert np.all(np.diff(cal[order]) >= -1e-9)
    assert expected_calibration_error(y, cal) < \
        expected_calibration_error(y, raw)


def test_clinvar_classify_significance():
    from evaluation.clinvar_validation import classify_significance

    assert classify_significance("Pathogenic") == "pathogenic"
    assert classify_significance("Likely pathogenic") == "pathogenic"
    assert classify_significance("Pathogenic/Likely pathogenic") == \
        "pathogenic"
    assert classify_significance("Benign") == "benign"
    assert classify_significance("Likely benign") == "benign"
    assert classify_significance("Benign/Likely benign") == "benign"
    assert classify_significance("Uncertain significance") == "uncertain"
    assert classify_significance(
        "Conflicting classifications of pathogenicity") == "conflicting"
    # Ambiguous / compound labels are never forced into P or B.
    assert classify_significance("Pathogenic, drug response") == "other"
    assert classify_significance("not provided") == "other"
    assert classify_significance("") == "other"
    assert classify_significance(None) == "other"
    # Case and surrounding whitespace do not matter.
    assert classify_significance("  likely Pathogenic ") == "pathogenic"


def test_clinvar_count_panel_rows_filters_and_buckets():
    from evaluation.clinvar_validation import (
        count_panel_rows,
        pathogenic_fraction,
    )

    def row(gene, assembly, sig):
        return {"GeneSymbol": gene, "Assembly": assembly,
                "ClinicalSignificance": sig}

    rows = [
        row("BRCA1", "GRCh38", "Pathogenic"),
        row("BRCA1", "GRCh38", "Likely benign"),
        row("BRCA1", "GRCh38", "Uncertain significance"),
        row("BRCA1", "GRCh37", "Pathogenic"),        # wrong assembly
        row("TP53", "GRCh38", "Conflicting classifications of pathogenicity"),
        row("NOTAGENE", "GRCh38", "Pathogenic"),     # off panel
        row("brca1", "GRCh38", "Pathogenic"),        # symbol case differs
    ]
    counts = count_panel_rows(rows)
    assert counts["BRCA1"]["total"] == 3
    assert counts["BRCA1"]["pathogenic"] == 1
    assert counts["BRCA1"]["benign"] == 1
    assert counts["BRCA1"]["uncertain"] == 1
    assert counts["TP53"]["conflicting"] == 1
    assert counts["TP53"]["total"] == 1
    assert counts["CFTR"]["total"] == 0
    # Pathogenic fraction uses only P/LP vs B/LB, never VUS/conflicting.
    assert pathogenic_fraction(counts["BRCA1"]) == pytest.approx(0.5)
    assert pathogenic_fraction(counts["TP53"]) is None
    assert pathogenic_fraction(counts["CFTR"]) is None


def test_clinvar_assumed_severities_cover_panel():
    from evaluation.clinvar_validation import assumed_severities

    assumed = assumed_severities()
    assert set(assumed) == set(GENES)
    # Every probed severity lies in the generator's probe range.
    assert all(0.20 <= v <= 0.80 for v in assumed.values())


def test_gat_smoke():
    torch = pytest.importorskip("torch")  # noqa: F841
    from evaluation.run_evaluation import GATModel

    X, y, _ = build_dataset(seed=0, n_per_condition=5)
    p = GATModel("true", epochs=3).fit_predict(X[:1000], y[:1000], X[1000:])
    assert p.shape == (len(y) - 1000,)
    assert np.all((p >= 0) & (p <= 1))
