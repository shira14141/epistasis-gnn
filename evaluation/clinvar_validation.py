"""External check against real ClinVar data (variant-level only).

Everything else in this evaluation runs on synthetic patients whose
labels come from the project's own generator. This script asks what
can — and cannot — be checked against real data, using the public
NCBI ClinVar variant summary (GRCh38 rows only), filtered to the
project's 12-gene panel.

What ClinVar actually contains is *single-variant* classifications
(Pathogenic / Likely pathogenic / Benign / Likely benign / uncertain /
conflicting), submitted per variant. It does **not** contain patient
outcomes for variant *pairs*, so there is no direct external test set
for the pair-risk model, and this script does not pretend otherwise.
Two defensible, narrower checks are run instead:

1. **Coverage.** How many classified variants ClinVar holds for each
   panel gene, split Pathogenic/Likely-pathogenic vs Benign/Likely-
   benign. "Uncertain significance" and "Conflicting classifications"
   are counted separately and excluded from the pathogenic fraction.
   This shows where real single-variant evidence exists for the panel
   at all — and where it is thin.

2. **Severity-assumption check.** The synthetic generator probes each
   gene at a fixed set of severity values (see
   ``run_evaluation._conditions``). Averaging the severities at which
   a gene is probed gives the severity the evaluation effectively
   *assumes* for that gene. We compare the ranking of those assumed
   severities against the ranking of each gene's real ClinVar
   pathogenic fraction (share of classified variants that are
   Pathogenic/Likely-pathogenic) with a Spearman rank correlation.
   n = 12 genes, so this is a coarse sanity check on the ordering of
   the assumptions, not a validation of the pair model, and the
   p-value must be read with that in mind.

What this does **not** establish: that any gene *pair* is synergistic
or redundant in real patients, that the model's risk probabilities
match real disease rates, or clinical validity of any kind. That
still requires patient-level data with variant pairs and outcomes,
which this project does not have.

The raw ClinVar file is processed locally and is **not** committed to
the repository; only this code and the aggregated counts in
``results.json`` are. Source: NCBI ClinVar FTP,
``pub/clinvar/tab_delimited/variant_summary.txt.gz`` (the file's
Last-Modified date and MD5 are recorded in the results).

Usage (from the repository root, as a module so the ``evaluation``
package imports resolve):
    python -m evaluation.clinvar_validation \
        --summary /path/to/variant_summary.txt.gz \
        [--out evaluation/results.json]

The summary file is streamed, so the full file never needs to be
held in memory; only rows whose GeneSymbol is on the panel are kept.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from evaluation.run_evaluation import GENES, _conditions

SOURCE_URL = ("https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/"
              "variant_summary.txt.gz")
ASSEMBLY = "GRCh38"

_PATHOGENIC = {"pathogenic", "likely pathogenic",
               "pathogenic/likely pathogenic"}
_BENIGN = {"benign", "likely benign", "benign/likely benign"}


def classify_significance(text):
    """Map a ClinVar ClinicalSignificance string to a coarse bucket.

    Returns one of "pathogenic", "benign", "uncertain", "conflicting"
    or "other". Only exact (case-insensitive) matches of the standard
    terms count as pathogenic/benign; anything compound or unusual is
    "other", so ambiguous labels are never silently forced into the
    pathogenic fraction.
    """
    norm = (text or "").strip().lower()
    if norm in _PATHOGENIC:
        return "pathogenic"
    if norm in _BENIGN:
        return "benign"
    if norm == "uncertain significance":
        return "uncertain"
    if "conflicting" in norm:
        return "conflicting"
    return "other"


def count_panel_rows(rows, genes=GENES):
    """Aggregate ClinVar rows (dicts) for the panel genes.

    ``rows`` is any iterable of mappings with at least ``GeneSymbol``,
    ``Assembly`` and ``ClinicalSignificance`` keys. Only rows for the
    target assembly and an exact panel gene symbol are counted.
    Returns {gene: {bucket: count, ..., "total": count}}.
    """
    panel = set(genes)
    counts = {g: {"pathogenic": 0, "benign": 0, "uncertain": 0,
                  "conflicting": 0, "other": 0, "total": 0}
              for g in genes}
    for row in rows:
        gene = (row.get("GeneSymbol") or "").strip()
        if gene not in panel:
            continue
        if (row.get("Assembly") or "").strip() != ASSEMBLY:
            continue
        bucket = classify_significance(row.get("ClinicalSignificance"))
        counts[gene][bucket] += 1
        counts[gene]["total"] += 1
    return counts


def pathogenic_fraction(counts_for_gene):
    """P/LP share of the variants classified either P/LP or B/LB."""
    p = counts_for_gene["pathogenic"]
    b = counts_for_gene["benign"]
    if p + b == 0:
        return None
    return p / (p + b)


def assumed_severities():
    """Mean severity at which the generator probes each gene.

    Derived from the same condition list the evaluation data is built
    from (``run_evaluation._conditions``): every condition that
    involves a gene contributes its severity once. This is the
    severity the synthetic evaluation effectively assumes per gene —
    the quantity compared against ClinVar below.
    """
    per_gene = {g: [] for g in GENES}
    for genes, sev, _label, _tag in _conditions():
        for g in genes:
            per_gene[g].append(sev)
    return {g: float(np.mean(v)) for g, v in per_gene.items()}


def stream_panel_rows(path):
    """Yield ClinVar variant_summary rows from a .gz (or plain) file."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace",
                newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        yield from reader


def run(summary_path):
    counts = count_panel_rows(stream_panel_rows(summary_path))
    assumed = assumed_severities()

    per_gene = {}
    for g in GENES:
        c = counts[g]
        per_gene[g] = {
            "total_grch38_rows": c["total"],
            "pathogenic_or_likely_pathogenic": c["pathogenic"],
            "benign_or_likely_benign": c["benign"],
            "uncertain_significance": c["uncertain"],
            "conflicting": c["conflicting"],
            "other": c["other"],
            "n_classified_pathogenic_or_benign":
                c["pathogenic"] + c["benign"],
            "pathogenic_fraction": pathogenic_fraction(c),
            "assumed_severity_mean": assumed[g],
        }

    usable = [g for g in GENES
              if per_gene[g]["pathogenic_fraction"] is not None]
    rho, p_value = spearmanr(
        [assumed[g] for g in usable],
        [per_gene[g]["pathogenic_fraction"] for g in usable])

    totals = {
        "total_grch38_rows": sum(per_gene[g]["total_grch38_rows"]
                                 for g in GENES),
        "pathogenic_or_likely_pathogenic": sum(
            per_gene[g]["pathogenic_or_likely_pathogenic"] for g in GENES),
        "benign_or_likely_benign": sum(
            per_gene[g]["benign_or_likely_benign"] for g in GENES),
        "uncertain_significance": sum(
            per_gene[g]["uncertain_significance"] for g in GENES),
        "conflicting": sum(per_gene[g]["conflicting"] for g in GENES),
        "other": sum(per_gene[g]["other"] for g in GENES),
    }
    return {
        "source": SOURCE_URL,
        "assembly": ASSEMBLY,
        "scope": ("ClinVar classifies single variants, not patient "
                  "outcomes for variant pairs; this section validates "
                  "panel coverage and the generator's per-gene severity "
                  "assumptions only. It is not an external test set for "
                  "the pair-risk model."),
        "totals": totals,
        "per_gene": per_gene,
        "severity_assumption_check": {
            "method": ("Spearman rank correlation between each gene's "
                       "mean probed severity in the synthetic generator "
                       "(run_evaluation._conditions) and its ClinVar "
                       "pathogenic fraction (P/LP share of variants "
                       "classified P/LP or B/LB, GRCh38)"),
            "n_genes": len(usable),
            "spearman_rho": float(rho),
            "p_value": float(p_value),
            "caveat": ("n is the 12-gene panel, so this is a coarse "
                       "sanity check on the ordering of assumptions, "
                       "not evidence about pair interactions or "
                       "clinical validity. The pathogenic fraction also "
                       "reflects which variants are submitted to and "
                       "classified in ClinVar (ascertainment), not a "
                       "gene's population-level pathogenicity."),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True,
                    help="path to ClinVar variant_summary.txt.gz")
    ap.add_argument("--out", default=str(
        Path(__file__).with_name("results.json")))
    ap.add_argument("--source-last-modified", default=None,
                    help="Last-Modified of the downloaded source file")
    ap.add_argument("--source-md5", default=None,
                    help="MD5 of the downloaded source file")
    args = ap.parse_args()

    result = run(args.summary)
    if args.source_last_modified:
        result["source_last_modified"] = args.source_last_modified
    if args.source_md5:
        result["source_md5"] = args.source_md5

    out = Path(args.out)
    report = json.loads(out.read_text()) if out.exists() else {}
    report["clinvar"] = result
    out.write_text(json.dumps(report, indent=2) + "\n")

    t = result["totals"]
    print(f"panel rows (GRCh38): {t['total_grch38_rows']}  "
          f"P/LP {t['pathogenic_or_likely_pathogenic']}  "
          f"B/LB {t['benign_or_likely_benign']}  "
          f"VUS {t['uncertain_significance']}  "
          f"conflicting {t['conflicting']}  other {t['other']}")
    for g in GENES:
        pg = result["per_gene"][g]
        frac = pg["pathogenic_fraction"]
        print(f"{g:7s} total {pg['total_grch38_rows']:6d}  "
              f"P/LP {pg['pathogenic_or_likely_pathogenic']:6d}  "
              f"B/LB {pg['benign_or_likely_benign']:6d}  "
              f"frac {frac if frac is None else round(frac, 3)}  "
              f"assumed sev {pg['assumed_severity_mean']:.3f}")
    s = result["severity_assumption_check"]
    print(f"Spearman rho {s['spearman_rho']:.3f}  p {s['p_value']:.3g}  "
          f"(n={s['n_genes']} genes)")
    print(f"wrote clinvar section to {out}")


if __name__ == "__main__":
    main()
