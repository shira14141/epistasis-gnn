"""
data/clinvar.py
===============
Download, parse, and score variants from the NIH ClinVar database.

What ClinVar is
---------------
ClinVar (https://www.ncbi.nlm.nih.gov/clinvar/) is a public NIH archive of
reported associations between DNA variants and clinical significance.  The
``variant_summary.txt.gz`` tab-separated file contains one row per variant
with fields such as gene name, clinical significance (Pathogenic / Benign /
…), review status, and chromosomal position.

Module responsibilities
-----------------------
1. :func:`download_clinvar` — stream the file to disk if not already cached.
2. :func:`load_clinvar_panel` — parse and filter the file to our gene panel,
   keeping only GRCh38 entries.
3. :func:`compute_severity_score` — combine clinical significance, review
   confidence, and submitter count into a single [0, 1] severity score.
4. :func:`build_severity_lookup` — return a ``{(gene, position): score}`` dict
   that :func:`~genomic_risk.data.features.profile_to_feature_matrix` can
   consume.
5. :func:`build_variant_pools` — split variants into pathogenic / benign /
   uncertain pools for realistic patient generation.
6. :func:`generate_clinvar_patient` — create a
   :class:`~genomic_risk.data.models.MutationProfile` sampled from real
   ClinVar variants.
"""

from __future__ import annotations

import gzip
import logging
import os
import random
from typing import Optional

import numpy as np
import pandas as pd
import requests

from genomic_risk.config import (
    CLNSIG_TO_SCORE,
    GENE_PANEL,
    GENE_TO_IDX,
    REVIEW_STATUS_CONFIDENCE,
)
from genomic_risk.data.models import MutationProfile, SingleMutation

logger = logging.getLogger(__name__)

# Official NIH FTP URL — updated monthly.
_CLINVAR_URL = (
    "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/"
    "variant_summary.txt.gz"
)

# Only the columns we actually use — parsing all 50+ columns is wasteful.
_COLS_NEEDED = [
    "GeneSymbol",
    "ClinicalSignificance",
    "PhenotypeList",
    "ReviewStatus",
    "ReferenceAllele",
    "AlternateAllele",
    "PositionVCF",
    "Assembly",
    "NumberSubmitters",
]


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_clinvar(dest_path: str = "variant_summary.txt.gz") -> str:
    """Download the ClinVar variant summary file if it is not already cached.

    The file is streamed in 1 MB chunks to avoid loading ~100 MB into RAM at
    once.

    Args:
        dest_path: Local file path to save the gzipped file.

    Returns:
        The absolute path to the cached file.

    Raises:
        requests.HTTPError: If the download request fails with a non-2xx status.
    """
    if os.path.exists(dest_path):
        logger.info("ClinVar file already cached at %s", dest_path)
        return os.path.abspath(dest_path)

    logger.info("Downloading ClinVar variant summary (~100 MB)…")
    response = requests.get(_CLINVAR_URL, stream=True, timeout=120)
    response.raise_for_status()

    total_bytes = int(response.headers.get("content-length", 0))
    downloaded = 0
    chunk_size = 1024 * 1024  # 1 MB

    with open(dest_path, "wb") as fh:
        for chunk in response.iter_content(chunk_size=chunk_size):
            fh.write(chunk)
            downloaded += len(chunk)
            if total_bytes:
                pct = downloaded / total_bytes * 100
                print(f"\r  {pct:.1f}% ({downloaded / 1e6:.0f} / {total_bytes / 1e6:.0f} MB)", end="")

    print()
    logger.info("Download complete: %s", dest_path)
    return os.path.abspath(dest_path)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def load_clinvar_panel(
    clinvar_path: str,
    gene_panel: Optional[list[str]] = None,
    chunksize: int = 50_000,
) -> pd.DataFrame:
    """Parse the ClinVar file and filter to our gene panel + GRCh38 build.

    Reads in chunks of ``chunksize`` rows to stay within available RAM — the
    full file expands to ~1–2 GB uncompressed and cannot be loaded at once on
    most machines.  Each chunk is filtered immediately so only the tiny subset
    of panel variants accumulates in memory.

    Args:
        clinvar_path: Path to the gzipped ClinVar variant summary file.
        gene_panel: List of gene symbols to keep.  Defaults to
            :data:`~genomic_risk.config.GENE_PANEL`.
        chunksize: Rows per chunk (default 50 000).  Reduce if you still see
            memory errors; increase for faster parsing on high-RAM machines.

    Returns:
        A :class:`pandas.DataFrame` with columns from :data:`_COLS_NEEDED`,
        restricted to GRCh38 variants that overlap our gene panel.
    """
    if gene_panel is None:
        gene_panel = GENE_PANEL

    logger.info("Parsing ClinVar file in chunks (this may take ~60 seconds)…")

    panel_pattern = "|".join(gene_panel)
    kept_chunks: list[pd.DataFrame] = []

    with gzip.open(clinvar_path, "rt", encoding="utf-8") as fh:
        reader = pd.read_csv(
            fh,
            sep="\t",
            usecols=_COLS_NEEDED,
            low_memory=False,
            chunksize=chunksize,
            on_bad_lines="skip",   # malformed rows (extra tabs) crash the C parser
        )
        for chunk in reader:
            chunk = chunk[chunk["Assembly"] == "GRCh38"]
            chunk = chunk[chunk["GeneSymbol"].str.contains(panel_pattern, na=False)]
            if not chunk.empty:
                kept_chunks.append(chunk)

    df = (
        pd.concat(kept_chunks, ignore_index=True)
        if kept_chunks
        else pd.DataFrame(columns=_COLS_NEEDED)
    )

    logger.info(
        "Loaded %d panel variants from ClinVar (GRCh38, %d genes)",
        len(df),
        len(gene_panel),
    )
    return df


# ---------------------------------------------------------------------------
# Severity scoring
# ---------------------------------------------------------------------------


def compute_severity_score(
    clnsig: str,
    review_status: str,
    n_submitters: int | float,
) -> float:
    """Derive a [0, 1] severity score for one ClinVar variant.

    Combines three evidence signals:

    1. **Clinical significance** — base score from :data:`~genomic_risk.config.CLNSIG_TO_SCORE`.
    2. **Review status** — confidence multiplier from :data:`~genomic_risk.config.REVIEW_STATUS_CONFIDENCE`.
    3. **Submitter count** — logarithmic boost blended with the review-status
       multiplier (70 % review weight, 30 % submitter weight).

    Final formula::

        final_confidence = 0.7 × review_confidence + 0.3 × log_boost
        score = base × final_confidence + 0.5 × (1 − final_confidence)

    At full confidence (1.0) the base score is returned unchanged; at minimum
    confidence (0.5) every variant collapses toward 0.5 (maximum uncertainty).

    Args:
        clnsig: ClinVar ClinicalSignificance string (may contain pipes or semicolons).
        review_status: ClinVar ReviewStatus string.
        n_submitters: Number of submitting labs.

    Returns:
        A float clipped to [0.0, 1.0].
    """
    # Normalise: take first entry if pipe- or semicolon-delimited
    clnsig_clean = str(clnsig).strip().split("|")[0].split(";")[0].strip()
    base_score = CLNSIG_TO_SCORE.get(clnsig_clean, 0.4)

    review_clean = str(review_status).strip()
    review_conf = REVIEW_STATUS_CONFIDENCE.get(review_clean, 0.55)

    # Submitter boost: log10 scale, capped at 1.0 for ≥10 submitters
    n_sub = max(1, int(n_submitters)) if pd.notna(n_submitters) else 1
    submitter_boost = min(np.log10(max(n_sub, 1)), 1.0)

    final_confidence = 0.7 * review_conf + 0.3 * submitter_boost
    final_score = base_score * final_confidence + 0.5 * (1.0 - final_confidence)

    return float(np.clip(final_score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Lookup table
# ---------------------------------------------------------------------------


def build_severity_lookup(
    clinvar_df: pd.DataFrame,
    gene_panel: Optional[list[str]] = None,
) -> tuple[dict[tuple[str, int], float], dict[str, set[str]]]:
    """Build ``(gene, position) → severity`` and ``gene → diseases`` mappings.

    When the same variant position appears multiple times (e.g. reported by
    different labs), we keep the highest-confidence score.

    Args:
        clinvar_df: Filtered ClinVar DataFrame from :func:`load_clinvar_panel`.
        gene_panel: Gene symbols to consider.  Defaults to
            :data:`~genomic_risk.config.GENE_PANEL`.

    Returns:
        A tuple of:

        * ``severity_lookup`` — ``{(gene_name, chromosomal_position): score}``
        * ``gene_to_diseases`` — ``{gene_name: set_of_disease_strings}`` for
          pathogenic variants (score ≥ 0.75).
    """
    if gene_panel is None:
        gene_panel = GENE_PANEL

    severity_lookup: dict[tuple[str, int], float] = {}
    gene_to_diseases: dict[str, set[str]] = {g: set() for g in gene_panel}

    for _, row in clinvar_df.iterrows():
        # Normalise multi-gene symbols to the primary gene
        gene = str(row["GeneSymbol"]).split(";")[0].split(":")[0].strip()
        if gene not in GENE_TO_IDX:
            continue

        position = row["PositionVCF"]
        if not pd.notna(position) or int(position) < 0:
            continue

        score = compute_severity_score(
            row["ClinicalSignificance"],
            row["ReviewStatus"],
            row["NumberSubmitters"],
        )
        key = (gene, int(position))

        # Keep the higher-confidence score when duplicates exist
        if key not in severity_lookup or score > severity_lookup[key]:
            severity_lookup[key] = score

        # Track disease associations for highly pathogenic variants
        if score >= 0.75 and pd.notna(row.get("PhenotypeList")):
            for disease in str(row["PhenotypeList"]).split("|")[:3]:
                d = disease.strip()
                if d and d not in ("not specified", "not provided", "See cases"):
                    gene_to_diseases[gene].add(d)

    logger.info("Severity lookup built: %d variants", len(severity_lookup))
    return severity_lookup, gene_to_diseases


# ---------------------------------------------------------------------------
# Variant pools
# ---------------------------------------------------------------------------


def build_variant_pools(
    clinvar_df: pd.DataFrame,
    gene_panel: Optional[list[str]] = None,
) -> tuple[list, list, list]:
    """Split ClinVar variants into pathogenic, benign, and uncertain pools.

    Each pool entry is a tuple ``(gene, position, clnsig_label, severity_score)``.
    These pools are consumed by :func:`generate_clinvar_patient`.

    Args:
        clinvar_df: Filtered ClinVar DataFrame.
        gene_panel: Gene panel to restrict variants to.

    Returns:
        A tuple ``(pathogenic_pool, benign_pool, uncertain_pool)``.
    """
    if gene_panel is None:
        gene_panel = GENE_PANEL

    pathogenic_pool: list = []
    benign_pool: list = []
    uncertain_pool: list = []

    for _, row in clinvar_df.iterrows():
        gene = str(row["GeneSymbol"]).split(";")[0].split(":")[0].strip()
        if gene not in GENE_TO_IDX:
            continue

        position = row["PositionVCF"]
        if not pd.notna(position) or int(position) < 0:
            continue

        clnsig = str(row["ClinicalSignificance"]).strip()
        score = compute_severity_score(
            clnsig, row["ReviewStatus"], row["NumberSubmitters"]
        )
        entry = (gene, int(position), clnsig, score)

        clnsig_lower = clnsig.lower()
        if (
            "pathogenic" in clnsig_lower
            and "likely" not in clnsig_lower
            and "conflicting" not in clnsig_lower
        ) or "likely_pathogenic" in clnsig_lower or "likely pathogenic" in clnsig_lower:
            pathogenic_pool.append(entry)
        elif "benign" in clnsig_lower and "likely" not in clnsig_lower:
            benign_pool.append(entry)
        elif "likely_benign" in clnsig_lower or "likely benign" in clnsig_lower:
            benign_pool.append(entry)
        elif "uncertain" in clnsig_lower:
            uncertain_pool.append(entry)

    logger.info(
        "Variant pools — pathogenic: %d, benign: %d, uncertain: %d",
        len(pathogenic_pool), len(benign_pool), len(uncertain_pool),
    )
    return pathogenic_pool, benign_pool, uncertain_pool


# ---------------------------------------------------------------------------
# Patient generation from ClinVar
# ---------------------------------------------------------------------------


def generate_clinvar_patient(
    patient_id: str,
    is_sick: bool,
    pathogenic_pool: list,
    benign_pool: list,
    uncertain_pool: list,
) -> MutationProfile:
    """Generate a patient profile sampled entirely from real ClinVar variants.

    Biological realism:
    * Sick patients draw 2–4 pathogenic variants, 0–1 uncertain, 0–1 benign.
    * Healthy patients draw 2–5 benign variants, 0–2 uncertain, and have a
      10 % chance of carrying one pathogenic variant (healthy carrier — a
      biologically documented phenomenon, e.g. BRCA1 carriers without cancer).

    Args:
        patient_id: Unique identifier for the generated patient.
        is_sick: ``True`` for a disease-positive patient.
        pathogenic_pool: List of ``(gene, pos, clnsig, score)`` tuples for
            pathogenic variants (from :func:`build_variant_pools`).
        benign_pool: Benign variant pool.
        uncertain_pool: Uncertain-significance variant pool.

    Returns:
        A :class:`~genomic_risk.data.models.MutationProfile` with real
        ClinVar variants and ``in_clinvar=True`` on every mutation.
    """
    profile = MutationProfile(patient_id=patient_id)

    def _add_from_pool(pool: list, n: int) -> None:
        """Sample ``n`` variants from ``pool`` and add them to ``profile``."""
        if not pool or n <= 0:
            return
        for gene, position, clnsig, score in random.sample(pool, min(n, len(pool))):
            profile.add_mutation(
                SingleMutation(
                    gene_name=gene,
                    position=position,
                    wt_aa="N/A",
                    mut_aa="N/A",
                    severity=score,
                    in_clinvar=True,
                    clinvar_significance=clnsig,
                )
            )

    if is_sick:
        _add_from_pool(pathogenic_pool, random.randint(2, 4))
        _add_from_pool(uncertain_pool, random.randint(0, 1))
        _add_from_pool(benign_pool, random.randint(0, 1))
    else:
        # Strictly benign variants only.  Uncertain-significance variants score
        # 0.4 severity and carriers of 1 pathogenic variant both blur the
        # sick/healthy boundary, causing the model to learn a falsely high
        # baseline risk for any mutation.  Keeping healthy patients clean
        # anchors the model's minimum output near zero.
        _add_from_pool(benign_pool, random.randint(3, 6))

    return profile
