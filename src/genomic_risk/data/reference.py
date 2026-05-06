"""
data/reference.py
=================
Canonical reference protein sequences for the 12 panel genes.

Source: NCBI RefSeq protein records (public domain).
Sequences are fetched once via Biopython Entrez and cached locally as JSON.
On subsequent runs the cache is loaded instantly — no network needed.

Usage
-----
::

    from genomic_risk.data.reference import load_reference_sequences

    refs = load_reference_sequences()          # fetch + cache on first call
    brca1_ref = refs["BRCA1"]                  # full 1863-aa protein string
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from genomic_risk.config import GENE_PANEL

logger = logging.getLogger(__name__)

# NCBI RefSeq protein accession IDs for the canonical isoforms.
# These are the primary records annotated in ClinVar.
NCBI_PROTEIN_IDS: dict[str, str] = {
    "BRCA1": "NP_009225.1",   # 1863 aa — RING + BRCT domains
    "BRCA2": "NP_000050.3",   # 3418 aa — BRC repeats
    "TP53":  "NP_000537.3",   #  393 aa — TAD + DBD + tetramerisation
    "CFTR":  "NP_000483.3",   # 1480 aa — NBD1/2 + R domain
    "APOE":  "NP_000032.1",   #  317 aa — receptor-binding region
    "PCSK9": "NP_777596.2",   #  692 aa — prodomain + catalytic
    "LDLR":  "NP_000518.1",   #  860 aa — ligand-binding repeats
    "MLH1":  "NP_000240.1",   #  756 aa — ATPase + dimerisation
    "MSH2":  "NP_000242.1",   #  934 aa — mismatch-binding + ATPase
    "PTEN":  "NP_000305.3",   #  403 aa — phosphatase + C2 domain
    "RB1":   "NP_000312.2",   #  928 aa — pocket domain A/B
    "VHL":   "NP_000542.1",   #  213 aa — alpha/beta domains
}

_DEFAULT_CACHE = Path("reference_sequences.json")


def fetch_reference_sequences(
    gene_panel: Optional[list[str]] = None,
    email: str = "genomic_risk@example.com",
    cache_path: Path = _DEFAULT_CACHE,
) -> dict[str, str]:
    """Fetch canonical protein sequences from NCBI Entrez and write to cache.

    Requires an internet connection on first call.  All subsequent calls
    load from the cache file and do not contact NCBI.

    Args:
        gene_panel: Genes to fetch.  Defaults to the full 12-gene panel.
        email: NCBI Entrez requires a contact address for API calls.
        cache_path: JSON file used to persist fetched sequences.

    Returns:
        ``{gene_name: protein_sequence}`` for every gene in ``gene_panel``.

    Raises:
        ImportError: If Biopython is not installed.
    """
    try:
        from Bio import Entrez, SeqIO
    except ImportError as exc:
        raise ImportError(
            "Biopython is required for reference-sequence fetching. "
            "Install it with:  pip install biopython"
        ) from exc

    if gene_panel is None:
        gene_panel = GENE_PANEL

    sequences: dict[str, str] = {}
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as fh:
            sequences = json.load(fh)

    missing = [g for g in gene_panel if g not in sequences]
    if not missing:
        return sequences

    logger.info("Fetching %d reference protein sequences from NCBI…", len(missing))
    Entrez.email = email

    for gene in missing:
        acc = NCBI_PROTEIN_IDS.get(gene)
        if acc is None:
            logger.warning("No NCBI accession registered for '%s' — skipping.", gene)
            continue
        try:
            handle = Entrez.efetch(
                db="protein", id=acc, rettype="fasta", retmode="text"
            )
            record = SeqIO.read(handle, "fasta")
            handle.close()
            sequences[gene] = str(record.seq)
            logger.info("  Fetched  %-6s  %s  (%d aa)", gene, acc, len(record.seq))
        except Exception as exc:  # network errors, parse errors, etc.
            logger.warning("Could not fetch %s (%s): %s", gene, acc, exc)

    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(sequences, fh, indent=2)
    logger.info("Reference sequences cached at %s", cache_path)

    return sequences


def load_reference_sequences(
    cache_path: Path = _DEFAULT_CACHE,
    gene_panel: Optional[list[str]] = None,
    email: str = "genomic_risk@example.com",
) -> dict[str, str]:
    """Load reference sequences from cache, fetching from NCBI if needed.

    Args:
        cache_path: JSON cache written by :func:`fetch_reference_sequences`.
        gene_panel: Genes required.  Defaults to the full 12-gene panel.
        email: Passed to Entrez if a network fetch is triggered.

    Returns:
        ``{gene_name: protein_sequence}`` for all genes that could be retrieved.
    """
    if gene_panel is None:
        gene_panel = GENE_PANEL

    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as fh:
            cached: dict[str, str] = json.load(fh)
        if all(g in cached for g in gene_panel):
            return cached

    return fetch_reference_sequences(
        gene_panel=gene_panel, email=email, cache_path=cache_path
    )
