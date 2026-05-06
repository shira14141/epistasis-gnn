"""
graph/converter.py
==================
Convert NetworkX graph and MutationProfile objects into PyTorch Geometric
(PyG) Data objects that the GNN can consume.

Why PyG format?
---------------
PyTorch Geometric represents a graph as:
* ``x``          — node feature matrix, shape (num_nodes, num_features)
* ``edge_index`` — adjacency in COO format, shape (2, num_edges × 2) for
                   undirected graphs (each edge stored in both directions)
* ``edge_attr``  — per-edge features, shape (num_edges × 2, 1) here (weight)
* ``y``          — optional graph-level label (disease: 1.0, healthy: 0.0)
* ``batch``      — node-to-graph assignment tensor, added by DataLoader

Usage pattern
-------------
Call :func:`networkx_to_pyg_template` **once** after constructing the gene
interaction graph.  The returned ``(edge_index, edge_attr)`` tensors are the
same for every patient (the graph topology does not change).  Then call
:func:`profile_to_pyg_data` once per patient to add patient-specific node
features and the optional label.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

from genomic_risk.config import GENE_TO_IDX
from genomic_risk.data.features import profile_to_feature_matrix
from genomic_risk.data.models import MutationProfile

try:
    import networkx as nx
except ImportError as exc:  # pragma: no cover
    raise ImportError("networkx is required for graph conversion") from exc


def networkx_to_pyg_template(
    G: "nx.Graph",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a NetworkX gene-interaction graph to PyG edge tensors.

    Both directions of each undirected edge are added (i→j and j→i) so that
    the ``GATConv`` layers receive messages from all neighbours in both
    directions, as expected by PyG's message-passing convention.

    Args:
        G: An undirected NetworkX graph whose nodes are gene names present in
           ``GENE_TO_IDX``.  Edges must have a ``weight`` attribute.

    Returns:
        A tuple ``(edge_index, edge_attr)`` where:

        * ``edge_index`` — ``LongTensor`` of shape ``(2, 2 × num_edges)``.
        * ``edge_attr``  — ``FloatTensor`` of shape ``(2 × num_edges, 1)``.

    Raises:
        ValueError: If any node in ``G`` is not in ``GENE_TO_IDX``.
    """
    for node in G.nodes():
        if node not in GENE_TO_IDX:
            raise ValueError(
                f"Gene '{node}' is in the graph but not in GENE_TO_IDX. "
                "Update GENE_PANEL in config.py."
            )

    src_list: list[int] = []
    dst_list: list[int] = []
    weights: list[float] = []

    for u, v, data in G.edges(data=True):
        src = GENE_TO_IDX[u]
        dst = GENE_TO_IDX[v]
        w = float(data.get("weight", 1.0))

        # Add both directions for undirected message passing
        src_list.extend([src, dst])
        dst_list.extend([dst, src])
        weights.extend([w, w])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float).unsqueeze(1)

    return edge_index, edge_attr


def profile_to_pyg_data(
    profile: MutationProfile,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    label: Optional[float] = None,
    severity_lookup: Optional[dict[tuple[str, int], float]] = None,
) -> Data:
    """Convert a patient :class:`~genomic_risk.data.models.MutationProfile` to a PyG ``Data`` object.

    Args:
        profile: The patient's mutation profile.
        edge_index: Graph edge indices from :func:`networkx_to_pyg_template`.
        edge_attr: Graph edge attributes from :func:`networkx_to_pyg_template`.
        label: Optional ground-truth label — ``1.0`` for disease-positive,
            ``0.0`` for healthy.  Set ``None`` for inference on unlabelled data.
        severity_lookup: Optional ClinVar severity lookup dict passed through
            to :func:`~genomic_risk.data.features.profile_to_feature_matrix`.

    Returns:
        A :class:`torch_geometric.data.Data` object ready for the GNN.
    """
    feature_matrix = profile_to_feature_matrix(profile, severity_lookup=severity_lookup)
    x = torch.tensor(feature_matrix, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    if label is not None:
        data.y = torch.tensor([label], dtype=torch.float)

    return data
