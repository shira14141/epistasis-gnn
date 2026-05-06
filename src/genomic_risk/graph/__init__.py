"""graph sub-package: gene interaction graph construction and PyG conversion."""

from genomic_risk.graph.builder import build_interaction_graph
from genomic_risk.graph.converter import networkx_to_pyg_template, profile_to_pyg_data

__all__ = [
    "build_interaction_graph",
    "networkx_to_pyg_template",
    "profile_to_pyg_data",
]
