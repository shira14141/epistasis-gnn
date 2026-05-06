"""
models/gnn.py
=============
Graph Attention Network for polygenic disease risk prediction.

Architecture overview
---------------------
::

    Node features (5)
        │
        ▼
    GATConv Layer 1: 5 → 32, 4 heads, concat=True, edge_dim=1
        │  output: 32 × 4 = 128 features per node
        ▼
    LayerNorm(128) + ELU + Dropout
        │    ← EdgeDropout applied here during training
        ▼
    GATConv Layer 2: 128 → 32, 1 head, edge_dim=1
        │  output: 32 features per node
        ▼
    LayerNorm(32) + ELU
        │
        ▼
    Pathway pooling  (12 nodes → one 32-dim vector per pathway → concatenated)
        │  The 5 pathways (DNA Repair, Mismatch Repair, Tumour Suppression,
        │  Cholesterol, Channelopathy) each produce their own pooled vector.
        │  Concatenating them gives the MLP a separate "damage channel"
        │  for each biological circuit.
        ▼
    MLP: (32 × n_pathways) → 64 → 16 → 1
        │
        ▼
    Sigmoid → P(disease) ∈ [0, 1]

Key design decisions
--------------------
* **EdgeDropout**: During training, edge weights are randomly zeroed with
  probability ``edge_dropout``.  This forces the attention mechanism to produce
  different node representations depending on whether an edge is present —
  the fundamental requirement for the GNN to actually use graph topology.
  Without this, the model can achieve low loss by ignoring edges entirely
  (since node features alone are sufficient for the severity-threshold signal).

* **Pathway pooling**: Replaces ``global_mean_pool``.  Instead of averaging all
  12 gene nodes into a single vector, each biological pathway produces its own
  pooled vector, which are then concatenated.  The downstream MLP can therefore
  learn that "DNA Repair pathway disrupted" and "Cholesterol pathway disrupted"
  are different risk signatures — something global pooling cannot represent
  because it collapses all pathway information into one undifferentiated mean.

* **edge_dim=1 in GATConv**: biological interaction weights feed directly into
  attention coefficient computation, so the model learns how to weight each
  gene-gene interaction.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool

# Default pathway → node-index mapping for the 12-gene panel.
# Matches GENE_PANEL order: BRCA1=0, BRCA2=1, TP53=2, CFTR=3, APOE=4,
#                           PCSK9=5, LDLR=6, MLH1=7, MSH2=8, PTEN=9, RB1=10, VHL=11
_DEFAULT_PATHWAY_INDICES: list[list[int]] = [
    [0, 1],           # HR Repair:          BRCA1, BRCA2  (direct HR reaction partners)
    [2],              # p53 Checkpoint:     TP53 alone (master hub — bridges HR, cell-cycle, apoptosis)
    [7, 8],           # Mismatch Repair:    MLH1, MSH2
    [9, 10, 11],      # Tumour Suppression: PTEN, RB1, VHL
    [4, 5, 6],        # Cholesterol:        APOE, PCSK9, LDLR
    [3],              # Channelopathy:      CFTR
]
_N_GENES = 12


class EpistasisGNN(nn.Module):
    """Graph Attention Network mapping a patient's gene-mutation graph to
    a disease-risk probability.

    Args:
        in_channels: Input features per gene node (default 5).
        hidden_channels: Hidden representation width (default 32).
        heads: Attention heads in Layer 1 (default 4).
        dropout: Dropout probability on node features (default 0.3).
        edge_dropout: Fraction of edges zeroed during training (default 0.15).
            Forces the model to learn edge-dependent representations.
        pathway_indices: List of lists, each giving the node indices belonging
            to one biological pathway.  Defaults to the 5-pathway partition of
            the 12-gene panel.  Pass ``None`` to fall back to global_mean_pool
            (backward-compatible behaviour).
    """

    def __init__(
        self,
        in_channels: int = 5,
        hidden_channels: int = 32,
        heads: int = 4,
        dropout: float = 0.3,
        edge_dropout: float = 0.15,
        pathway_indices: Optional[list[list[int]]] = _DEFAULT_PATHWAY_INDICES,
    ) -> None:
        super().__init__()
        self.dropout_rate  = dropout
        self.edge_dropout  = edge_dropout
        self.pathway_indices = pathway_indices

        # ---- Layer 1: 5 → 128 (32 × 4 heads) ----
        self.conv1 = GATConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
            edge_dim=1,
            fill_value="mean",
        )

        # ---- Layer 2: 128 → 32 (single head) ----
        self.conv2 = GATConv(
            in_channels=hidden_channels * heads,
            out_channels=hidden_channels,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
            edge_dim=1,
            fill_value="mean",
        )

        self.norm1 = nn.LayerNorm(hidden_channels * heads)
        self.norm2 = nn.LayerNorm(hidden_channels)

        # MLP input size depends on pooling strategy
        if pathway_indices is not None:
            mlp_in = hidden_channels * len(pathway_indices)   # 32 × 5 = 160
        else:
            mlp_in = hidden_channels                           # 32

        self.classifier = nn.Sequential(
            nn.Linear(mlp_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, data: Data) -> torch.Tensor:
        """Map a batched patient graph to per-patient disease probabilities.

        Args:
            data: PyG Data / Batch with ``x``, ``edge_index``, ``edge_attr``,
                and ``batch`` attributes.

        Returns:
            FloatTensor of shape ``(batch_size,)`` — P(disease) per patient.
        """
        x          = data.x
        edge_index = data.edge_index
        edge_attr  = data.edge_attr
        batch      = data.batch

        # ── EdgeDropout ──────────────────────────────────────────────────
        # Randomly zero edge weights during training.  This creates a training
        # signal that rewards the model for producing different representations
        # when a pathway edge is present vs absent — the prerequisite for using
        # graph topology to detect epistasis.
        if self.training and self.edge_dropout > 0:
            keep = torch.bernoulli(
                torch.full((edge_attr.size(0),), 1.0 - self.edge_dropout,
                           device=edge_attr.device)
            )
            edge_attr = edge_attr * keep.unsqueeze(1)

        # ── Message passing ──────────────────────────────────────────────
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.norm1(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)

        x = self.conv2(x, edge_index, edge_attr=edge_attr)
        x = self.norm2(x)
        x = F.elu(x)

        # ── Pooling ──────────────────────────────────────────────────────
        if self.pathway_indices is not None:
            x = self._pathway_pool(x, batch)
        else:
            x = global_mean_pool(x, batch)

        return self.classifier(x).squeeze(-1)

    def _pathway_pool(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Aggregate node embeddings per biological pathway, then concatenate.

        Each graph in the batch always has exactly ``_N_GENES`` nodes.  We
        reshape the flat node tensor into (batch_size, n_genes, hidden), select
        the indices belonging to each pathway, mean-pool within each pathway,
        and concatenate the pathway vectors.

        Returns:
            FloatTensor of shape ``(batch_size, hidden × n_pathways)``.
        """
        batch_size = int(batch.max().item()) + 1
        # x: [batch_size × _N_GENES, hidden] → [batch_size, _N_GENES, hidden]
        x_3d = x.view(batch_size, _N_GENES, -1)

        pathway_reps = [
            x_3d[:, indices, :].mean(dim=1)   # [batch_size, hidden]
            for indices in self.pathway_indices
        ]
        return torch.cat(pathway_reps, dim=1)  # [batch_size, hidden × n_pathways]

    def __repr__(self) -> str:  # type: ignore[override]
        pool_str = (
            f"pathway_pool(n={len(self.pathway_indices)})"
            if self.pathway_indices is not None
            else "global_mean_pool"
        )
        return (
            f"{self.__class__.__name__}("
            f"in={self.conv1.in_channels}, "
            f"hidden={self.conv2.out_channels}, "
            f"heads={self.conv1.heads}, "
            f"edge_dropout={self.edge_dropout}, "
            f"pool={pool_str})"
        )
