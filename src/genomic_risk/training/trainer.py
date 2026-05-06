"""
training/trainer.py
===================
Production-ready training loop for :class:`~genomic_risk.models.EpistasisGNN`.

Features
--------
* Mini-batch training via PyTorch Geometric ``DataLoader``.
* Gradient clipping (max_norm=1.0) to prevent catastrophic weight updates
  from high-loss batches.
* AUC-ROC monitoring every ``eval_every`` epochs on a held-out test split.
* ReduceLROnPlateau learning-rate scheduler with configurable patience.
* Early stopping with best-model checkpointing to avoid overfitting.
* :class:`TrainingConfig` dataclass keeps all hyperparameters together and
  makes experiments reproducible.

Typical usage
-------------
::

    from genomic_risk.training.trainer import TrainingConfig, train
    from genomic_risk.models import EpistasisGNN

    config = TrainingConfig()
    model  = EpistasisGNN()
    result = train(model, train_data, test_data, config)
    print(f"Best AUC: {result.best_auc:.4f}")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, roc_auc_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from genomic_risk.models.gnn import EpistasisGNN

logger = logging.getLogger(__name__)


class _FocalLoss(nn.Module):
    """Focal Loss (Lin et al. 2017) for extreme class-imbalance training.

    Automatically down-weights easy examples (high model confidence) so the
    gradient is dominated by the hard examples the model still gets wrong.
    With ~91 % label-0 synthetic data that the model fits by epoch 10, standard
    BCE produces near-zero gradients on those examples anyway — Focal Loss makes
    this explicit and redirects learning capacity to the difficult ClinVar
    patients.

    Formula (per example):
        FL = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: Focusing exponent.  gamma=2 is the standard default; higher
               values suppress easy examples more aggressively.
        alpha: Weight for the positive (sick) class.  Set to 0.75 so sick
               patients receive 3x the gradient of easy negatives on top of
               the automatic difficulty weighting.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.75) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy(pred, target, reduction="none")
        pt = torch.exp(-bce)                                       # confidence in correct class
        alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
        focal_weight = alpha_t * (1.0 - pt) ** self.gamma
        return (focal_weight * bce).mean()


@dataclass
class TrainingConfig:
    """Hyperparameters and training settings.

    Args:
        n_epochs: Maximum number of training epochs.
        batch_size: Number of patient graphs per mini-batch.
        learning_rate: Initial Adam learning rate.
        weight_decay: L2 regularisation coefficient.
        grad_clip_norm: Maximum gradient norm (``torch.nn.utils.clip_grad_norm_``).
        lr_patience: Epochs without loss improvement before reducing LR.
        lr_factor: Multiplicative LR reduction factor.
        early_stop_patience: Epochs without AUC improvement before stopping.
        eval_every: Evaluate on test set every N epochs.
        decision_threshold: Probability threshold for binary classification.
        checkpoint_path: Where to save the best model weights.
        seed: Random seed for reproducibility.
        curriculum_warmup_epochs: Epochs to train on real patients only before
            introducing synthetic epistasis data.  During warmup the model
            learns basic sick/healthy discrimination; after warmup the full
            mixed dataset teaches gene-combination epistasis.  Set to 0 to
            disable curriculum learning and train on the full mix from epoch 1.
    """

    n_epochs: int = 150
    batch_size: int = 16
    learning_rate: float = 5e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    lr_patience: int = 15
    lr_factor: float = 0.5
    early_stop_patience: int = 25
    eval_every: int = 5
    decision_threshold: float = 0.35
    checkpoint_path: str = "best_model.pt"
    seed: int = 42
    curriculum_warmup_epochs: int = 30


@dataclass
class TrainingResult:
    """Output of a completed training run.

    Attributes:
        train_losses: BCE loss per epoch.
        test_aucs: List of ``(epoch, auc)`` tuples recorded every
            ``eval_every`` epochs.
        best_auc: Highest AUC-ROC achieved on the test set.
        best_epoch: Epoch at which ``best_auc`` was reached.
        final_preds: Model predictions on the test set (probabilities).
        final_labels: Ground-truth labels for the test set.
    """

    train_losses: list[float] = field(default_factory=list)
    test_aucs: list[tuple[int, float]] = field(default_factory=list)
    best_auc: float = 0.0
    best_epoch: int = 0
    final_preds: list[float] = field(default_factory=list)
    final_labels: list[float] = field(default_factory=list)


def train(
    model: EpistasisGNN,
    train_data: list[Data],
    test_data: list[Data],
    config: Optional[TrainingConfig] = None,
    warmup_data: Optional[list[Data]] = None,
) -> TrainingResult:
    """Train the GNN and return metrics collected during training.

    The best model weights (by test AUC) are saved to
    ``config.checkpoint_path`` and loaded back before returning.

    Args:
        model: An :class:`~genomic_risk.models.EpistasisGNN` instance.
        train_data: Full training set (ClinVar patients + epistasis examples).
        test_data: Hold-out evaluation set (ClinVar patients only).
        config: Training hyperparameters.  Uses :class:`TrainingConfig`
            defaults if ``None``.
        warmup_data: Optional real-patient-only subset used for curriculum
            learning.  When provided, the first
            ``config.curriculum_warmup_epochs`` epochs train on this data
            alone so the model learns basic sick/healthy discrimination before
            the full synthetic epistasis corpus is introduced.  After warmup,
            training switches to ``train_data`` for the remaining epochs.

    Returns:
        A :class:`TrainingResult` with all collected metrics and the final
        test-set predictions.
    """
    if config is None:
        config = TrainingConfig()

    torch.manual_seed(config.seed)

    # Two loaders: warmup (real patients only) and full (patients + epistasis).
    # If warmup_data is None or curriculum disabled, both point to train_data.
    use_curriculum = (
        warmup_data is not None and config.curriculum_warmup_epochs > 0
    )
    warmup_loader = DataLoader(
        warmup_data if use_curriculum else train_data,
        batch_size=config.batch_size, shuffle=True,
    )
    full_loader = DataLoader(
        train_data, batch_size=config.batch_size, shuffle=True
    )
    test_loader = DataLoader(
        test_data, batch_size=config.batch_size, shuffle=False
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=config.lr_patience,
        factor=config.lr_factor,
    )
    criterion = _FocalLoss(gamma=2.0, alpha=0.75)

    result = TrainingResult()
    epochs_no_improvement = 0

    if use_curriculum:
        logger.info(
            "Training EpistasisGNN for %d epochs | batch=%d | lr=%.4f | "
            "curriculum warmup=%d epochs",
            config.n_epochs, config.batch_size, config.learning_rate,
            config.curriculum_warmup_epochs,
        )
    else:
        logger.info(
            "Training EpistasisGNN for %d epochs | batch=%d | lr=%.4f",
            config.n_epochs, config.batch_size, config.learning_rate,
        )

    for epoch in range(1, config.n_epochs + 1):
        # ---- Curriculum phase switch ----
        in_warmup = use_curriculum and epoch <= config.curriculum_warmup_epochs
        active_loader = warmup_loader if in_warmup else full_loader
        if use_curriculum and epoch == config.curriculum_warmup_epochs + 1:
            logger.info(
                "Epoch %d: warmup complete — switching to full dataset "
                "(%d examples including epistasis)",
                epoch, len(train_data),
            )

        # ---- Train ----
        model.train()
        epoch_loss = 0.0
        for batch in active_loader:
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=config.grad_clip_norm
            )
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(active_loader)
        result.train_losses.append(avg_loss)

        # ---- Evaluate every N epochs ----
        if epoch % config.eval_every == 0:
            model.eval()
            preds_all: list[float] = []
            labels_all: list[float] = []
            with torch.no_grad():
                for batch in test_loader:
                    preds_all.extend(model(batch).tolist())
                    labels_all.extend(batch.y.tolist())

            auc = roc_auc_score(labels_all, preds_all)
            result.test_aucs.append((epoch, auc))
            scheduler.step(avg_loss)

            phase = "warmup" if in_warmup else "full  "
            logger.info(
                "Epoch %3d/%d [%s] | loss=%.4f | AUC=%.4f | lr=%.5f",
                epoch, config.n_epochs, phase, avg_loss, auc,
                optimizer.param_groups[0]["lr"],
            )

            if not in_warmup:
                if auc > result.best_auc:
                    result.best_auc = auc
                    result.best_epoch = epoch
                    epochs_no_improvement = 0
                    torch.save(model.state_dict(), config.checkpoint_path)
                else:
                    epochs_no_improvement += 1
                    if epochs_no_improvement >= config.early_stop_patience:
                        logger.info(
                            "Early stopping at epoch %d — no AUC improvement for %d epochs",
                            epoch, config.early_stop_patience,
                        )
                        break

    # Reload best weights
    if Path(config.checkpoint_path).exists():
        model.load_state_dict(
            torch.load(config.checkpoint_path, map_location="cpu")
        )

    # Final evaluation
    model.eval()
    final_preds: list[float] = []
    final_labels: list[float] = []
    with torch.no_grad():
        for batch in test_loader:
            final_preds.extend(model(batch).tolist())
            final_labels.extend(batch.y.tolist())

    result.final_preds = final_preds
    result.final_labels = final_labels

    binary_preds = [1 if p > config.decision_threshold else 0 for p in final_preds]
    final_auc = roc_auc_score(final_labels, final_preds)
    accuracy = sum(p == t for p, t in zip(binary_preds, final_labels)) / len(final_labels)

    logger.info("=" * 50)
    logger.info("FINAL TEST RESULTS")
    logger.info("  AUC-ROC : %.4f", final_auc)
    logger.info("  Accuracy: %.4f (%.1f%%)", accuracy, accuracy * 100)
    logger.info("  Best AUC: %.4f at epoch %d", result.best_auc, result.best_epoch)
    logger.info(
        "\n%s",
        classification_report(
            final_labels, binary_preds, target_names=["Healthy", "Sick"], digits=3
        ),
    )

    return result
