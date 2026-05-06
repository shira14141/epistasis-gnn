"""training sub-package: synthetic data generation and model training."""

from genomic_risk.training.synthetic import generate_synthetic_patient
from genomic_risk.training.trainer import TrainingConfig, train

__all__ = ["generate_synthetic_patient", "TrainingConfig", "train"]
