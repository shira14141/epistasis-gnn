"""clinical sub-package: reproductive genetic counselling tools."""

from genomic_risk.clinical.couple_calculator import (
    CoupleRiskResult,
    calculate_couple_risk,
)

__all__ = ["CoupleRiskResult", "calculate_couple_risk"]
