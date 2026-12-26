"""Minimum predicted Net-R for new entries only. Never gate protective exits."""
import math
from numbers import Real

MIN_ENTRY_R = 0.01  # Existing Medium Edge boundary


def finite_real(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def allowed_entry(edge: float) -> bool:
    return finite_real(edge) and edge >= MIN_ENTRY_R


def entry_veto(score: float, expected_r: float, threshold: float) -> str:
    """Check both the ranking score and the value displayed to the trader."""
    if not all(finite_real(v) for v in (score, expected_r, threshold)):
        return "invalid_ml_edge"
    if min(score, expected_r) <= 0:
        return "non_positive_edge"
    if score != expected_r:
        return "inconsistent_ml_edge"
    if not allowed_entry(expected_r):
        return "low_edge"
    if expected_r < threshold:
        return f"ML E[R] {expected_r:+.3f}R < gate {threshold:+.3f}R"
    return ""
