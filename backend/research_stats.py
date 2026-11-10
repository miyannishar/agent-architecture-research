"""Dependency-free statistical helpers shared by benchmark execution and analysis."""
import math
from typing import Optional


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[Optional[float], Optional[float]]:
    """Wilson score interval for a binomial proportion; returns no interval for an empty sample."""
    if trials == 0:
        return None, None
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)
