"""Solver factory for the revised ADSS pipeline."""
from __future__ import annotations

from src.data.models import SolverType
from src.qbaf.isbp_solver import ISBPSolver


class LegacyNormalizedRatioSolver:
    """Deprecated custom ratio operator kept only for backward compatibility.

    This operator is not standard Quadratic Energy semantics and must not be used
    in the revised principal experiments.
    """

    solver_name = "legacy_normalized_ratio"

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "legacy_normalized_ratio is not part of the revised principal experiments. "
            "Use solver='isbp'."
        )


def get_solver(
    solver_type: SolverType | str = SolverType.ISBP,
    tolerance: float = 1e-6,
    max_iterations: int = 1000,
):
    value = solver_type.value if isinstance(solver_type, SolverType) else str(solver_type)
    if value == SolverType.ISBP.value:
        return ISBPSolver(tolerance=tolerance, max_iterations=max_iterations)
    if value == SolverType.LEGACY_NORMALIZED_RATIO.value:
        return LegacyNormalizedRatioSolver()
    if value in {"df_quad", "qe_semantics"}:
        raise ValueError(
            f"Deprecated misleading solver name '{value}'. "
            "Use 'isbp' or 'legacy_normalized_ratio'."
        )
    raise ValueError(f"Unknown solver type: {value}")
