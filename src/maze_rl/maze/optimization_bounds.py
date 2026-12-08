"""Certified bounds for the induced-path optimization model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CertifiedInducedPathBounds:
    """A solver-certified upper bound for one grid geometry."""

    maximum_joint_objective: int
    maximum_opposing_steps: int
    path_length_at_joint_optimum: int
    source: str


# The certificate is specific to the CP-SAT model in optimize_maze.py:
# objective = 2 * selected_cells - Manhattan_distance
#            = optimal_path_length + 2 + 2 * opposing_steps.
CERTIFIED_INDUCED_PATH_BOUNDS: dict[tuple[int, int], CertifiedInducedPathBounds] = {
    (11, 11): CertifiedInducedPathBounds(
        maximum_joint_objective=150,
        maximum_opposing_steps=36,
        path_length_at_joint_optimum=76,
        source="data/optimized/max_opposing.json",
    ),
}


def certified_induced_path_bounds(
    height: int,
    width: int,
) -> CertifiedInducedPathBounds | None:
    """Return certified bounds for ``(height, width)``, if available."""

    return CERTIFIED_INDUCED_PATH_BOUNDS.get((height, width))

