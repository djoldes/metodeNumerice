"""Solver pentru metoda Jacobi, formulata ca iteratie de punct fix."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .base import SolverBase
from .models import (
    FixedPointSystemIteration,
    FixedPointSystemResult,
    RealFunction2D,
)


@dataclass(frozen=True)
class JacobiSystemSolver(SolverBase):
    """Rezolva x = F(x, y), y = G(x, y) prin metoda Jacobi."""

    f: RealFunction2D
    g: RealFunction2D

    def solve(
        self,
        *,
        x0: float,
        y0: float,
        eps: float = 1e-10,
        max_iterations: int = 100,
    ) -> FixedPointSystemResult:
        if not isfinite(x0) or not isfinite(y0):
            raise ValueError("Valorile initiale x0 si y0 trebuie sa fie finite.")
        self._validate_iteration_settings(eps, max_iterations)

        x = x0
        y = y0
        rows: list[FixedPointSystemIteration] = []

        for n in range(1, max_iterations + 1):
            next_x = self._evaluate_2d(self.f, x, y, "F")
            next_y = self._evaluate_2d(self.g, x, y, "G")
            difference_x = abs(next_x - x)
            difference_y = abs(next_y - y)
            self._ensure_finite(difference_x, "|x[n] - x[n-1]|")
            self._ensure_finite(difference_y, "|y[n] - y[n-1]|")
            rows.append(
                FixedPointSystemIteration(
                    n=n,
                    x=next_x,
                    y=next_y,
                    difference_x=difference_x,
                    difference_y=difference_y,
                )
            )
            x = next_x
            y = next_y

            if difference_x < eps and difference_y < eps:
                return FixedPointSystemResult(
                    x=x,
                    y=y,
                    iterations=tuple(rows),
                    converged=True,
                    message=f"Convergenta obtinuta dupa {n} iteratii.",
                )

        return FixedPointSystemResult(
            x=x,
            y=y,
            iterations=tuple(rows),
            converged=False,
            message=(
                f"Nu s-a atins toleranta eps dupa {max_iterations} iteratii. "
                "Verifica punctul initial si functiile introduse."
            ),
        )


FixedPointSystemSolver = JacobiSystemSolver
