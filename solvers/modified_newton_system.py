"""Solver pentru metoda Newton cu Jacobianul fixat initial."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .base import SolverBase
from .models import NewtonSystemIteration, NewtonSystemResult, RealFunction2D


@dataclass(frozen=True)
class ModifiedNewtonSystemSolver(SolverBase):
    """Rezolva sistemul Newton cu Jacobianul calculat in punctul initial."""

    f: RealFunction2D
    g: RealFunction2D
    fx: RealFunction2D
    fy: RealFunction2D
    gx: RealFunction2D
    gy: RealFunction2D

    def solve(
        self,
        *,
        x0: float,
        y0: float,
        eps: float = 1e-10,
        max_iterations: int = 100,
    ) -> NewtonSystemResult:
        if not isfinite(x0) or not isfinite(y0):
            raise ValueError("Valorile initiale x0 si y0 trebuie sa fie finite.")
        self._validate_iteration_settings(eps, max_iterations)

        fx0 = self._evaluate_2d(self.fx, x0, y0, "dF/dx")
        fy0 = self._evaluate_2d(self.fy, x0, y0, "dF/dy")
        gx0 = self._evaluate_2d(self.gx, x0, y0, "dG/dx")
        gy0 = self._evaluate_2d(self.gy, x0, y0, "dG/dy")
        determinant = fx0 * gy0 - fy0 * gx0
        if determinant == 0:
            raise ZeroDivisionError(
                f"Jacobianul este singular in punctul initial "
                f"({x0:.15g}, {y0:.15g})."
            )
        self._ensure_finite(determinant, "determinantul jacobianului")

        x = x0
        y = y0
        rows: list[NewtonSystemIteration] = []

        for n in range(1, max_iterations + 1):
            f_value = self._evaluate_2d(self.f, x, y, "F")
            g_value = self._evaluate_2d(self.g, x, y, "G")

            dx = -(f_value * gy0 - g_value * fy0) / determinant
            dy = -(fx0 * g_value - gx0 * f_value) / determinant
            self._ensure_finite(dx, "corectia dx")
            self._ensure_finite(dy, "corectia dy")

            next_x = x + dx
            next_y = y + dy
            self._ensure_finite(next_x, "x")
            self._ensure_finite(next_y, "y")
            difference = max(abs(dx), abs(dy))

            next_f = self._evaluate_2d(self.f, next_x, next_y, "F")
            next_g = self._evaluate_2d(self.g, next_x, next_y, "G")
            rows.append(
                NewtonSystemIteration(
                    n=n,
                    x=next_x,
                    y=next_y,
                    f_value=next_f,
                    g_value=next_g,
                    determinant=determinant,
                    difference=difference,
                )
            )

            x = next_x
            y = next_y
            if difference < eps:
                return NewtonSystemResult(
                    x=x,
                    y=y,
                    iterations=tuple(rows),
                    converged=True,
                    message=f"Convergenta obtinuta dupa {n} iteratii.",
                )

        return NewtonSystemResult(
            x=x,
            y=y,
            iterations=tuple(rows),
            converged=False,
            message=(
                f"Nu s-a atins toleranta eps dupa {max_iterations} iteratii. "
                "Verifica punctul initial si expresiile introduse."
            ),
        )
