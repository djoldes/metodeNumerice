"""Solver pentru metoda combinata a tangentei."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .base import SolverBase
from .models import Iteration, RealFunction, Result


@dataclass(frozen=True)
class CombinedTangentSolver(SolverBase):
    """Rezolva f(x) = 0 prin metoda combinata a tangentei."""

    f: RealFunction
    derivative: RealFunction

    def solve(
        self,
        *,
        x0: float,
        eps: float = 1e-10,
        max_iterations: int = 100,
    ) -> Result:
        """Calculeaza iteratiile pana la convergenta sau limita stabilita."""
        if not isfinite(x0):
            raise ValueError("Valoarea initiala x0 trebuie sa fie finita.")
        self._validate_iteration_settings(eps, max_iterations)

        x = x0
        rows: list[Iteration] = []
        for n in range(1, max_iterations + 1):
            fx = self._evaluate_1d(self.f, x, "f")
            dfx = self._evaluate_1d(self.derivative, x, "f'")
            if dfx == 0:
                raise ZeroDivisionError(
                    f"Derivata este zero in x[{n - 1}] = {x:.15g}; "
                    "metoda nu poate continua."
                )

            correction_point = x - fx / dfx
            correction_value = self._evaluate_1d(self.f, correction_point, "f")
            next_x = correction_point - correction_value / dfx
            self._ensure_finite(next_x, f"x[{n}]")
            difference = abs(next_x - x)
            rows.append(
                Iteration(
                    n=n,
                    x=next_x,
                    fx=self._evaluate_1d(self.f, next_x, "f"),
                    correction_point=correction_point,
                    correction_value=correction_value,
                    difference=difference,
                )
            )
            x = next_x
            if difference < eps:
                return Result(
                    root=x,
                    iterations=tuple(rows),
                    converged=True,
                    message=f"Convergenta obtinuta dupa {n} iteratii.",
                )

        return Result(
            root=x,
            iterations=tuple(rows),
            converged=False,
            message=(
                f"Nu s-a atins toleranta eps dupa {max_iterations} iteratii. "
                "Verifica x0, intervalul si expresiile introduse."
            ),
        )
