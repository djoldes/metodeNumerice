"""Solver pentru metoda Euler explicita de integrare numerica a ecuatiilor ODE."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .base import SolverBase
from .models import EulerResult, EulerStep, RealFunction2D


@dataclass(frozen=True)
class EulerSolver(SolverBase):
    """Aproximeaza y' = f(x, y), y(x0) = y0 pe n pasi de lungime T/n."""

    f: RealFunction2D

    def solve(
        self,
        *,
        x0: float,
        y0: float,
        duration: float,
        steps: int,
    ) -> EulerResult:
        if not isfinite(x0) or not isfinite(y0):
            raise ValueError("Valorile initiale x0 si y0 trebuie sa fie finite.")
        if not isfinite(duration):
            raise ValueError("Durata T trebuie sa fie finita.")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("Numarul de pasi n trebuie sa fie un intreg pozitiv.")

        step_size = duration / steps
        self._ensure_finite(step_size, "Pasul h")

        x = x0
        y = y0
        results: list[EulerStep] = []

        for n in range(1, steps + 1):
            slope = self._evaluate_2d(self.f, x, y, "f")
            next_y = y + step_size * slope
            self._ensure_finite(next_y, f"y[{n}]")
            next_x = x0 + n * step_size
            self._ensure_finite(next_x, f"x[{n}]")

            results.append(EulerStep(n=n, x=next_x, y=next_y, slope=slope))
            x = next_x
            y = next_y

        return EulerResult(
            x=x,
            y=y,
            step_size=step_size,
            steps=tuple(results),
        )
