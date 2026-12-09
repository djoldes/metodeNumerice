"""Solver pentru metoda Euler-Heun de integrare numerica a ecuatiilor ODE."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .base import SolverBase
from .models import EulerHeunResult, EulerHeunStep, RealFunction2D


@dataclass(frozen=True)
class EulerHeunSolver(SolverBase):
    """Aproximeaza y' = f(x, y), y(x0) = y0 pe n pasi de lungime T/n."""

    f: RealFunction2D

    def solve(
        self,
        *,
        x0: float,
        y0: float,
        duration: float,
        steps: int,
    ) -> EulerHeunResult:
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
        results: list[EulerHeunStep] = []

        for n in range(1, steps + 1):
            next_x = x0 + n * step_size
            self._ensure_finite(next_x, f"x[{n}]")

            k1 = self._evaluate_2d(self.f, x, y, "f")
            predictor_y = y + step_size * k1
            self._ensure_finite(predictor_y, f"Predictorul y la pasul {n}")
            k2 = self._evaluate_2d(
                self.f,
                x + step_size,
                predictor_y,
                "f",
            )
            next_y = y + (step_size / 2) * (k1 + k2)
            self._ensure_finite(next_y, f"y[{n}]")

            results.append(
                EulerHeunStep(
                    n=n,
                    x=next_x,
                    y=next_y,
                    k1=k1,
                    k2=k2,
                )
            )
            x = next_x
            y = next_y

        return EulerHeunResult(
            x=x,
            y=y,
            step_size=step_size,
            steps=tuple(results),
        )
