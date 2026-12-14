"""Solver pentru metoda Runge-Kutta de ordinul 2 din materialul de curs."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .base import SolverBase
from .models import RealFunction2D, RungeKutta2Result, RungeKutta2Step


@dataclass(frozen=True)
class RungeKutta2Solver(SolverBase):
    """Aproximeaza y' = f(x, y) cu schema K2 la trei sferturi din pas."""

    f: RealFunction2D

    def solve(
        self,
        *,
        x0: float,
        y0: float,
        duration: float,
        steps: int,
    ) -> RungeKutta2Result:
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
        results: list[RungeKutta2Step] = []

        for n in range(1, steps + 1):
            next_x = x0 + n * step_size
            self._ensure_finite(next_x, f"x[{n}]")

            k1 = self._evaluate_2d(self.f, x, y, "f")
            stage_x = x + (3 * step_size) / 4
            stage_y = y + (3 * step_size / 4) * k1
            self._ensure_finite(stage_x, f"Punctul de evaluare x la pasul {n}")
            self._ensure_finite(stage_y, f"Punctul de evaluare y la pasul {n}")
            k2 = self._evaluate_2d(self.f, stage_x, stage_y, "f")

            next_y = y + (step_size / 3) * (k1 + 2 * k2)
            self._ensure_finite(next_y, f"y[{n}]")
            results.append(
                RungeKutta2Step(n=n, x=next_x, y=next_y, k1=k1, k2=k2)
            )
            x = next_x
            y = next_y

        return RungeKutta2Result(
            x=x,
            y=y,
            step_size=step_size,
            steps=tuple(results),
        )
