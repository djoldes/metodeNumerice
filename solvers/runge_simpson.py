"""Solver pentru metoda Runge-Simpson (Runge-Kutta de ordinul 3)."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .base import SolverBase
from .models import RealFunction2D, RungeSimpsonResult, RungeSimpsonStep


@dataclass(frozen=True)
class RungeSimpsonSolver(SolverBase):
    """Aproximeaza y' = f(x, y) cu metoda Runge-Simpson de ordinul 3."""

    f: RealFunction2D

    def solve(
        self,
        *,
        x0: float,
        y0: float,
        duration: float,
        steps: int,
    ) -> RungeSimpsonResult:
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
        results: list[RungeSimpsonStep] = []

        for n in range(1, steps + 1):
            next_x = x0 + n * step_size
            self._ensure_finite(next_x, f"x[{n}]")

            k1 = self._evaluate_2d(self.f, x, y, "f")

            stage2_x = x + step_size / 2
            stage2_y = y + (step_size / 2) * k1
            self._ensure_finite(stage2_x, f"Punctul de evaluare x la K2, pasul {n}")
            self._ensure_finite(stage2_y, f"Punctul de evaluare y la K2, pasul {n}")
            k2 = self._evaluate_2d(self.f, stage2_x, stage2_y, "f")

            stage3_y = y + step_size * (2 * k2 - k1)
            self._ensure_finite(stage3_y, f"Punctul de evaluare y la K3, pasul {n}")
            k3 = self._evaluate_2d(self.f, x + step_size, stage3_y, "f")

            next_y = y + (step_size / 6) * (k1 + 4 * k2 + k3)
            self._ensure_finite(next_y, f"y[{n}]")
            results.append(
                RungeSimpsonStep(
                    n=n,
                    x=next_x,
                    y=next_y,
                    k1=k1,
                    k2=k2,
                    k3=k3,
                )
            )
            x = next_x
            y = next_y

        return RungeSimpsonResult(
            x=x,
            y=y,
            step_size=step_size,
            steps=tuple(results),
        )
