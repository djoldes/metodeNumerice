"""Comportament si validari comune pentru solver-ele numerice."""

from __future__ import annotations

from math import isfinite

from .models import RealFunction, RealFunction2D


class SolverBase:
    """Ofera validari si evaluari numerice comune solver-elor."""

    def _validate_iteration_settings(self, eps: float, max_iterations: int) -> None:
        if not isfinite(eps) or eps <= 0:
            raise ValueError("Toleranta eps trebuie sa fie un numar pozitiv.")
        if max_iterations < 1:
            raise ValueError("Numarul maxim de iteratii trebuie sa fie cel putin 1.")

    @staticmethod
    def _ensure_finite(value: float, name: str) -> None:
        if not isfinite(value):
            raise ValueError(f"{name} a devenit infinit sau NaN.")

    @classmethod
    def _evaluate_1d(
        cls,
        function: RealFunction,
        value: float,
        name: str,
    ) -> float:
        try:
            result = float(function(value))
        except Exception as error:
            raise ValueError(
                f"{name} nu este definita in x = {value:.15g}."
            ) from error
        cls._ensure_finite(result, f"{name}(x)")
        return result

    @classmethod
    def _evaluate_2d(
        cls,
        function: RealFunction2D,
        x: float,
        y: float,
        name: str,
    ) -> float:
        try:
            result = float(function(x, y))
        except Exception as error:
            raise ValueError(
                f"{name} nu este definita in punctul ({x:.15g}, {y:.15g})."
            ) from error
        cls._ensure_finite(result, f"{name}(x, y)")
        return result
