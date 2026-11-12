"""Metoda combinata a tangentei pentru ecuatii de forma f(x) = 0."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable


RealFunction = Callable[[float], float]


@dataclass(frozen=True)
class Iteration:
    """Valorile calculate la o iteratie."""

    n: int
    x: float
    fx: float
    correction_point: float
    correction_value: float
    difference: float | None


@dataclass(frozen=True)
class Result:
    """Rezultatul rularii algoritmului."""

    root: float
    iterations: tuple[Iteration, ...]
    converged: bool
    message: str


def combined_tangent(
    f: RealFunction,
    derivative: RealFunction,
    *,
    x0: float,
    eps: float = 1e-10,
    max_iterations: int = 100,
) -> Result:
    """Aproximeaza o radacina folosind metoda din suportul de curs.

    Formula utilizata este:

        y_n = x_n - f(x_n) / f'(x_n)
        x_(n+1) = y_n - f(y_n) / f'(x_n)

    Criteriul de oprire este |x_n - x_(n-1)| < eps.
    """
    if not isfinite(x0):
        raise ValueError("Valoarea initiala x0 trebuie sa fie finita.")
    if not isfinite(eps) or eps <= 0:
        raise ValueError("Toleranta eps trebuie sa fie un numar pozitiv.")
    if max_iterations < 1:
        raise ValueError("Numarul maxim de iteratii trebuie sa fie cel putin 1.")

    x = x0
    rows: list[Iteration] = []
    for n in range(1, max_iterations + 1):
        fx = _finite_value(f, x, "f")
        dfx = _finite_value(derivative, x, "f'")
        if dfx == 0:
            raise ZeroDivisionError(
                f"Derivata este zero in x[{n - 1}] = {x:.15g}; metoda nu poate continua."
            )

        correction_point = x - fx / dfx
        correction_value = _finite_value(f, correction_point, "f")
        next_x = correction_point - correction_value / dfx
        _ensure_finite(next_x, f"x[{n}]")
        difference = abs(next_x - x)
        rows.append(
            Iteration(
                n=n,
                x=next_x,
                fx=_finite_value(f, next_x, "f"),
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


def _finite_value(function: RealFunction, value: float, name: str) -> float:
    try:
        result = float(function(value))
    except Exception as error:
        raise ValueError(f"{name} nu este definita in x = {value:.15g}.") from error
    _ensure_finite(result, f"{name}(x)")
    return result


def _ensure_finite(value: float, name: str) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} a devenit infinit sau NaN.")
