"""Metoda combinata a tangentei pentru ecuatii de forma f(x) = 0."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable


RealFunction = Callable[[float], float]
RealFunction2D = Callable[[float, float], float]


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


@dataclass(frozen=True)
class NewtonSystemIteration:
    """Valorile calculate la o iteratie pentru sistemul neliniar."""

    n: int
    x: float
    y: float
    f_value: float
    g_value: float
    determinant: float
    difference: float


@dataclass(frozen=True)
class NewtonSystemResult:
    """Rezultatul rularii metodei lui Newton pentru doua ecuatii."""

    x: float
    y: float
    iterations: tuple[NewtonSystemIteration, ...]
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


def newton_system(
    f: RealFunction2D,
    g: RealFunction2D,
    fx: RealFunction2D,
    fy: RealFunction2D,
    gx: RealFunction2D,
    gy: RealFunction2D,
    *,
    x0: float,
    y0: float,
    eps: float = 1e-10,
    max_iterations: int = 100,
) -> NewtonSystemResult:
    """Aproximeaza solutia sistemului neliniar F(x, y) = 0, G(x, y) = 0."""
    if not isfinite(x0) or not isfinite(y0):
        raise ValueError("Valorile initiale x0 si y0 trebuie sa fie finite.")
    if not isfinite(eps) or eps <= 0:
        raise ValueError("Toleranta eps trebuie sa fie un numar pozitiv.")
    if max_iterations < 1:
        raise ValueError("Numarul maxim de iteratii trebuie sa fie cel putin 1.")

    x = x0
    y = y0
    rows: list[NewtonSystemIteration] = []

    for n in range(1, max_iterations + 1):
        f_value = _finite_value_2d(f, x, y, "F")
        g_value = _finite_value_2d(g, x, y, "G")
        fx_value = _finite_value_2d(fx, x, y, "dF/dx")
        fy_value = _finite_value_2d(fy, x, y, "dF/dy")
        gx_value = _finite_value_2d(gx, x, y, "dG/dx")
        gy_value = _finite_value_2d(gy, x, y, "dG/dy")

        determinant = fx_value * gy_value - fy_value * gx_value
        if determinant == 0:
            raise ZeroDivisionError(
                f"Jacobianul este singular la iteratia {n - 1} "
                f"in punctul ({x:.15g}, {y:.15g})."
            )
        _ensure_finite(determinant, "determinantul jacobianului")

        dx = -(f_value * gy_value - fy_value * g_value) / determinant
        dy = -(fx_value * g_value - f_value * gx_value) / determinant
        _ensure_finite(dx, "corectia dx")
        _ensure_finite(dy, "corectia dy")

        next_x = x + dx
        next_y = y + dy
        _ensure_finite(next_x, "x")
        _ensure_finite(next_y, "y")
        difference = max(abs(dx), abs(dy))

        next_f = _finite_value_2d(f, next_x, next_y, "F")
        next_g = _finite_value_2d(g, next_x, next_y, "G")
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


def modified_newton_system(
    f: RealFunction2D,
    g: RealFunction2D,
    fx: RealFunction2D,
    fy: RealFunction2D,
    gx: RealFunction2D,
    gy: RealFunction2D,
    *,
    x0: float,
    y0: float,
    eps: float = 1e-10,
    max_iterations: int = 100,
) -> NewtonSystemResult:
    """Metoda lui Newton modificata, cu Iacobianul calculat o singura data."""
    if not isfinite(x0) or not isfinite(y0):
        raise ValueError("Valorile initiale x0 si y0 trebuie sa fie finite.")
    if not isfinite(eps) or eps <= 0:
        raise ValueError("Toleranta eps trebuie sa fie un numar pozitiv.")
    if max_iterations < 1:
        raise ValueError("Numarul maxim de iteratii trebuie sa fie cel putin 1.")

    fx0 = _finite_value_2d(fx, x0, y0, "dF/dx")
    fy0 = _finite_value_2d(fy, x0, y0, "dF/dy")
    gx0 = _finite_value_2d(gx, x0, y0, "dG/dx")
    gy0 = _finite_value_2d(gy, x0, y0, "dG/dy")
    determinant = fx0 * gy0 - fy0 * gx0
    if determinant == 0:
        raise ZeroDivisionError(
            f"Jacobianul este singular in punctul initial "
            f"({x0:.15g}, {y0:.15g})."
        )
    _ensure_finite(determinant, "determinantul jacobianului")

    x = x0
    y = y0
    rows: list[NewtonSystemIteration] = []

    for n in range(1, max_iterations + 1):
        f_value = _finite_value_2d(f, x, y, "F")
        g_value = _finite_value_2d(g, x, y, "G")

        dx = -(f_value * gy0 - g_value * fy0) / determinant
        dy = -(fx0 * g_value - gx0 * f_value) / determinant
        _ensure_finite(dx, "corectia dx")
        _ensure_finite(dy, "corectia dy")

        next_x = x + dx
        next_y = y + dy
        _ensure_finite(next_x, "x")
        _ensure_finite(next_y, "y")
        difference = max(abs(dx), abs(dy))

        next_f = _finite_value_2d(f, next_x, next_y, "F")
        next_g = _finite_value_2d(g, next_x, next_y, "G")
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


def _finite_value(function: RealFunction, value: float, name: str) -> float:
    try:
        result = float(function(value))
    except Exception as error:
        raise ValueError(f"{name} nu este definita in x = {value:.15g}.") from error
    _ensure_finite(result, f"{name}(x)")
    return result


def _finite_value_2d(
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
    _ensure_finite(result, f"{name}(x, y)")
    return result


def _ensure_finite(value: float, name: str) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} a devenit infinit sau NaN.")
