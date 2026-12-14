"""Tipuri de functii si rezultate pentru metodele numerice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


RealFunction = Callable[[float], float]
RealFunction2D = Callable[[float, float], float]


@dataclass(frozen=True)
class Iteration:
    """Valorile calculate la o iteratie a metodei tangentei combinate."""

    n: int
    x: float
    fx: float
    correction_point: float
    correction_value: float
    difference: float | None


@dataclass(frozen=True)
class Result:
    """Rezultatul metodei tangentei combinate."""

    root: float
    iterations: tuple[Iteration, ...]
    converged: bool
    message: str


@dataclass(frozen=True)
class NewtonSystemIteration:
    """Valorile calculate la o iteratie a metodei Newton pentru sisteme."""

    n: int
    x: float
    y: float
    f_value: float
    g_value: float
    determinant: float
    difference: float


@dataclass(frozen=True)
class NewtonSystemResult:
    """Rezultatul metodelor Newton pentru un sistem neliniar."""

    x: float
    y: float
    iterations: tuple[NewtonSystemIteration, ...]
    converged: bool
    message: str


@dataclass(frozen=True)
class FixedPointSystemIteration:
    """Valorile calculate la o iteratie a metodei punctului fix."""

    n: int
    x: float
    y: float
    difference_x: float
    difference_y: float


@dataclass(frozen=True)
class FixedPointSystemResult:
    """Rezultatul metodei punctului fix pentru doua functii."""

    x: float
    y: float
    iterations: tuple[FixedPointSystemIteration, ...]
    converged: bool
    message: str


@dataclass(frozen=True)
class EulerHeunStep:
    """Valorile calculate la un pas al metodei Euler-Heun."""

    n: int
    x: float
    y: float
    k1: float
    k2: float


@dataclass(frozen=True)
class EulerHeunResult:
    """Aproximarea problemei initiale prin metoda Euler-Heun."""

    x: float
    y: float
    step_size: float
    steps: tuple[EulerHeunStep, ...]


@dataclass(frozen=True)
class EulerStep:
    """Valorile calculate la un pas al metodei Euler explicite."""

    n: int
    x: float
    y: float
    slope: float


@dataclass(frozen=True)
class EulerResult:
    """Aproximarea problemei initiale prin metoda Euler explicita."""

    x: float
    y: float
    step_size: float
    steps: tuple[EulerStep, ...]


@dataclass(frozen=True)
class KHeunStep:
    """Valorile calculate la un pas al metodei K. Heun."""

    n: int
    x: float
    y: float
    k1: float
    k2: float


@dataclass(frozen=True)
class KHeunResult:
    """Aproximarea problemei initiale prin metoda K. Heun."""

    x: float
    y: float
    step_size: float
    steps: tuple[KHeunStep, ...]


@dataclass(frozen=True)
class RungeKutta2Step:
    """Valorile calculate la un pas al metodei Runge-Kutta de ordinul 2."""

    n: int
    x: float
    y: float
    k1: float
    k2: float


@dataclass(frozen=True)
class RungeKutta2Result:
    """Aproximarea problemei initiale prin metoda Runge-Kutta de ordinul 2."""

    x: float
    y: float
    step_size: float
    steps: tuple[RungeKutta2Step, ...]


@dataclass(frozen=True)
class RungeSimpsonStep:
    """Valorile calculate la un pas al metodei Runge-Simpson."""

    n: int
    x: float
    y: float
    k1: float
    k2: float
    k3: float


@dataclass(frozen=True)
class RungeSimpsonResult:
    """Aproximarea problemei initiale prin metoda Runge-Simpson."""

    x: float
    y: float
    step_size: float
    steps: tuple[RungeSimpsonStep, ...]
