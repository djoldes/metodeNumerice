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
