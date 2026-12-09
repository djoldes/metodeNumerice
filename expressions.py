"""Conversia expresiilor matematice introduse in interfata in functii Python."""

from __future__ import annotations

from math import isfinite
from typing import Callable

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


_X = sp.Symbol("x")
_Y = sp.Symbol("y")
_TRANSFORMATIONS = standard_transformations + (
    convert_xor,
    implicit_multiplication_application,
)
_ALLOWED = {
    "x": _X,
    "y": _Y,
    "pi": sp.pi,
    "e": sp.E,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "abs": sp.Abs,
}


def evaluate_expression_at(
    function: Callable[[float], object],
    value: float,
    *,
    name: str = "Expresia",
) -> float:
    """Evalueaza o expresie compilata si raporteaza valorile reale nevalide."""
    try:
        result = float(function(value))
    except (ArithmeticError, TypeError, ValueError) as error:
        raise ValueError(
            f"{name} nu este definita pentru x = {value:.15g}."
        ) from error
    if not isfinite(result):
        raise ValueError(f"{name} a devenit infinit sau NaN la x = {value:.15g}.")
    return result


def compile_expression(expression: str):
    """Valideaza o expresie si returneaza expresia SymPy si functia evaluabila."""
    text = expression.strip().replace(",", ".")
    if not text:
        raise ValueError("Expresia nu poate fi goala.")
    try:
        parsed = parse_expr(
            text,
            local_dict=_ALLOWED,
            transformations=_TRANSFORMATIONS,
            evaluate=True,
        )
    except (SyntaxError, TypeError, ValueError) as error:
        raise ValueError(f"Expresie invalida: {expression}") from error

    if parsed.free_symbols - {_X}:
        raise ValueError("Expresia poate folosi doar variabila x.")
    if parsed.has(sp.I, sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise ValueError("Expresia contine valori nepermise.")
    return parsed, sp.lambdify(_X, parsed, modules=["math"])


def compile_system_expression(expression: str):
    """Valideaza o expresie cu doua variabile si returneaza f(x, y)."""
    text = expression.strip().replace(",", ".")
    if not text:
        raise ValueError("Expresia nu poate fi goala.")
    try:
        parsed = parse_expr(
            text,
            local_dict=_ALLOWED,
            transformations=_TRANSFORMATIONS,
            evaluate=True,
        )
    except (SyntaxError, TypeError, ValueError) as error:
        raise ValueError(f"Expresie invalida: {expression}") from error

    if parsed.free_symbols - {_X, _Y}:
        raise ValueError("Expresia poate folosi doar variabilele x si y.")
    if parsed.has(sp.I, sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise ValueError("Expresia contine valori nepermise.")
    return parsed, sp.lambdify((_X, _Y), parsed, modules=["math"])
