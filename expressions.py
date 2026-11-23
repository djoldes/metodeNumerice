"""Conversia expresiilor matematice introduse in interfata in functii Python."""

from __future__ import annotations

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
