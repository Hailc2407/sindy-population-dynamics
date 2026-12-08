"""Candidate function libraries Theta(Z) for sparse regression.

A library is an ordered list of named terms. Each term maps a state array ``Z`` of shape
``(n, m)`` (columns in the order of ``variables``) to a column of length ``n``. All terms are
written with ring operations and division only, so they accept complex input; the Jacobians in
:mod:`sindypop.sindy` rely on this (complex-step differentiation).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Callable

import numpy as np

TermFunction = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Term:
    name: str
    func: TermFunction


class Library:
    """Ordered candidate terms over named variables; ``lib(Z)`` returns Theta(Z) of shape (n, p)."""

    def __init__(self, variables: tuple[str, ...], terms: list[Term]):
        self.variables = tuple(variables)
        self.terms = list(terms)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.terms]

    def __len__(self) -> int:
        return len(self.terms)

    def __call__(self, Z: np.ndarray) -> np.ndarray:
        Z = np.atleast_2d(Z)
        return np.stack([np.broadcast_to(t.func(Z), Z.shape[:1]) for t in self.terms], axis=1)

    def __add__(self, other: Library) -> Library:
        if other.variables != self.variables:
            raise ValueError("libraries over different variables")
        return Library(self.variables, self.terms + other.terms)

    def times(self, variable: str) -> Library:
        """The library {z * theta : theta in self} for the variable z (used for parameter-dependent terms)."""
        j = self.variables.index(variable)
        terms = [Term(_product_name(variable, t.name), lambda Z, f=t.func, j=j: Z[:, j] * f(Z)) for t in self.terms]
        return Library(self.variables, terms)


def _product_name(variable: str, name: str) -> str:
    return variable if name == "1" else f"{variable} {name}"


def _monomial_name(variables: tuple[str, ...], powers: tuple[int, ...]) -> str:
    parts = [v if k == 1 else f"{v}^{k}" for v, k in zip(variables, powers) if k > 0]
    return " ".join(parts) if parts else "1"


def monomial(variables: tuple[str, ...], powers: dict[str, int]) -> Term:
    """The monomial prod_j z_j^{k_j}."""
    exponents = tuple(powers.get(v, 0) for v in variables)

    def func(Z: np.ndarray) -> np.ndarray:
        out = np.ones(Z.shape[0], dtype=Z.dtype)
        for j, k in enumerate(exponents):
            for _ in range(k):
                out = out * Z[:, j]
        return out

    return Term(_monomial_name(variables, exponents), func)


def polynomial(variables: tuple[str, ...], degree: int, over: tuple[str, ...] | None = None,
               include_bias: bool = True) -> Library:
    """All monomials of total degree <= ``degree`` in the variables ``over`` (default: all).

    Ordered by degree, then as :func:`itertools.combinations_with_replacement`; this is the
    ordering of the polynomial library of Brunton, Proctor and Kutz (2016).
    """
    over = tuple(variables) if over is None else tuple(over)
    terms = []
    for d in range(0 if include_bias else 1, degree + 1):
        for combo in combinations_with_replacement(over, d):
            terms.append(monomial(variables, {v: combo.count(v) for v in over}))
    return Library(variables, terms)


def holling_type2(variables: tuple[str, ...], prey: str, predator: str, h: float) -> Term:
    """The Holling type II interaction x y / (1 + h x) (Holling 1959)."""
    i, j = variables.index(prey), variables.index(predator)
    return Term(f"{prey} {predator}/(1+{h:g}{prey})", lambda Z: Z[:, i] * Z[:, j] / (1.0 + h * Z[:, i]))
