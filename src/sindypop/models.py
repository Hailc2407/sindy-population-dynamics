"""Shared helper: the coefficient matrix of a known model in a given library."""
from __future__ import annotations

import numpy as np

from .library import Library


def coefficient_matrix(library: Library, terms: list[dict[str, float]]) -> np.ndarray:
    """Xi with Xi[i, k] = terms[k][name_i] (zero for absent names); raises if a name is not in the library."""
    xi = np.zeros((len(library), len(terms)))
    for k, eq in enumerate(terms):
        for name, value in eq.items():
            xi[library.names.index(name), k] = value
    return xi
