"""Kreiss-Oliger dissipation on the 58 canonical slots, periodic grids.

Q = (-1)^(r+1) sigma / (2^(2r) h) delta^(2r) along each spatial axis, summed over the axes, where
delta^(2r) is the undivided 2r-th central difference (np.roll, so periodic only). r = 3 (a
seven-point stencil, truncation O(h^5)) goes with FD4, r = 2 (five points, O(h^3)) with FD2, so the
dissipation does not lower the design order. On the grid Nyquist mode u_i = (-1)^i both give
Q u = -(sigma / h) u, i.e. that mode is damped at the rate sigma / h per unit time; a smooth mode
e^(ikx) is damped at sigma (2 sin(kh/2))^(2r) / (2^(2r) h), which is ~sigma k^(2r) h^(2r-1) / 2^(2r).
"""

from __future__ import annotations

import numpy as np

STENCILS = {4: (3, (1.0, -6.0, 15.0, -20.0, 15.0, -6.0, 1.0)), 2: (2, (1.0, -4.0, 6.0, -4.0, 1.0))}


def kreiss_oliger(q: np.ndarray, *, spacing, order: int, sigma: float) -> np.ndarray:
    r, coefficients = STENCILS[order]
    out = np.zeros_like(q)
    for axis in range(3):
        factor = (-1.0) ** (r + 1) * sigma / (2 ** (2 * r) * spacing[axis])
        diff = sum(c * np.roll(q, r - j, axis=axis + 1) for j, c in enumerate(coefficients))
        out += factor * diff
    return out


def with_dissipation(rhs, *, spacing, order: int, sigma: float):
    def dissipative(q):
        return rhs(q) + kreiss_oliger(q, spacing=spacing, order=order, sigma=sigma)
    return dissipative
