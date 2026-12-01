"""S3-e: the exact gauge-wave slice from the 4-metric by generic 3+1 tensor algebra.

Written for S3 without using BSSNState3D.gauge_wave or ccz4_reference: only the metric
ds^2 = H(-dt^2 + dx^2) + dy^2 + dz^2, H = 1 - A sin(2 pi (x - t)), and its derivatives H_t, H_x
are specialised; everything else goes through matrices at each point:

  gamma_ij = diag(H, 1, 1), alpha = sqrt(H), beta = 0,
  K_ij = -d_t gamma_ij / (2 alpha), K = gamma^ij K_ij,
  chi = det(gamma)^(-1/3), h_ij = chi gamma_ij, A~_ij = chi (K_ij - gamma_ij K / 3),
  GammaHat^i = -d_j h^ij (det h = 1, Z = 0), with d_j h^ij = -h^ik (d_j h_kl) h^lj and
  d_j h_kl = chi (d_j gamma_kl - gamma_kl gamma^mn d_j gamma_mn / 3).
Theta = 0. Only x-derivatives are non-zero.
"""

from __future__ import annotations

import numpy as np


def exact_fields(grid, amplitude: float, t: float) -> dict[str, np.ndarray]:
    x = grid.coordinates[0]
    phase = 2.0 * np.pi * (x - t)
    H = 1.0 - amplitude * np.sin(phase)
    H_t = 2.0 * np.pi * amplitude * np.cos(phase)
    H_x = -H_t
    shape = x.shape
    eye = np.broadcast_to(np.eye(3), (*shape, 3, 3))
    e_xx = np.zeros((3, 3)); e_xx[0, 0] = 1.0
    gamma = eye + (H - 1.0)[..., None, None] * e_xx
    d_t_gamma = H_t[..., None, None] * e_xx
    d_x_gamma = H_x[..., None, None] * e_xx
    alpha = np.sqrt(H)
    gamma_inv = np.linalg.inv(gamma)
    k_ij = -d_t_gamma / (2.0 * alpha[..., None, None])
    trace_k = np.einsum("...ij,...ij->...", gamma_inv, k_ij)
    chi = np.linalg.det(gamma) ** (-1.0 / 3.0)
    h = chi[..., None, None] * gamma
    a = chi[..., None, None] * (k_ij - gamma * (trace_k / 3.0)[..., None, None])
    h_inv = np.linalg.inv(h)
    tr_dx = np.einsum("...mn,...mn->...", gamma_inv, d_x_gamma)
    d_x_h = chi[..., None, None] * (d_x_gamma - gamma * (tr_dx / 3.0)[..., None, None])
    d_x_h_inv = -np.einsum("...ik,...kl,...lj->...ij", h_inv, d_x_h, h_inv)
    conformal_gamma = np.zeros((*shape, 3))
    conformal_gamma[..., :] = -d_x_h_inv[..., 0, :]  # -d_j h^ij with only j = x
    return dict(chi=chi, h=h, trace_k=trace_k, a=a, theta=np.zeros(shape), conformal_gamma=conformal_gamma, lapse=alpha)
