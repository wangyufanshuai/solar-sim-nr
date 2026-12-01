# S3 diagnostic results — run 01, 2026-12-01

Registration: [S3_DIAGNOSTIC.md](S3_DIAGNOSTIC.md), commit `189861d` (pushed before the run).
Output: `outputs/s3d-20261201-01/` (local, ignored); summary copied to
[s3-diagnostic-summary-20261201.json](s3-diagnostic-summary-20261201.json).

The figure [s3-diagnostic-20261201.png](s3-diagnostic-20261201.png) comes from the `plot`
command in `experiments/s3_gauge_wave/diagnose.py`. That command was added after the run; it
only reads the outputs and changes nothing.

A diagnostic only: the S3 verdict stays NOT PASSED.

**Finding.** The mode that ends the S3 long runs is a sawtooth: the error alternates sign from
one grid point to the next, wavenumber k = Nx/2. It grows from rounding at about 0.21 per
crossing at every resolution, and constraint damping barely changes it. By the registered
reading table this is a numerical instability, not a property of the continuum equations.

![S3 diagnostic](s3-diagnostic-20261201.png)

## Readings

| Item | Measured | Registered reading |
| --- | --- | --- |
| D0 reproduction | `nx32` and `nx64` equal the S3-c error curves exactly (relative difference 0 for t ≤ 100); the runs are bitwise deterministic | — |
| D1 resolution | r = 0.2077 / 0.2083 / 0.2073 per crossing at Nx = 32 / 64 / 128; ρ = r(128)/r(32) = 0.998 | **resolution-independent** |
| D2 shape | the largest components (chi, h_xx, h_yy, h_zz) have 99.9–100 % of their power at k ≥ Nx/4, peaking exactly at k = Nx/2 at all three resolutions | **grid-scale** |
| D3 damping | kappa1 = 0.1: r = 0.2006 (−3.4 %), t1 = 168 (+1); kappa1 = 1: r = 0.1802 (−13 %), t1 = 173 (+6) | **insensitive** (both) |
| D4 seeding | t1 = 150 with eps = 1e-12 and 103 with eps = 1e-8: Δ = 47 crossings, predicted ln(1e4)/r(32) = 44.3 (+6 %) | **seed-limited linear mode** |

## Details

### D1 — first crossings with e/A ≥ 1 and ≥ 20

| Case | t1 | t2 | r per crossing | overflow at |
| --- | --- | --- | --- | --- |
| nx32 | 167 | 181 | 0.2077 | 188 |
| nx64 | 164 | 178 | 0.2083 | 185 |
| nx128 | 167 | 182 | 0.2073 | 188 |

In the left panel, the Nx = 128 curve leaves its linear phase-error growth at t ≈ 130. That is
earlier than on the coarser grids, because its phase error is 256 times smaller than at Nx = 32.
Once the mode dominates, the three curves lie on top of each other. The mode's amplitude is
therefore the same function of time at every resolution, which is what a mode seeded by
rounding and growing at a resolution-independent rate looks like.

### D2 — error spectrum at the first crossing with e/A ≥ 2

Shares are of the power of the error averaged over y and z (the "low" column is k ≤ 3, the
"high" column is k ≥ Nx/4).

| Component | Nx = 32 (t = 171): max e/A, low / high, peak k | Nx = 64 (t = 167) | Nx = 128 (t = 171) |
| --- | --- | --- | --- |
| h_xx | 2.43, 0.000 / 1.000, 16 | 2.08, 0.000 / 1.000, 32 | 2.25, 0.000 / 1.000, 64 |
| chi | 1.57, 0.001 / 0.999, 16 | 1.34, 0.000 / 1.000, 32 | 1.46, 0.001 / 0.999, 64 |
| h_yy = h_zz | 1.22, 0.001 / 0.999, 16 | 1.05, 0.000 / 1.000, 32 | 1.14, 0.000 / 1.000, 64 |
| K | 1.20, 0.364 / 0.636, 16 | 0.83, 0.176 / 0.824, 32 | 0.91, 0.192 / 0.808, 64 |
| Γ̂^x | 0.79, 0.566 / 0.434, 1 | 0.49, 0.151 / 0.849, 31 | 0.53, 0.151 / 0.849, 63 |
| Θ | 0.47, 0.194 / 0.806, 16 | 0.39, 0.156 / 0.844, 32 | 0.43, 0.179 / 0.821, 64 |
| Ã_xx | 0.59, 0.305 / 0.695, 16 | 0.38, 0.094 / 0.906, 32 | 0.42, 0.100 / 0.900, 64 |

- Every component is one-dimensional: the share of the error that is not the y,z mean is
  ≤ 2.1e-16.
- The low-k parts of K, Ã and Γ̂ are the ordinary phase error. At Nx = 32 that phase error is
  still a large part of Γ̂^x's error at this time.

### D3 and D4 — Nx = 32

| Case | t1 | t2 | r per crossing | overflow at |
| --- | --- | --- | --- | --- |
| nx32 (reference) | 167 | 181 | 0.2077 | 188 |
| kappa1 = 0.1 | 168 | 183 | 0.2006 | 190 |
| kappa1 = 1.0 | 173 | 189 | 0.1802 | 194 |
| seed eps = 1e-12 | 150 | 164 | 0.2079 | 171 |
| seed eps = 1e-8 | 103 | 117 | 0.2093 | 124 |

The seeds change when the mode becomes visible, by the amount a linear mode predicts. They do
not change its growth rate.

## Interpretation

By the registered reading table, "grid-scale" means **a numerical instability**. The other
readings narrow it down:

- the mode is present from t = 0 and grows linearly from rounding (D4);
- it lives at the grid Nyquist wavenumber in the metric components (D2);
- its growth rate per crossing does not depend on h (D1);
- constraint damping does not remove it (D3).

**Hypothesis consistent with all four, not tested here.**
- The centred first-derivative stencils used here, FD2 and FD4 (and the harmonic correction's
  `periodic_d1`), return exactly zero for the k = Nx/2 sawtooth on a periodic grid. So that mode
  is invisible to the spatial operator. It evolves only through the non-derivative terms, at a
  rate set by the background gauge wave and not by the grid spacing.
- The scheme has no artificial dissipation (there is no Kreiss–Oliger term in `kernel/` or in
  the bound RHS), so nothing removes it.
- B1-b′, the larger amplitude A = 0.1, blew up at t ≈ 22. That would fit a rate that grows with
  amplitude, but this run does not test it.

**What this changes.**
- S3-c failed because of a property of the discretisation, not of the formulation. The standard
  remedy is high-order Kreiss–Oliger dissipation, order 6 for FD4. It damps the k = Nx/2 mode
  and, with a fixed coefficient, keeps the fourth-order convergence.
- Adding it changes the scheme, so it needs its own registration. It would not be a rerun of
  S3. That registration would repeat the S3 gates on the dissipative scheme, and add a check
  that the dissipation term converges at the expected order.
- The convergence results of S3 (S3-a, S3-b, S3-e) stand unchanged.

Wall times (2 threads): nx32 275 s, nx64 3608 s, nx128 4354 s, kappa1 runs 1044 s and 1034 s,
seeds 172 s and 528 s.

## Reproduce

```
NR_THREADS=2 python -B -m experiments.s3_gauge_wave.diagnose run --out outputs/s3d-20261201-01
python -B -m experiments.s3_gauge_wave.diagnose summarize --out outputs/s3d-20261201-01
python -B -m experiments.s3_gauge_wave.diagnose plot --out outputs/s3d-20261201-01 --png docs/s3-diagnostic-20261201.png
```
