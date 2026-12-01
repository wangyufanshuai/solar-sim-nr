# S3 diagnostic — the mode that ends the long runs (registration, 2026-12-01)

Status: **RUN 01 DONE** (2026-12-01): a grid-scale (k = Nx/2) mode seeded by rounding, with a
resolution-independent rate of about 0.21 per crossing, and insensitive to kappa1. Report:
[S3_DIAGNOSTIC_RESULTS_20261201.md](S3_DIAGNOSTIC_RESULTS_20261201.md). Registered (committed and
pushed) before the first run. Code: `experiments/s3_gauge_wave/diagnose.py` (reading rules in `RULES`).

This is a diagnostic, not a gate. It adds nothing to S3 and does not change the S3 verdict, which
stays NOT PASSED ([S3_RESULTS_20261201.md](S3_RESULTS_20261201.md)). The owner chose on 2026-12-01
to diagnose before deciding on the kernel v0.1 freeze.

## What S3 showed

- Both S3-c runs overflow near t ≈ 185 crossings.
- The late growth rate, r = ln(e(t2)/e(t1)) / (t2 − t1), is the same at both resolutions.
  Here t1 and t2 are the first crossings with e/A ≥ 1 and e/A ≥ 20.
  - Nx = 32: t1 = 167, t2 = 181, r = 0.2077 per crossing.
  - Nx = 64: t1 = 164, t2 = 178, r = 0.2083 per crossing.
  These values come from the published S3 data, before this registration.
- Seeding arithmetic: a seed at the rounding level (1e-16) that grows at r ≈ 0.2 per crossing
  from t = 0 reaches O(1e-1) after about 170 crossings. That is consistent with the observed
  onset, so a linear mode present from the start is one candidate.

## Cases

All cases use S3-c's settings unless a row says otherwise:
- A = 0.01, FD4, dt = 0.25 h;
- harmonic slicing f = 1, kappa1 = 0, zero shift;
- Nx × 5 × 5 periodic box;
- native RHS and RK4, `NR_THREADS=2`.

Every run records the error after every crossing, per field component, using the same error
measure as S3. It stops at the first non-finite error or at the last crossing. It also saves the
58 slots at the first crossing with e/A ≥ 0.5, ≥ 2 and ≥ 10.

| ID | Case | Change from S3-c | Last crossing |
| --- | --- | --- | --- |
| D1 | `nx32`, `nx64`, `nx128` | resolution 32, 64, 128 | 300 |
| D3 | `k0.1`, `k1` | Nx = 32, kappa1 = 0.1 and 1.0 | 400 |
| D4 | `seed1e-12`, `seed1e-8` | Nx = 32; eps · n(x) added to ln α at t = 0, with n ~ N(0, 1) per x column (the same in every y, z), rng seed 20261201 | 300 |

D2 uses the snapshots of the D1 runs.

The exact gauge wave has Θ = 0 and Z = 0, so the kappa1 damping terms vanish on it. It stays an
exact solution in the D3 cases, and the error is measured against the same reference.

## Reading rules (fixed before the run)

- **D0 reproduction (reported).** `nx32` and `nx64` repeat S3-c exactly, with the same thread
  count. The largest relative difference from the S3 error curve over t ≤ 100 is reported.
- **D1 resolution.** Let ρ = r(128) / r(32).
  - 0.83 ≤ ρ ≤ 1.2: **resolution-independent**.
  - ρ ≤ 0.5, ρ ≥ 2, or no e/A ≥ 20 by t = 300 at Nx = 128: **resolution-dependent**.
  - Otherwise: inconclusive.
- **D2 shape.** Take the snapshot at e/A ≥ 2. For each field component, average the error
  (numerical − exact) ÷ A over y and z, and take the power spectrum in x. Dominant components are
  those whose max |error| is at least 0.1 of the largest.
  - **Smooth**: every dominant component has ≥ 90 % of its power at wavenumber k ≤ 3, at all
    three resolutions.
  - **Grid-scale**: any dominant component has ≥ 50 % of its power at k ≥ Nx/4, at any
    resolution.
  - Otherwise: mixed.
  - Also reported: which components dominate, their peak k, and the share of the error that is
    not the y,z mean (that share is zero for an exactly one-dimensional mode).
- **D3 damping.** Compare with `nx32`.
  - **Damping-sensitive**: e/A never reaches 1 by t = 400, or r falls by ≥ 50 %.
  - **Insensitive**: r within ±20 % and t1 within ±10 crossings.
  - Otherwise: inconclusive.
  - kappa1 also enters the K equation, so this separates constraint growth from a pure gauge mode
    only approximately.
- **D4 seeding.** A linear mode that grows at r from the start predicts
  Δ = t1(1e-12) − t1(1e-8) ≈ ln(1e4) / r(32), about 44 crossings.
  - Measured Δ within ±30 % of the prediction: **seed-limited linear mode**.
  - |Δ| < 10: **not seed-limited**, meaning the onset is set by something else, for example the
    size of the accumulated phase error.
  - Otherwise: inconclusive.

## What the outcomes would mean (for the report, not a verdict)

| Readings | Interpretation | Next step |
| --- | --- | --- |
| Resolution-independent, smooth, seed-limited | A growing solution of the continuum system around the gauge wave, seeded by rounding | Document it as a property of the formulation and gauge; consider a long-run gate at a shorter T or with damping |
| Resolution-dependent and/or grid-scale | A numerical instability | Look at the discretisation, e.g. dissipation or the harmonic correction's finite differences |
| Not seed-limited | Nonlinear onset tied to the accumulated phase error | Test at other amplitudes |

Out of scope: any change to the bound `science/` files and any rerun of S3 itself.

Smoke check before registration (no gated run): `nx32` for 3 crossings reproduces the S3
errors at t = 1 and 2 to every printed digit (1.5468087738047531e-3, 3.0931812262054116e-3); the
snapshot and spectrum code runs; at t = 2 every component is one-dimensional to ≤ 1.5e-16 and
its power is at k ≤ 2.

Expected wall time with 2 threads: about 22 s per crossing at Nx = 128 (benchmark: 43 ms per RK4
step, 512 steps per crossing), about 2–3 s per crossing at Nx = 32. Total about 2.5–3.5 h.

## Reproduce

```
NR_THREADS=2 python -B -m experiments.s3_gauge_wave.diagnose run --out outputs/s3d-20261201-01
python -B -m experiments.s3_gauge_wave.diagnose summarize --out outputs/s3d-20261201-01
```
