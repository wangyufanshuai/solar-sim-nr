# S3K — the gauge wave with Kreiss–Oliger dissipation (registration, 2026-12-01)

Status: **PAUSED, NO VERDICT** (2026-12-01). Registered (committed and pushed) before the first run.
Run 01 (`outputs/s3k-20261201-01`) stopped at about 30 min, when the session hosting it ended,
during the S3K-a FD2 A = 0.01 Nx = 256 case. Finished parts:
- S3K-f and S3K-e data, not summarised;
- S3K-a FD2 A = 0.01 at Nx = 16–128, errors 0.6972 / 0.1785 / 0.04476 / 0.011197, against S3's
  0.6996 / 0.1786 / 0.04477 / 0.011197.

The owner paused S3 to return to the website and asked to keep runs short. Because of that, a resumed
S3K will most likely be a new, shorter registration rather than this one. Code: `kernel/dissipation.py` and `experiments/s3_gauge_wave/run_dissipative.py`.

## Why

S3 failed its long-run gate ([S3_RESULTS_20261201.md](S3_RESULTS_20261201.md)). The registered
diagnostic ([S3_DIAGNOSTIC_RESULTS_20261201.md](S3_DIAGNOSTIC_RESULTS_20261201.md)) found the
cause:
- a sawtooth mode at the grid Nyquist wavenumber k = Nx/2;
- seeded by rounding;
- growing at 0.21 per crossing at every resolution;
- barely changed by kappa1.

The scheme has no artificial dissipation. The owner chose on 2026-12-01 to register the
standard remedy as a new case.

This changes the numerical scheme, so it is a new registration and not a rerun of S3. The S3
verdict stays NOT PASSED.

## Scheme

Everything in S3 is unchanged, with one addition. The RHS of every one of the 58 slots gets
Kreiss–Oliger dissipation along each of the three axes:

  Q u = (−1)^(r+1) σ / (2^(2r) h) δ^(2r) u,  σ = 0.1

- δ^(2r) is the undivided 2r-th central difference on the periodic grid.
- r = 3 with FD4: a seven-point stencil, truncation O(h^5).
- r = 2 with FD2: a five-point stencil, truncation O(h^3).

So the dissipation does not lower the design order. On the Nyquist mode, Q = −σ/h:
- 3.2 per unit time at Nx = 32;
- against a growth rate of 0.21.

On the gauge wave's own wavenumber, k = 2π, the FD4 damping is σ k^6 h^5 / 64 ≈ 2.8e-6 per unit
time at Nx = 32. That is far below the FD4 truncation error of about 1.5e-3 per crossing.

σ = 0.1 is fixed here. It is a common textbook value and was not tuned on any gated quantity.

**Implementation.**
- `run_dissipative.py` runs the S3 runner, `run_s3`, unchanged: same settings, same
  `ACCEPTANCE`, same output files and same `summarize`.
- The only difference is that it replaces the runner's RHS factory with the dissipative one.
- Verdict names are reported as S3K-a … S3K-e.

## Gates (fixed)

| ID | Setup | Pass if |
| --- | --- | --- |
| S3K-a space | as S3-a | as S3-a |
| S3K-b time | as S3-b | as S3-b |
| S3K-c long | as S3-c (Nx = 32 and 64 to T = 1000) | as S3-c: both finite to T = 1000; e(32)/e(64) at t = 100 in [13.0, 19.7]; at Nx = 64, e(1000) ≤ 1 and e(1000)/e(100) ≤ 20 |
| S3K-d memory | as S3-d | as S3-d |
| S3K-e independent | as S3-e | as S3-e |
| S3K-f dissipation order | max over slots and grid of \|Q q\| on the A = 0.1 gauge-wave data at t = 0 (whose continuum value is 0), Nx = 16, 32, 64, 128, 256 | observed orders of successive pairs in [4.7, 5.3] (r = 3, FD4) and [2.7, 3.3] (r = 2, FD2) |

S3K passes if all six pass. Each case is run once; a changed rerun is a new registration.

If S3K passes, S3's case is complete on the dissipative scheme. Freezing kernel v0.1 stays the
owner's decision after the report.

## Smoke checks before registration (no gated quantity)

- **Nyquist eigenvalue.** On u_i = (−1)^i at Nx = 24, Q u / u = −σ/h exactly, for r = 2 and r = 3.
- **Order on a smooth scalar.** On sin(2πx) at Nx = 20, 40, 80 (a scalar, not the gated
  gauge-wave slots), the observed orders are 2.982, 2.996 (r = 2) and 4.973, 4.993 (r = 3).
- **Effect on the error.** At Nx = 24 (not a gated grid), FD4, T = 1, the error ÷ A is
  4.857627e-3 without dissipation and 4.856768e-3 with it.
- **Sawtooth decay.** A 1e-6 sawtooth added to ln α at Nx = 24 behaves as follows over 10
  crossings:
  - without dissipation it stays at 1.00e-6;
  - with dissipation it decays by a factor of about 11 per crossing, to 5.6e-17 at t = 10. That
    is a rate of 2.4 per crossing, which equals σ/h.
- **Cost.** Nx = 64 with dissipation takes 26 ms per RK4 step with 2 threads, about 6.7 s per
  crossing.

## Expected wall time

`NR_THREADS=2`. About 2 h for the Nx = 64 long run, 25 min for Nx = 32, and 20 min for space,
time, the exact check and S3K-f. About 2.5–3 h in total.

## Reproduce

```
NR_THREADS=2 python -B -m experiments.s3_gauge_wave.run_dissipative run --out outputs/s3k-20261201-01
python -B -m experiments.s3_gauge_wave.run_dissipative summarize --out outputs/s3k-20261201-01
```
