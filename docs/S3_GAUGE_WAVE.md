# S3 — the nonlinear gauge wave as one complete case (registration, 2026-12-01)

Status: **RUN 01 DONE, NOT PASSED** (2026-12-01): S3-a, b, d, e pass; S3-c fails, both long runs
overflow near t ≈ 185. Report: [S3_RESULTS_20261201.md](S3_RESULTS_20261201.md). Registered
(committed and pushed) before the first run. Code: `experiments/s3_gauge_wave/run_s3.py` (gates in `ACCEPTANCE`) and
`experiments/s3_gauge_wave/independent.py`.

Roadmap: Orbit Atlas `docs/ROADMAP.md` S3, restarted by the owner on 2026-11-30: take one of
the S2 / B1 tests and make it a complete experiment (parameters, error curves, reproduction
commands, an independent check), then freeze the kernel as the small research and teaching
kernel v0.1 after the owner's review. Out of scope, unchanged: GPU NR, AMR, binaries,
waveforms.

## Case

The AwA nonlinear gauge wave, as in B1 ([B1_GAUGE_WAVE.md](B1_GAUGE_WAVE.md)):
`ds² = H(−dt² + dx²) + dy² + dz²`, `H = 1 − A sin(2π(x − t))`, FO-CCZ4 with harmonic slicing
f = 1 (B1's exact correction), kappa1 = 0, zero shift with shift evolution off, Grid Nx × 5 × 5,
periodic box of length 1 in x, classical RK4. Evolution uses the native RHS and RK4 of
B3 step 2 (`kernel/native_evolve.py`), which reproduced all B1 numbers to 1.7e-10 relative.

Error = max over the grid and over chi, h, K, Ã, Theta, GammaHat and lapse of
|numerical − exact| ÷ A, with the exact slice from `BSSNState3D.gauge_wave`.

Pre-registration smoke check (no gated run): the independent exact slice matches
`BSSNState3D.gauge_wave` at A = 0.1, t = 0.37, Nx = 16 to 2.2e-16; one FD4 Nx = 32 A = 0.01
run to T = 1 gives 1.5453e-3, B1's recorded 1.55e-3.

## Gates (fixed)

| ID | Setup | Pass if |
| --- | --- | --- |
| S3-a space | A = 0.01 and 0.1; FD2 and FD4; Nx = 16, 32, 64, 128, 256; dt = 0.1 h; T = 1 | every observed order of successive pairs within ±0.3 of the design order: [1.7, 2.3] (FD2), [3.7, 4.3] (FD4) |
| S3-b time | A = 0.01; FD4; Nx = 32; T = 1; CFL = 0.8, 0.4, 0.2, 0.1, 0.05 | with D(c) = error-norm of (solution at CFL c − solution at c/2), the three orders log2(D(c)/D(c/2)) lie in [3.7, 4.3] |
| S3-c long | A = 0.01; FD4; Nx = 32 and 64; dt = 0.25 h; T = 1000; error every crossing | both finite to T = 1000; e(32)/e(64) at t = 100 in [2^3.7, 2^4.3] = [13.0, 19.7]; Nx = 64: e(1000) ≤ 1 and e(1000)/e(100) ≤ 20 |
| S3-d memory | the two S3-c runs | resident memory at the end of the run ≤ that after the first crossing + 16 MiB |
| S3-e independent | `independent.py`: the exact slice rebuilt from the 4-metric by generic 3+1 tensor algebra (matrix inverse, determinant, contraction), not from `BSSNState3D.gauge_wave` or `ccz4_reference` | matches `BSSNState3D.gauge_wave` to ≤ 1e-13 absolute in every field for A = 0.01, 0.1 at t = 0, 0.37, 1, 100 (Nx = 64); every S3-a error recomputed against it agrees to ≤ 1e-9 relative |

S3 passes if all five pass. Each case is run once; a changed rerun is a new registration.

Why these gates:
- S3-a and S3-b are the roadmap's convergence criterion (observed order within ±0.3).
- S3-c replaces B1's late log-slope gate, which only separated linear from exponential growth by a
  factor of 1.4: linear phase drift gives e(1000)/e(100) ≈ 10, while any exponential mode with a
  rate ≥ 0.004 per crossing gives more than 36. The convergence ratio is taken at t = 100, where the
  Nx = 32 error (≈ 0.15 A in B1) is still far from the dephasing saturation (≈ 2 A).
- S3-d is the roadmap's "memory does not grow with the number of steps".

Reported, not gated: the full error curves, e(32)/e(64) at other times, wall times, and the
Nx = 32 error at T = 1000 (expected near saturation).

Threads: `NR_THREADS=2`. On this laptop, with other load present, 1 and 8 threads showed
10–20× step-time swings on the Nx = 64 grid during the smoke check while 2 threads stayed steady;
the thread count only changes summation order inside the RHS, not the algorithm.

## Reproduce

```
NR_THREADS=2 python -B -m experiments.s3_gauge_wave.run_s3 run --out outputs/s3-20261201-01
python -B -m experiments.s3_gauge_wave.run_s3 summarize --out outputs/s3-20261201-01
```
