"""S3: the AwA nonlinear gauge wave as one complete case (convergence in space and time, a
1000-crossing run, memory, and an independent exact-solution check). Registration:
docs/S3_GAUGE_WAVE.md; ACCEPTANCE below was committed before the first run.

Same physics as B1 (FO-CCZ4, harmonic slicing f = 1, kappa1 = 0, zero shift, Nx x 5 x 5 periodic
box of length 1), evolved with the native RHS and RK4 of B3 step 2 (kernel/native_evolve.py).

    python -B -m experiments.s3_gauge_wave.run_s3 run --out outputs/s3-20261201-01
    python -B -m experiments.s3_gauge_wave.run_s3 summarize --out outputs/s3-20261201-01
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import psutil

from science.numerical_relativity import BSSNState3D, FOCCZ4State3D
from experiments.b1_gauge_wave import run_b1
from kernel.native_evolve import base_fields, make_rhs, rk4, slots

from .independent import exact_fields

SPACE = dict(amplitudes=(0.01, 0.1), orders=(2, 4), points=(16, 32, 64, 128, 256), cfl=0.1, final_time=1.0)
TIME = dict(amplitude=0.01, order=4, points=32, cfls=(0.8, 0.4, 0.2, 0.1, 0.05), final_time=1.0)
LONG = dict(amplitude=0.01, order=4, points=(32, 64), cfl=0.25, final_time=1000)
CHECK_TIMES = (0.0, 0.37, 1.0, 100.0)
ACCEPTANCE = dict(
    order_window={2: (1.7, 2.3), 4: (3.7, 4.3)},
    time_order_window=(3.7, 4.3),
    long_ratio_window=(2 ** 3.7, 2 ** 4.3),  # e(Nx 32) / e(Nx 64) at t = 100
    long_fine_max_final_error=1.0,
    long_fine_max_growth_100_to_1000=20.0,
    long_max_rss_growth_mib=16.0,
    exact_max_abs_difference=1.0e-13,
    error_recompute_max_relative=1.0e-9,
)


def evolve(amplitude, order, nx, cfl, final_time):
    g = run_b1.grid(nx, order)
    steps = int(round(final_time * nx / cfl))
    q = slots(FOCCZ4State3D.from_bssn_state(BSSNState3D.gauge_wave(g, amplitude=amplitude)))
    rhs = make_rhs(spacing=g.spacing, order=order, gauge=run_b1.GAUGE, config=run_b1.CONFIG, harmonic=True)
    return g, rk4(q, final_time / steps, steps, rhs), steps


def error(fields, reference, amplitude):
    """max over the grid and the B1 fields of |numerical - reference| / A"""
    return max(float(np.max(np.abs(fields[f] - reference[f]))) for f in run_b1.FIELDS) / amplitude


def nr3d_exact(g, amplitude, t):
    s = BSSNState3D.gauge_wave(g, amplitude=amplitude, time=t)
    return {f: getattr(s, f) for f in run_b1.FIELDS}


def run_space(out):
    rows = []
    for amplitude in SPACE["amplitudes"]:
        for order in SPACE["orders"]:
            for nx in SPACE["points"]:
                start = time.perf_counter()
                g, q, steps = evolve(amplitude, order, nx, SPACE["cfl"], SPACE["final_time"])
                f = base_fields(q)
                rows.append(dict(amplitude=amplitude, order=order, nx=nx, steps=steps,
                                 error=error(f, nr3d_exact(g, amplitude, SPACE["final_time"]), amplitude),
                                 error_independent=error(f, exact_fields(g, amplitude, SPACE["final_time"]), amplitude),
                                 seconds=time.perf_counter() - start))
                print(json.dumps(rows[-1]), flush=True)
    write(out / "space.json", dict(settings=SPACE, rows=rows))


def run_time(out):
    p, rows, prev = TIME, [], None
    for cfl in p["cfls"]:
        _, q, steps = evolve(p["amplitude"], p["order"], p["points"], cfl, p["final_time"])
        f = base_fields(q)
        if prev is not None:
            rows[-1]["difference_to_half"] = error(prev, f, p["amplitude"])
        rows.append(dict(cfl=cfl, steps=steps))
        prev = f
        print(json.dumps(rows[-1]), flush=True)
    write(out / "time.json", dict(settings=p, rows=rows))


def run_long(out, nx):
    p = LONG
    g = run_b1.grid(nx, p["order"])
    per_unit = int(round(nx / p["cfl"]))
    q = slots(FOCCZ4State3D.from_bssn_state(BSSNState3D.gauge_wave(g, amplitude=p["amplitude"])))
    rhs = make_rhs(spacing=g.spacing, order=p["order"], gauge=run_b1.GAUGE, config=run_b1.CONFIG, harmonic=True)
    proc, samples, start = psutil.Process(), [], time.perf_counter()
    for unit in range(1, p["final_time"] + 1):
        q = rk4(q, 1.0 / per_unit, per_unit, rhs)
        e = error(base_fields(q), nr3d_exact(g, p["amplitude"], float(unit)), p["amplitude"])
        samples.append([unit, e, proc.memory_info().rss / 2 ** 20])
        if unit % 10 == 0 or not math.isfinite(e):
            write(out / f"long-nx{nx}.json", dict(settings=p, nx=nx, dt=1.0 / per_unit, samples=samples,
                                                  seconds=time.perf_counter() - start))
        if not math.isfinite(e):
            break
    print(json.dumps(dict(nx=nx, final=samples[-1])), flush=True)


def run_exact(out):
    rows = []
    for amplitude in SPACE["amplitudes"]:
        g = run_b1.grid(64, 4)
        for t in CHECK_TIMES:
            a, b = nr3d_exact(g, amplitude, t), exact_fields(g, amplitude, t)
            rows.append(dict(amplitude=amplitude, t=t, max_abs_difference=max(float(np.max(np.abs(a[f] - b[f]))) for f in run_b1.FIELDS)))
    write(out / "exact.json", dict(rows=rows))


def orders(errors):
    return [math.log2(a / b) for a, b in zip(errors, errors[1:])]


def summarize(out):
    acc, verdicts = ACCEPTANCE, {}
    space = json.loads((out / "space.json").read_text())["rows"]
    cases = []
    for amplitude in SPACE["amplitudes"]:
        for order in SPACE["orders"]:
            rs = [r for r in space if r["amplitude"] == amplitude and r["order"] == order]
            o, (lo, hi) = orders([r["error"] for r in rs]), acc["order_window"][order]
            cases.append(dict(amplitude=amplitude, order=order, errors=[r["error"] for r in rs], orders=o,
                              passed=all(lo <= x <= hi for x in o)))
    recompute = max(abs(r["error_independent"] - r["error"]) / r["error"] for r in space)
    verdicts["S3-a space"] = all(c["passed"] for c in cases)
    tr = json.loads((out / "time.json").read_text())["rows"]
    t_orders = orders([r["difference_to_half"] for r in tr if "difference_to_half" in r])
    verdicts["S3-b time"] = all(acc["time_order_window"][0] <= x <= acc["time_order_window"][1] for x in t_orders)
    long = {nx: json.loads((out / f"long-nx{nx}.json").read_text()) for nx in LONG["points"]}
    e = {nx: {s[0]: s[1] for s in d["samples"]} for nx, d in long.items()}
    complete = all(len(d["samples"]) == LONG["final_time"] and all(math.isfinite(s[1]) for s in d["samples"]) for d in long.values())
    ratio100, fine = e[32][100] / e[64][100], e[64]
    rss = {nx: [d["samples"][0][2], max(s[2] for s in d["samples"])] for nx, d in long.items()}
    verdicts["S3-c long"] = bool(complete and acc["long_ratio_window"][0] <= ratio100 <= acc["long_ratio_window"][1]
                                 and fine[1000] <= acc["long_fine_max_final_error"]
                                 and fine[1000] / fine[100] <= acc["long_fine_max_growth_100_to_1000"])
    verdicts["S3-d memory"] = all(r[1] - r[0] <= acc["long_max_rss_growth_mib"] for r in rss.values())
    ex = json.loads((out / "exact.json").read_text())["rows"]
    worst_exact = max(r["max_abs_difference"] for r in ex)
    verdicts["S3-e independent"] = bool(worst_exact <= acc["exact_max_abs_difference"] and recompute <= acc["error_recompute_max_relative"])
    summary = dict(
        verdicts=verdicts, passed=all(verdicts.values()), space=cases, error_recompute_max_relative=recompute,
        time=dict(differences=[r.get("difference_to_half") for r in tr], orders=t_orders),
        long={nx: dict(error_at={t: e[nx].get(t) for t in (1, 10, 100, 500, 1000)}, rss_first_max_mib=rss[nx],
                       seconds=long[nx]["seconds"]) for nx in LONG["points"]},
        long_ratio_32_over_64={t: e[32][t] / e[64][t] for t in (1, 10, 100, 500, 1000) if t in e[32] and t in e[64]},
        long_fine_growth_100_to_1000=fine.get(1000, math.nan) / fine[100],
        exact_worst_abs_difference=worst_exact,
        python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
    )
    write(out / "summary.json", summary)
    print(json.dumps(dict(verdicts=verdicts, passed=summary["passed"])))


def write(path, payload):
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("run", "summarize"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", default=["exact", "space", "time", "long32", "long64"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "summarize":
        return summarize(a.out)
    for part in a.parts:
        if part == "exact": run_exact(a.out)
        elif part == "space": run_space(a.out)
        elif part == "time": run_time(a.out)
        elif part.startswith("long"): run_long(a.out, int(part[4:]))


if __name__ == "__main__":
    main()
