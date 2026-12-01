"""S3K: the S3 gauge-wave case with Kreiss-Oliger dissipation (kernel/dissipation.py). Registration:
docs/S3_DISSIPATION.md; SIGMA and DISSIPATION_ORDER_WINDOW below were committed before the first run.

The protocol is S3's, unchanged: the S3 runner (run_s3.run_space / run_time / run_long / run_exact /
summarize, with its settings and ACCEPTANCE) is executed with its RHS factory replaced by one that
adds sigma-scaled Kreiss-Oliger dissipation (order 6 with FD4, order 4 with FD2) to every slot,
along all three axes. One new gate, S3K-f, checks that the dissipation term itself converges to
zero at its design order on smooth data.

    NR_THREADS=2 python -B -m experiments.s3_gauge_wave.run_dissipative run --out outputs/s3k-20261201-01
    python -B -m experiments.s3_gauge_wave.run_dissipative summarize --out outputs/s3k-20261201-01
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from science.numerical_relativity import BSSNState3D, FOCCZ4State3D
from experiments.b1_gauge_wave import run_b1
from kernel import native_evolve
from kernel.dissipation import kreiss_oliger, with_dissipation

from . import run_s3

SIGMA = 0.1
DISSIPATION_POINTS = (16, 32, 64, 128, 256)
DISSIPATION_ORDER_WINDOW = {4: (4.7, 5.3), 2: (2.7, 3.3)}  # truncation O(h^5) with FD4, O(h^3) with FD2


def dissipative_make_rhs(**kw):
    return with_dissipation(native_evolve.make_rhs(**kw), spacing=kw["spacing"], order=kw["order"], sigma=SIGMA)


def run_dissipation_order(out):
    """max over slots and grid of |Q q| on the A = 0.1 gauge wave at t = 0; Q of the continuum data is 0"""
    rows = []
    for order in (2, 4):
        for nx in DISSIPATION_POINTS:
            g = run_b1.grid(nx, order)
            q = native_evolve.slots(FOCCZ4State3D.from_bssn_state(BSSNState3D.gauge_wave(g, amplitude=0.1)))
            rows.append(dict(order=order, nx=nx, max_abs=float(np.max(np.abs(kreiss_oliger(q, spacing=g.spacing, order=order, sigma=SIGMA))))))
    run_s3.write(out / "dissipation.json", dict(sigma=SIGMA, rows=rows))


def summarize(out):
    run_s3.summarize(out)
    s = json.loads((out / "summary.json").read_text())
    rows = json.loads((out / "dissipation.json").read_text())["rows"]
    d = {}
    for order, (lo, hi) in DISSIPATION_ORDER_WINDOW.items():
        values = [r["max_abs"] for r in rows if r["order"] == order]
        orders = [math.log2(a / b) for a, b in zip(values, values[1:])]
        d[order] = dict(max_abs=values, orders=orders, passed=all(lo <= x <= hi for x in orders))
    verdicts = {k.replace("S3-", "S3K-"): v for k, v in s["verdicts"].items()}
    verdicts["S3K-f dissipation order"] = all(v["passed"] for v in d.values())
    s.update(verdicts=verdicts, passed=all(verdicts.values()), sigma=SIGMA, dissipation=d)
    run_s3.write(out / "summary.json", s)
    print(json.dumps(dict(verdicts=verdicts, passed=s["passed"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("run", "summarize"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", default=["dissipation", "exact", "space", "time", "long32", "long64"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "summarize":
        return summarize(a.out)
    run_s3.make_rhs = dissipative_make_rhs  # the S3 runner, unchanged, on the dissipative RHS
    for part in a.parts:
        if part == "dissipation": run_dissipation_order(a.out)
        elif part == "exact": run_s3.run_exact(a.out)
        elif part == "space": run_s3.run_space(a.out)
        elif part == "time": run_s3.run_time(a.out)
        elif part.startswith("long"): run_s3.run_long(a.out, int(part[4:]))


if __name__ == "__main__":
    main()
