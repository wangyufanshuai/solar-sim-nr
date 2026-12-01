"""S3 diagnostic: what is the mode that ends the S3-c long runs near t = 185? Registration:
docs/S3_DIAGNOSTIC.md; RULES below were committed before the first run. A diagnostic only: it
adds no gate to S3 and does not change the S3 verdict.

Same physics and long-run settings as S3-c (A = 0.01, FD4, dt = 0.25 h, harmonic slicing f = 1,
zero shift, Nx x 5 x 5 periodic, native RHS and RK4), with four variations:
  D1  resolution: Nx = 32, 64, 128 (kappa1 = 0, no seed)
  D2  mode shape: the error field (numerical - exact) at the first crossing with e/A >= 2
  D3  damping: Nx = 32 with kappa1 = 0.1 and 1.0
  D4  seeding: Nx = 32 with eps * n(x) added to ln(alpha), n ~ N(0, 1) per x column (the same in
      every y, z), eps = 1e-12 and 1e-8

    NR_THREADS=2 python -B -m experiments.s3_gauge_wave.diagnose run --out outputs/s3d-20261201-01
    python -B -m experiments.s3_gauge_wave.diagnose summarize --out outputs/s3d-20261201-01
    python -B -m experiments.s3_gauge_wave.diagnose plot --out outputs/s3d-20261201-01 --png docs/s3-diagnostic-20261201.png
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

from science.numerical_relativity import BSSNState3D, FOCCZ4State3D
from experiments.b1_gauge_wave import run_b1
from kernel.native_evolve import base_fields, make_rhs, rk4, slots

from .run_s3 import LONG, nr3d_exact, write

S3_RUN = Path("outputs/s3-20261201-01")
CASES = {  # name: (nx, kappa1, seed eps, last crossing)
    "nx32": (32, 0.0, 0.0, 300), "nx64": (64, 0.0, 0.0, 300), "nx128": (128, 0.0, 0.0, 300),
    "k0.1": (32, 0.1, 0.0, 400), "k1": (32, 1.0, 0.0, 400),
    "seed1e-12": (32, 0.0, 1e-12, 300), "seed1e-8": (32, 0.0, 1e-8, 300),
}
SNAPSHOT_LEVELS = (0.5, 2.0, 10.0)  # save the slots at the first crossing with e/A at or above each
SEED = 20261201
RULES = dict(
    onset=1.0, late=20.0,                     # r = ln(e(t2)/e(t1)) / (t2 - t1), t1, t2 first crossings with e/A >= 1, >= 20
    d1_independent=(0.83, 1.2),               # r(128)/r(32) in this range: resolution-independent
    d1_dependent=(0.5, 2.0),                  # r(128)/r(32) <= 0.5 or >= 2 (or no onset by t = 300): resolution-dependent
    d2_level=2.0, d2_dominant=0.1,            # shape at the e/A >= 2 snapshot; fields with max|d| >= 0.1 of the largest
    d2_low_k=3, d2_smooth=0.9, d2_grid=0.5,   # smooth: every dominant field >= 90 % of energy at k <= 3 (all Nx);
                                              # grid-scale: any dominant field >= 50 % at k >= Nx/4 (any Nx)
    d3_sensitive=0.5, d3_insensitive=0.2, d3_onset_shift=10,
    d4_tolerance=0.3, d4_not_seeded=10,
)


def field_components(fields):
    """each scalar component of the B1 fields, named e.g. a_01"""
    out = {}
    for f in run_b1.FIELDS:
        v = fields[f]
        if v.ndim == 3:
            out[f] = v
        elif v.ndim == 4:
            for i in range(3):
                out[f"{f}_{i}"] = v[..., i]
        else:
            for i in range(3):
                for j in range(i, 3):
                    out[f"{f}_{i}{j}"] = v[..., i, j]
    return out


def run_case(out, name):
    nx, kappa1, eps, last = CASES[name]
    g = run_b1.grid(nx, LONG["order"])
    per_unit = int(round(nx / LONG["cfl"]))
    q = slots(FOCCZ4State3D.from_bssn_state(BSSNState3D.gauge_wave(g, amplitude=LONG["amplitude"])))
    if eps:
        q[6] += eps * np.random.default_rng(SEED).standard_normal(nx)[:, None, None]
    config = replace(run_b1.CONFIG, kappa1=kappa1)
    rhs = make_rhs(spacing=g.spacing, order=LONG["order"], gauge=run_b1.GAUGE, config=config, harmonic=True)
    amp, samples, saved, start = LONG["amplitude"], [], [], time.perf_counter()
    for unit in range(1, last + 1):
        q = rk4(q, 1.0 / per_unit, per_unit, rhs)
        num, ref = field_components(base_fields(q)), field_components(nr3d_exact(g, amp, float(unit)))
        per = {k: float(np.max(np.abs(num[k] - ref[k]))) / amp for k in num}
        e = max(per.values()) if all(math.isfinite(v) for v in per.values()) else math.nan
        samples.append([unit, e, max(per, key=per.get)])
        for level in SNAPSHOT_LEVELS:
            if level not in saved and e >= level and math.isfinite(e):
                np.save(out / f"{name}-q-t{unit}.npy", q)
                saved.append(level)
                samples[-1].append(dict(snapshot=level, per_field=per))
        if unit % 10 == 0 or not math.isfinite(e) or unit == last:
            write(out / f"{name}.json", dict(case=name, nx=nx, kappa1=kappa1, eps=eps, dt=1.0 / per_unit,
                                              samples=samples, seconds=time.perf_counter() - start))
        if not math.isfinite(e):
            break
    print(json.dumps(dict(case=name, final=samples[-1][:3], seconds=time.perf_counter() - start)), flush=True)


def rate(samples):
    """(t1, t2, r) from the registered thresholds; None where a threshold is never reached"""
    t1 = next((s for s in samples if math.isfinite(s[1]) and s[1] >= RULES["onset"]), None)
    t2 = next((s for s in samples if math.isfinite(s[1]) and s[1] >= RULES["late"]), None)
    r = math.log(t2[1] / t1[1]) / (t2[0] - t1[0]) if t1 and t2 else None
    return dict(t1=t1 and t1[0], t2=t2 and t2[0], r=r)


def shape(out, name, nx):
    """per-component spectrum in x of the y,z-mean error, and the share off that mean"""
    d = json.loads((out / f"{name}.json").read_text())
    unit = next(s[0] for s in d["samples"] if len(s) > 3 and any(x.get("snapshot") == RULES["d2_level"] for x in s[3:]))
    g = run_b1.grid(nx, LONG["order"])
    num = field_components(base_fields(np.load(out / f"{name}-q-t{unit}.npy")))
    ref = field_components(nr3d_exact(g, LONG["amplitude"], float(unit)))
    rows = {}
    for k in num:
        diff = (num[k] - ref[k]) / LONG["amplitude"]
        mean = diff.mean(axis=(1, 2))
        power = np.abs(np.fft.rfft(mean)) ** 2
        total = max(float(power.sum()), 1e-300)
        rows[k] = dict(max=float(np.max(np.abs(diff))),
                       transverse=float(np.max(np.abs(diff - mean[:, None, None])) / max(np.max(np.abs(diff)), 1e-300)),
                       low=float(power[: RULES["d2_low_k"] + 1].sum() / total),
                       high=float(power[nx // 4:].sum() / total),
                       peak_k=int(np.argmax(power)))
    top = max(r["max"] for r in rows.values())
    dominant = [k for k, r in rows.items() if r["max"] >= RULES["d2_dominant"] * top]
    return dict(t=unit, dominant=dominant, fields=rows)


def summarize(out):
    cases = {n: json.loads((out / f"{n}.json").read_text()) for n in CASES if (out / f"{n}.json").exists()}
    rates = {n: rate(c["samples"]) for n, c in cases.items()}
    s3 = {nx: json.loads((S3_RUN / f"long-nx{nx}.json").read_text())["samples"] for nx in (32, 64)}
    reproduce = {}
    for nx in (32, 64):
        mine = {s[0]: s[1] for s in cases[f"nx{nx}"]["samples"]}
        diffs = [abs(mine[t] - e) / e for t, e, _ in s3[nx] if t in mine and math.isfinite(e) and t <= 100]
        reproduce[nx] = max(diffs)
    rr = lambda n: rates[n]["r"]
    ratio = rr("nx128") / rr("nx32") if rr("nx128") and rr("nx32") else None
    lo, hi = RULES["d1_independent"]
    d1 = ("resolution-dependent" if ratio is None or ratio <= RULES["d1_dependent"][0] or ratio >= RULES["d1_dependent"][1]
          else "resolution-independent" if lo <= ratio <= hi else "inconclusive")
    shapes = {nx: shape(out, f"nx{nx}", nx) for nx in (32, 64, 128) if f"nx{nx}" in cases}
    smooth = all(s["fields"][k]["low"] >= RULES["d2_smooth"] for s in shapes.values() for k in s["dominant"])
    grid = any(s["fields"][k]["high"] >= RULES["d2_grid"] for s in shapes.values() for k in s["dominant"])
    d2 = "grid-scale" if grid else "smooth" if smooth else "mixed"
    base = rates["nx32"]
    d3 = {}
    for n in ("k0.1", "k1"):
        r = rates[n]
        if r["t1"] is None or (r["r"] is not None and r["r"] <= (1 - RULES["d3_sensitive"]) * base["r"]):
            d3[n] = "damping-sensitive"
        elif r["r"] is not None and abs(r["r"] / base["r"] - 1) <= RULES["d3_insensitive"] and abs(r["t1"] - base["t1"]) <= RULES["d3_onset_shift"]:
            d3[n] = "insensitive"
        else:
            d3[n] = "inconclusive"
    a, b = rates["seed1e-12"], rates["seed1e-8"]
    predicted = math.log(1e4) / base["r"]
    shift = a["t1"] - b["t1"] if a["t1"] and b["t1"] else None
    d4 = ("not seed-limited" if shift is not None and abs(shift) < RULES["d4_not_seeded"]
          else "seed-limited linear mode" if shift is not None and abs(shift / predicted - 1) <= RULES["d4_tolerance"]
          else "inconclusive")
    summary = dict(rates=rates, reproduce_s3_max_relative_to_t100=reproduce, d1=dict(ratio_128_over_32=ratio, reading=d1),
                   d2=dict(reading=d2, shapes=shapes), d3=d3, d4=dict(shift=shift, predicted=predicted, reading=d4),
                   seconds={n: c["seconds"] for n, c in cases.items()}, rules=RULES,
                   python=platform.python_version(), numpy=np.__version__, platform=platform.platform())
    write(out / "summary.json", summary)
    print(json.dumps(dict(d1=d1, d2=d2, d3=d3, d4=d4, ratio=ratio, shift=shift, predicted=predicted)))


def plot(out, png):
    """error curves of every case and the x spectrum of the h_xx error at the e/A >= 2 snapshot (added after the run)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"nx32": "#e07b00", "nx64": "#2a6fdb", "nx128": "#1a9e77", "seed1e-12": "#7a5195", "seed1e-8": "#c0392b",
               "k0.1": "#888888", "k1": "#333333"}
    curves = lambda n: [(s[0], s[1]) for s in json.loads((out / f"{n}.json").read_text())["samples"] if math.isfinite(s[1])]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, names in enumerate((("nx32", "nx64", "nx128"), ("nx32", "seed1e-12", "seed1e-8", "k0.1", "k1"))):
        for n in names:
            c = curves(n)
            ax[i].semilogy([x[0] for x in c], [x[1] for x in c], color=colours[n], lw=1.5, label=n)
        ax[i].axhline(RULES["onset"], color="#cccccc", lw=0.8)
        ax[i].set(xlabel="crossings t", ylabel="max error / A", ylim=(1e-5, 1e2))
        ax[i].legend(fontsize=8)
    ax[0].set_title("D1 resolution (kappa1 = 0, no seed)")
    ax[1].set_title("D3 damping and D4 seeds, Nx = 32")
    for nx in (32, 64, 128):
        sh = shape(out, f"nx{nx}", nx)
        g = run_b1.grid(nx, LONG["order"])
        num = field_components(base_fields(np.load(out / f"nx{nx}-q-t{sh['t']}.npy")))["h_00"]
        ref = field_components(nr3d_exact(g, LONG["amplitude"], float(sh["t"])))["h_00"]
        power = np.abs(np.fft.rfft(((num - ref) / LONG["amplitude"]).mean(axis=(1, 2)))) ** 2
        k = np.arange(power.size)
        ax[2].semilogy(k / nx, power / power.sum(), "-o", ms=2.5, color=colours[f"nx{nx}"], lw=1, label=f"Nx = {nx}, t = {sh['t']}")
    ax[2].set(xlabel="k / Nx (0.5 = grid Nyquist)", ylabel="share of power", title="D2 spectrum of the h_xx error at e/A >= 2")
    ax[2].legend(fontsize=8)
    for x in ax:
        x.grid(True, which="major", color="#dddddd", lw=0.6)
    fig.tight_layout()
    fig.savefig(png, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("run", "summarize", "plot"))
    ap.add_argument("--png", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "summarize":
        return summarize(a.out)
    if a.command == "plot":
        return plot(a.out, a.png)
    for name in a.cases:
        run_case(a.out, name)


if __name__ == "__main__":
    main()
