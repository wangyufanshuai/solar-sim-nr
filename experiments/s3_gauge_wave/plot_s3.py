"""S3 error curves from a finished run directory.

    python -B -m experiments.s3_gauge_wave.plot_s3 --out outputs/s3-20261201-01 --png docs/s3-gauge-wave-20261201.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

BLUE, ORANGE, GREY = "#2a6fdb", "#e07b00", "#888888"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--png", type=Path, required=True)
    a = ap.parse_args()
    space = json.loads((a.out / "space.json").read_text())["rows"]
    tr = [r for r in json.loads((a.out / "time.json").read_text())["rows"] if "difference_to_half" in r]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))

    for amp, colour in ((0.01, BLUE), (0.1, ORANGE)):
        for order, style in ((2, "--"), (4, "-")):
            rs = [r for r in space if r["amplitude"] == amp and r["order"] == order]
            ax[0].loglog([r["nx"] for r in rs], [r["error"] for r in rs], style, color=colour, marker="o", ms=4, lw=1.5,
                         label=f"A = {amp}, FD{order}")
    for order in (2, 4):  # reference slopes through the A = 0.01 coarsest point
        r0 = next(r for r in space if r["amplitude"] == 0.01 and r["order"] == order and r["nx"] == 16)
        xs = [16, 256]
        ax[0].loglog(xs, [r0["error"] * (16 / x) ** order for x in xs], ":", color=GREY, lw=1)
    ax[0].set(xlabel="Nx", ylabel="max error / A at T = 1", title="S3-a space (dotted: slopes 2 and 4)")
    ax[0].legend(fontsize=8)

    ax[1].loglog([r["cfl"] for r in tr], [r["difference_to_half"] for r in tr], "-o", color=BLUE, ms=4, lw=1.5)
    c0, d0 = tr[0]["cfl"], tr[0]["difference_to_half"]
    ax[1].loglog([c0, tr[-1]["cfl"]], [d0, d0 * (tr[-1]["cfl"] / c0) ** 4], ":", color=GREY, lw=1)
    ax[1].set(xlabel="CFL (dt / h)", ylabel="|u(CFL) − u(CFL/2)| / A", title="S3-b time, FD4 Nx 32 (dotted: slope 4)")

    for nx, colour in ((32, ORANGE), (64, BLUE)):
        s = json.loads((a.out / f"long-nx{nx}.json").read_text())["samples"]
        ax[2].loglog([x[0] for x in s], [x[1] for x in s], color=colour, lw=1.5, label=f"Nx = {nx}")
    ax[2].loglog([1, 1000], [1e-4, 1e-1], ":", color=GREY, lw=1)
    ax[2].set(xlabel="crossings t", ylabel="max error / A", title="S3-c long run, FD4 (dotted: ∝ t)")
    ax[2].legend(fontsize=8)
    ax[0].set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
    ax[1].set_xticks([0.05, 0.1, 0.2, 0.4, 0.8], ["0.05", "0.1", "0.2", "0.4", "0.8"])
    for x in ax:
        x.xaxis.set_minor_formatter(NullFormatter())
        x.grid(True, which="major", color="#dddddd", lw=0.6)
    fig.tight_layout()
    fig.savefig(a.png, dpi=130)


if __name__ == "__main__":
    main()
