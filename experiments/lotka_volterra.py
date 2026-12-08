"""Experiment 1: recovery of the Lotka-Volterra equations against noise level and sampling interval.

Output: results/lotka_volterra/{trials.csv, grid.csv, recovery.png} and docs/lotka_volterra_recovery.png
"""
import common

import numpy as np

from sindypop.derivatives import METHODS
from sindypop.lotka_volterra import LotkaVolterra, recovery_trial
from sindypop.plotting import recovery_heatmaps

MODEL = LotkaVolterra()
X0 = (6.0, 2.0)
HORIZON = 30.0
THRESHOLD = 0.1
DTS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
NOISES = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
SEEDS = range(10)


def main() -> None:
    out = common.output_dir("lotka_volterra")
    trials, grid = [], []
    rate = {m: np.zeros((len(DTS), len(NOISES))) for m in METHODS}
    error = {m: np.zeros((len(DTS), len(NOISES))) for m in METHODS}
    for i, dt in enumerate(DTS):
        for j, noise in enumerate(NOISES):
            for method in METHODS:
                runs = [recovery_trial(MODEL, X0, HORIZON, dt, noise, method, s, THRESHOLD) for s in SEEDS]
                trials += [{"dt": dt, "noise": noise, "method": method, "seed": s, "support": r["support"],
                            "error": f"{r['error']:.6e}"} for s, r in zip(SEEDS, runs)]
                rate[method][i, j] = np.mean([r["support"] for r in runs])
                error[method][i, j] = np.median([r["error"] for r in runs])
                grid.append({"dt": dt, "noise": noise, "method": method, "support_rate": f"{rate[method][i, j]:.2f}",
                             "median_error": f"{error[method][i, j]:.3e}"})
        print(f"dt = {dt}: done", flush=True)
    common.write_csv(out / "trials.csv", trials)
    common.write_csv(out / "grid.csv", grid)
    recovery_heatmaps(rate, error, DTS, NOISES, out / "recovery.png", common.DOCS / "lotka_volterra_recovery.png")
    common.print_table(grid)


if __name__ == "__main__":
    main()
