"""Experiment 2: the open-access fishery (Gordon-Schaefer with effort dynamics).

Output: results/fishery/{noise.csv, summary.json, example.png}
"""
import common

import numpy as np

from sindypop.derivatives import add_noise
from sindypop.dynamics import simulate
from sindypop.fishery import OpenAccessFishery, identify
from sindypop.plotting import phase_and_series
from sindypop.sindy import SparseModel

MODEL = OpenAccessFishery()
X0 = (0.95, 0.1)
HORIZON, DT = 40.0, 0.1
THRESHOLD = 0.1
NOISES = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1)
METHODS = ("finite difference", "smoothing spline")
SEEDS = range(20)
EXAMPLE = {"noise": 0.02, "method": "smoothing spline", "seed": 0}


def main() -> None:
    out = common.output_dir("fishery")
    rows = []
    for noise in NOISES:
        for method in METHODS:
            runs = [identify(MODEL, X0, HORIZON, DT, noise, method, s, THRESHOLD)[1] for s in SEEDS]
            rows.append({"noise": noise, "method": method,
                         "support_rate": f"{np.mean([r['support'] for r in runs]):.2f}",
                         "median_equilibrium_error": f"{np.median([r['equilibrium_error'] for r in runs]):.2e}",
                         "median_eigenvalue_error": f"{np.median([r['eigenvalue_error'] for r in runs]):.2e}",
                         "stable_focus_rate": f"{np.mean([r['stable_focus'] for r in runs]):.2f}"})
    common.write_csv(out / "noise.csv", rows)

    learned, example = identify(MODEL, X0, HORIZON, DT, EXAMPLE["noise"], EXAMPLE["method"], EXAMPLE["seed"],
                                THRESHOLD)
    eq = np.array([example["x_star"], example["E_star"]])
    eig = np.linalg.eigvals(learned.jacobian(eq))
    true_eig = np.linalg.eigvals(MODEL.equilibrium_jacobian())
    summary = {
        "true": {"equations": SparseModel(learned.library, 2, MODEL.coefficients(learned.library)).equations(),
                 "equilibrium": MODEL.equilibrium().round(10).tolist(),
                 "eigenvalues": [f"{z.real:.6f}{z.imag:+.6f}i" for z in sorted(true_eig, key=lambda z: z.imag)]},
        "example": {**EXAMPLE, "equations": learned.equations(),
                    "equilibrium": [round(example["x_star"], 6), round(example["E_star"], 6)],
                    "eigenvalues": [f"{z.real:.6f}{z.imag:+.6f}i" for z in sorted(eig, key=lambda z: z.imag)]},
    }
    common.write_json(out / "summary.json", summary)

    t = np.arange(0.0, HORIZON + DT / 2, DT)
    data = add_noise(simulate(MODEL.rhs, X0, t), EXAMPLE["noise"], np.random.default_rng(EXAMPLE["seed"]))
    phase_and_series(t, data, simulate(MODEL.rhs, X0, t), simulate(learned.vector_field(), X0, t),
                     MODEL.equilibrium(), eq, ("stock $x$", "effort $E$"), out / "example.png")
    common.print_table(rows)
    print("\n".join(learned.equations()))


if __name__ == "__main__":
    main()
