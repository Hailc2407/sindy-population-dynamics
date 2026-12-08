"""Experiment 3: Rosenzweig-MacArthur model, Hopf threshold in K of the learned models.

Training data: four trajectories at each of two carrying capacities, either straddling the Hopf
point (K = 2.5, 4) or both below it (K = 2, 2.5). The parameter k = 1/K is a library variable.
Output: results/rosenzweig_macarthur/{runs.csv, summary.csv, example.json, hopf.png}
and docs/rosenzweig_macarthur_hopf.png
"""
import common

import numpy as np

from sindypop.dynamics import PeriodicOrbit, equilibrium_branch, hopf_threshold, periodic_orbit
from sindypop.plotting import hopf_figure
from sindypop.rosenzweig_macarthur import (RosenzweigMacArthur, identify_rational, polynomial_library,
                                           rational_library, training_data)
from sindypop.sindy import SparseModel, fit

MODEL = RosenzweigMacArthur()
DESIGNS = {"straddling": (2.5, 4.0), "below": (2.0, 2.5)}
INITIAL_STATES = ((0.5, 0.5), (2.0, 0.5), (1.5, 2.0), (0.5, 2.5))
HORIZON, DT = 40.0, 0.1
THRESHOLD = 0.1
H_GRID = np.round(np.arange(0.2, 3.0 + 1e-9, 0.05), 2)
NOISES = (0.0, 0.01, 0.02, 0.05)
SEEDS = range(5)
K_SCAN = np.linspace(1.5, 8.0, 131)
EXAMPLE = {"design": "below", "noise": 0.02, "seed": 0}
K_CYCLE = 4.0
K_BRANCH = np.round(np.arange(1.9, 6.0, 0.2), 2)
TRUE_SUPPORT = MODEL.coefficients(rational_library(MODEL.h)) != 0


def true_model() -> SparseModel:
    """The true vector field written in the rational library with the true h."""
    library = rational_library(MODEL.h)
    return SparseModel(library, 2, MODEL.coefficients(library))


def fit_models(design: str, noise: float, seed: int) -> tuple[SparseModel, float, SparseModel]:
    Z, dX = training_data(MODEL, DESIGNS[design], INITIAL_STATES, HORIZON, DT, noise, seed)
    rational, h = identify_rational(Z, dX, H_GRID, THRESHOLD)
    return rational, h, fit(polynomial_library(3), Z, dX, THRESHOLD)


def learned_hopf(model: SparseModel) -> float | None:
    """Hopf threshold of a learned model, continuing the equilibrium from (1, 1) at K = 1.5."""
    try:
        return hopf_threshold(model, (1.0, 1.0), K_SCAN)
    except (RuntimeError, np.linalg.LinAlgError):
        return None


def limit_cycle(model: SparseModel, x_eq: np.ndarray, K: float) -> PeriodicOrbit | None:
    """Cycle reached from x_eq + (0.5, 0), sectioned at x = x_eq[0]."""
    with np.errstate(all="ignore"):
        return periodic_orbit(model.vector_field((1.0 / K,)), x_eq + np.array([0.5, 0.0]), (0, x_eq[0]),
                              transient=600.0, horizon=200.0)


def branch(model: SparseModel) -> dict:
    """Equilibrium continued in K, its stability (sign of the trace) and the range of x on the cycle."""
    n = K_BRANCH.size
    out = {"K": K_BRANCH, "x_eq": np.full(n, np.nan), "stable": np.zeros(n, bool), "x_min": np.full(n, np.nan),
           "x_max": np.full(n, np.nan), "K_H": learned_hopf(model)}
    try:
        eqs = equilibrium_branch(model, (1.0, 1.0), 1.0 / K_BRANCH)
    except (RuntimeError, np.linalg.LinAlgError):
        return out
    for i, (K, x) in enumerate(zip(K_BRANCH, eqs)):
        out["x_eq"][i] = x[0]
        out["stable"][i] = np.trace(model.jacobian(x, (1.0 / K,))) < 0
        orbit = None if out["stable"][i] else limit_cycle(model, x, K)
        if orbit is not None:
            out["x_min"][i], out["x_max"][i] = orbit.orbit[:, 0].min(), orbit.orbit[:, 0].max()
    return out


def fmt(value: float | None) -> str:
    return "none" if value is None else f"{value:.6f}"


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for design in DESIGNS:
        for noise in NOISES:
            sel = [r for r in rows if r["design"] == design and r["noise"] == noise]
            kh = np.array([float(r["rational_K_H"]) for r in sel if r["rational_K_H"] != "none"])
            pk = [float(r["polynomial_K_H"]) for r in sel if r["polynomial_K_H"] != "none"]
            summary.append({
                "design": design, "K_train": " ".join(f"{K:g}" for K in DESIGNS[design]), "noise": noise,
                "h_median": f"{np.median([float(r['h']) for r in sel]):.3f}",
                "rational_support_rate": f"{np.mean([r['rational_support'] for r in sel]):.2f}",
                "rational_K_H_median": f"{np.median(kh):.4f}" if kh.size else "none",
                "rational_K_H_range": f"{kh.min():.4f}-{kh.max():.4f}" if kh.size else "none",
                "polynomial_K_H": " ".join(f"{v:.2f}" for v in pk) + f" ({len(sel) - len(pk)} none)"})
    return summary


def main() -> None:
    out = common.output_dir("rosenzweig_macarthur")
    rows = []
    for design in DESIGNS:
        for noise in NOISES:
            for seed in SEEDS:
                rational, h, poly = fit_models(design, noise, seed)
                rows.append({"design": design, "noise": noise, "seed": seed, "h": f"{h:.4f}",
                             "rational_support": bool(np.array_equal(rational.support, TRUE_SUPPORT)),
                             "rational_K_H": fmt(learned_hopf(rational)), "polynomial_terms": int(poly.support.sum()),
                             "polynomial_K_H": fmt(learned_hopf(poly))})
            print(f"{design}, noise {noise}: done", flush=True)
    common.write_csv(out / "runs.csv", rows)
    summary = summarize(rows)
    common.write_csv(out / "summary.csv", summary)

    rational, h, poly = fit_models(EXAMPLE["design"], EXAMPLE["noise"], EXAMPLE["seed"])
    models = {"true model": true_model(), "learned, rational library": rational,
              "learned, polynomial library": poly}
    branches = {label: branch(m) for label, m in models.items()}
    cycles = {}
    for label, m in models.items():
        try:
            cycles[label] = limit_cycle(m, m.equilibrium((1.0, 1.0), (1.0 / K_CYCLE,)), K_CYCLE)
        except (RuntimeError, np.linalg.LinAlgError):
            cycles[label] = None
    hopf_figure({k: None if c is None else c.orbit for k, c in cycles.items()}, branches, K_CYCLE,
                DESIGNS[EXAMPLE["design"]], out / "hopf.png", common.DOCS / "rosenzweig_macarthur_hopf.png")
    periods = {label: None if c is None else round(c.period, 4) for label, c in cycles.items()}
    common.write_json(out / "example.json", {
        **EXAMPLE, "K_train": list(DESIGNS[EXAMPLE["design"]]), "h_selected": round(h, 6),
        "K_H_true": MODEL.hopf_threshold(),
        "K_H": {label: None if b["K_H"] is None else round(b["K_H"], 6) for label, b in branches.items()},
        "period_at_K_cycle": periods, "K_cycle": K_CYCLE,
        "equations": {label: m.equations() for label, m in models.items()}})
    common.print_table(summary)
    for label, m in models.items():
        print(label, branches[label]["K_H"], periods[label], *m.equations(), sep="\n  ")


if __name__ == "__main__":
    main()
