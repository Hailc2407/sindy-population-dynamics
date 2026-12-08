"""Figure style shared by all experiments."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "axes.linewidth": 0.8, "savefig.dpi": 200,
})

TRUE = {"color": "#37358c", "linestyle": "-", "linewidth": 2.0}
LEARNED = {"color": "#e68613", "linestyle": "--", "linewidth": 1.6}
ALTERNATIVE = {"color": "#1b9e77", "linestyle": "-.", "linewidth": 1.4}
DATA = {"color": "#555555", "marker": "o", "markersize": 3.5, "linestyle": "none"}


def grid(ax) -> None:
    ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.3)
    ax.set_axisbelow(True)


def save(fig, *paths: Path) -> None:
    for path in paths:
        fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _short_exp(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e")


def recovery_heatmaps(rate: dict[str, np.ndarray], error: dict[str, np.ndarray], dts, noises, *paths: Path) -> None:
    """Top row: fraction of runs with the correct support; bottom row: median relative coefficient error."""
    methods = list(rate)
    fig, axes = plt.subplots(2, len(methods), figsize=(3.3 * len(methods), 5.6), layout="constrained")
    xt, yt = [f"{100 * s:g}" for s in noises], [f"{d:g}" for d in dts]
    for col, m in enumerate(methods):
        for row, (values, cmap, vmin, vmax, fmt) in enumerate(
                ((rate[m], "Blues", 0, 1, "{:.1f}"), (np.log10(np.maximum(error[m], 1e-4)), "Oranges", -4, 0.5, None))):
            ax = axes[row, col]
            ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
            for i in range(len(dts)):
                for j in range(len(noises)):
                    text = fmt.format(rate[m][i, j]) if fmt else _short_exp(error[m][i, j])
                    dark = (values[i, j] - vmin) / (vmax - vmin) > 0.6
                    ax.text(j, i, text, ha="center", va="center", fontsize=7, color="white" if dark else "black")
            ax.set_xticks(range(len(noises)), xt)
            ax.set_yticks(range(len(dts)), yt)
            ax.set_xlabel("noise level (% of state s.d.)")
            if col == 0:
                ax.set_ylabel(r"sampling interval $\Delta t$")
            ax.set_title(f"{m}: " + ("correct support" if row == 0 else "coefficient error"))
        if col == len(methods) - 1:
            fig.colorbar(axes[0, col].images[0], ax=axes[0, :], shrink=0.8, label="fraction of runs")
            cb = fig.colorbar(axes[1, col].images[0], ax=axes[1, :], shrink=0.8)
            cb.set_label(r"$\log_{10}$ median $\|\Xi-\Xi^*\|_F/\|\Xi^*\|_F$")
    save(fig, *paths)


def phase_and_series(t, data, true, learned, true_eq, learned_eq, labels: tuple[str, str], *paths: Path) -> None:
    """Phase plane (left) and time series (right) of noisy data, the true and the learned trajectory."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    ax.plot(data[:, 0], data[:, 1], **{**DATA, "markersize": 1.5, "alpha": 0.5}, label="noisy data")
    ax.plot(true[:, 0], true[:, 1], **TRUE, label="true model")
    ax.plot(learned[:, 0], learned[:, 1], **LEARNED, label="learned model")
    ax.plot(*true_eq, "*", color=TRUE["color"], markersize=12, label="true equilibrium")
    ax.plot(*learned_eq, "x", color=LEARNED["color"], markersize=9, mew=2, label="learned equilibrium")
    ax.set(xlabel=labels[0], ylabel=labels[1])
    ax.legend(frameon=False, loc="best")
    for k, name in enumerate(labels):
        shade = 1.0 if k == 0 else 0.55
        bx.plot(t, data[:, k], **{**DATA, "markersize": 1.2, "alpha": 0.4 * shade})
        bx.plot(t, true[:, k], **{**TRUE, "alpha": shade}, label=f"{name}, true")
        bx.plot(t, learned[:, k], **{**LEARNED, "alpha": shade}, label=f"{name}, learned")
    bx.set(xlabel="time $t$")
    bx.legend(frameon=False, ncol=2)
    for a in (ax, bx):
        grid(a)
    save(fig, *paths)


def hopf_figure(cycles: dict, branches: dict, K_cycle: float, K_train, *paths: Path) -> None:
    """Left: limit cycles at K = K_cycle. Right: prey equilibrium and range of x on the cycle against K.

    ``cycles[label]`` is an (n, 2) orbit or None; ``branches[label]`` has arrays K, x_eq, stable,
    x_min, x_max (NaN where there is no cycle) and the scalar K_H (None if absent). The training
    values ``K_train`` are marked with grey bands.
    """
    styles = dict(zip(cycles, (TRUE, LEARNED, ALTERNATIVE)))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    missing = []
    for label, orbit in cycles.items():
        if orbit is not None:
            ax.plot(orbit[:, 0], orbit[:, 1], **styles[label], label=label)
        else:
            missing.append(label)
    if missing:
        ax.text(0.5, 0.45, "\n".join(f"{m}:\nno cycle (stable equilibrium)" for m in missing), transform=ax.transAxes,
                fontsize=9, ha="center", va="center", color=ALTERNATIVE["color"])
    ax.set(xlabel="prey $x$", ylabel="predator $y$", title=f"limit cycle at $K = {K_cycle:g}$")
    ax.legend(frameon=False, loc="upper right")
    for label, b in branches.items():
        st = styles[label]
        K, x_eq, stable = b["K"], b["x_eq"], b["stable"]
        bx.plot(K, np.where(stable, x_eq, np.nan), color=st["color"], linewidth=st["linewidth"])
        bx.plot(K, np.where(stable, np.nan, x_eq), color=st["color"], linewidth=0.8, linestyle=":")
        bx.plot(K, b["x_max"], **st, label=label)
        bx.plot(K, b["x_min"], **st)
        if b["K_H"] is not None:
            bx.axvline(b["K_H"], color=st["color"], linewidth=0.8, linestyle=st["linestyle"], alpha=0.7)
    for K in K_train:
        bx.axvspan(K - 0.03, K + 0.03, color="0.85", zorder=0)
    bx.text(np.mean(K_train), 0.97, "training $K$", transform=bx.get_xaxis_transform(), ha="center", va="top",
            fontsize=8, color="0.4")
    bx.set(xlabel="carrying capacity $K$", ylabel="prey $x$",
           title="equilibrium (solid: stable, dotted: unstable) and cycle range")
    bx.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    for a in (ax, bx):
        grid(a)
    save(fig, *paths)


def pelt_figure(year, data, fits: dict, *paths: Path) -> None:
    """Hare (left) and lynx (right) pelts with fitted trajectories ``fits[label] = (t_fine, Z)``."""
    styles = dict(zip(fits, (LEARNED, ALTERNATIVE)))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), layout="constrained", sharey=True)
    for k, (ax, name) in enumerate(zip(axes, ("hare", "lynx"))):
        ax.plot(year, data[:, k], **DATA, label="pelts")
        for label, (t, Z) in fits.items():
            ax.plot(t, Z[:, k], **styles[label], label=label)
        ax.set(xlabel="year", title=name)
        grid(ax)
    axes[0].set_ylabel("thousands of pelts")
    axes[1].legend(frameon=False, loc="upper center")
    save(fig, *paths)
