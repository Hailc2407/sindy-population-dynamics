# Sparse identification of population and bioeconomic models

A NumPy implementation of SINDy (sparse identification of nonlinear dynamics), tested on predator–prey and open-access fishery models and on the Hudson's Bay lynx–hare pelt records.

## Question

Can sequentially thresholded least squares recover the equations of population and bioeconomic models from time series? How does recovery degrade with measurement noise and with the sampling interval? Do the learned models keep the properties that matter for the analysis of these models: equilibria, their stability and the Hopf threshold? And what does the method give on a real, short and noisy series, the 21 annual lynx and hare pelt counts of 1900–1920?

## Installation

Python 3.11 or later.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test,lint]"
```

The extra `test` installs pytest and `pysindy`, which is used only in one test to cross-check the STLSQ implementation of this package.

## Reproducing the results

Run the scripts from the repository root. Outputs are written to `results/`. The two README figures are also written to `docs/`.

| Result | Command | Output |
|---|---|---|
| 1. Lotka–Volterra: recovery against noise and sampling interval, figure 1 | `python experiments/lotka_volterra.py` | `results/lotka_volterra/` |
| 2. Open-access fishery: bionomic equilibrium and its stability | `python experiments/fishery.py` | `results/fishery/` |
| 3. Rosenzweig–MacArthur: Hopf threshold of the learned models, figure 2 | `python experiments/rosenzweig_macarthur.py` | `results/rosenzweig_macarthur/` |
| 4. Lynx–hare data (download and checksums) | `python experiments/lynx_hare_data.py` | `data/` |
| 4. Lynx–hare: SINDy and trajectory least squares | `python experiments/lynx_hare.py` | `results/lynx_hare/` |

All five scripts take about 6 minutes in total on an Apple M1. Most of that time goes to the smoothing splines in experiment 1 and the limit-cycle computations in experiment 3. `reference_results/` holds the numbers reported below, copied from `results/` of the tested run. `pytest` (about 15 s) checks the closed-form equilibria, Jacobians and the Hopf condition. It reruns selected cells of experiments 1–3 and all of experiment 4 and compares them with `reference_results/`. The lynx–hare test is skipped until `lynx_hare_data.py` has been run.

## Main results

### 1. Lotka–Volterra: noise and sampling

The true model is x' = x − 0.5xy, y' = 0.25xy − 0.75y, simulated from (6, 2) over 0 ≤ t ≤ 30, which is about four cycles of period 7.58. The library has all monomials of degree ≤ 2 in (x, y), 6 terms per equation, and the threshold is 0.1. Noise is Gaussian with a standard deviation equal to the stated percentage of each state's standard deviation. There are 10 noise realisations per cell. "Support" is the fraction of runs whose nonzero pattern equals the true one. "Error" is the median of ‖Ξ − Ξ*‖_F / ‖Ξ*‖_F.

| Δt | noise | finite difference: support / error | Savitzky–Golay: support / error | smoothing spline: support / error |
|---|---|---|---|---|
| 0.02 | 0 % | 1.0 / 9.0e-5 | 1.0 / 2.0e-4 | 1.0 / 7.7e-6 |
| 0.02 | 10 % | 0.3 / 1.0 | 1.0 / 6.6e-3 | 1.0 / 6.8e-3 |
| 0.02 | 20 % | 0.0 / 1.2 | 0.9 / 1.4e-2 | 0.9 / 1.3e-2 |
| 0.1 | 5 % | 1.0 / 9.4e-3 | 1.0 / 5.6e-3 | 1.0 / 7.4e-3 |
| 0.1 | 20 % | 0.3 / 0.32 | 0.4 / 0.13 | 0.4 / 0.25 |
| 0.5 | 0 % | 0.0 / 0.32 | 1.0 / 1.3e-2 | 1.0 / 2.7e-3 |
| 0.5 | 5 % | 0.3 / 0.35 | 0.8 / 9.6e-3 | 0.9 / 1.3e-2 |
| 1.0 | 0 % | 0.0 / 2.2 | 0.0 / 2.8 | 0.0 / 3.5 |

![Recovery heatmaps](docs/lotka_volterra_recovery.png)

*Figure 1. Top: fraction of runs with the correct support. Bottom: median relative coefficient error. Rows: sampling interval Δt. Columns: noise level.*

- Finite differences fail in two ways. With fine sampling the noise is amplified by 1/Δt: at Δt = 0.02 and 10 % noise only 3 of 10 supports are correct. With coarse sampling the truncation error dominates: at Δt = 0.5 no support is correct even without noise.
- Both smoothing methods recover the exact support in at least 9 of 10 runs up to 10 % noise for Δt ≤ 0.05.
- At Δt = 1, about 7.6 samples per cycle, every method fails.
- At 20 % noise every method fails for Δt ≥ 0.1.

### 2. Open-access fishery

The model is x' = r x (1 − x/K) − q E x, E' = η E (p q x − c), with r = 0.8, K = 1, q = 0.5, p = 2, c = 0.5 and η = 1.

- The bionomic equilibrium is x* = c/(pq) = 0.5, E* = (r/q)(1 − x*/K) = 0.8.
- The Jacobian there is [[−r x*/K, −q x*], [η p q E*, 0]], with eigenvalues −0.2 ± 0.4i (a stable focus).
- In general trace = −r x*/K < 0 and det = η p q² x* E* > 0, so this equilibrium is always locally asymptotically stable. There is no Hopf bifurcation in this model.

The training data are one trajectory from (0.95, 0.1), with Δt = 0.1 and 0 ≤ t ≤ 40. The library has monomials of degree ≤ 2 in (x, E), and the threshold is 0.1. The learned equilibrium is the Newton zero of the learned vector field, and its Jacobian is computed by complex-step differentiation; neither uses the true model. There are 20 noise realisations per row.

| noise | derivatives | support | equilibrium error (median) | eigenvalue error (median) | stable focus |
|---|---|---|---|---|---|
| 0 % | spline | 1.00 | 1.4e-6 | 2.0e-5 | 1.00 |
| 1 % | spline | 0.85 | 2.3e-4 | 2.1e-3 | 1.00 |
| 2 % | finite difference | 0.15 | 1.1e-3 | 2.7e-2 | 1.00 |
| 2 % | spline | 0.60 | 3.8e-4 | 4.5e-3 | 1.00 |
| 5 % | spline | 0.10 | 7.9e-4 | 1.4e-2 | 1.00 |
| 10 % | finite difference | 0.00 | 1.1e-2 | 0.16 | 0.75 |
| 10 % | spline | 0.00 | 1.7e-3 | 2.9e-2 | 1.00 |

Example at 2 % noise with spline derivatives:

```
learned:  x' = 0.7919 x - 0.7935 x^2 - 0.4944 x E      E' = -0.4989 E + 0.9983 x E
true:     x' = 0.8 x    - 0.8 x^2    - 0.5 x E         E' = -0.5 E    + 1.0 x E
learned bionomic equilibrium (0.49981, 0.79966), eigenvalues -0.1983 ± 0.3974i
```

This is a mixed result. The exact sparsity pattern is lost already at 2–5 % noise. Spurious terms enter in groups that nearly cancel near the equilibrium, typically 1, x, x² and E² together in the E' equation. Yet the learned equilibrium stays within 0.2 % of the true one and the stability type is always right with spline derivatives. The trajectory spends most of its time near the equilibrium, which pins down the zero of the vector field better than its global form.

Only r, r/K, q, ηc and ηpq can be identified from (x, E) data. The bionomic stock x* = c/(pq) = (ηc)/(ηpq) is identifiable; p, c and η separately are not.

### 3. Rosenzweig–MacArthur: the Hopf threshold

The model is x' = r x (1 − x/K) − a x y/(1 + h x), y' = b x y/(1 + h x) − d y, with r = a = h = 1, b = 0.5 and d = 0.25. The derivation, checked in `tests/test_models.py` for random parameter sets:

- The coexistence equilibrium is x* = d/(b − dh), y* = (r/a)(1 − x*/K)(1 + h x*).
- Because y' = y·(bx/(1 + hx) − d), the Jacobian there has J₂₂ = 0. Hence det J = a b x* y*/(1 + h x*)³ > 0 and

  trace J = r x* (hK − 1 − 2h x*) / (K (1 + h x*)).

- The trace vanishes at **K_H = 2x* + 1/h** (here x* = 1 and K_H = 3), with eigenvalues ±i√det J.
- The crossing is transversal: d(trace)/dK = r h x* / (K_H (1 + h x*)) > 0.
- Numerically the bifurcation is supercritical. There is no cycle at K_H − 0.2. Stable cycles exist at K_H + 0.1 and K_H + 0.2, and the squared amplitude doubles between them (tested to 15 %).

**Library and assumption.**
- The parameter k = 1/K is appended to the state with k' = 0 (Brunton et al. 2016, "bifurcation parameters"). The logistic term r x²/K is then the polynomial term k x².
- The rational library has 13 terms: the monomials of degree ≤ 2 in (x, y), the same terms times k, and the Holling term x y/(1 + h x).
- The half-saturation parameter h is not assumed known. It is scanned on a grid 0.2, 0.25, …, 3, refined by bounded Brent minimisation, and chosen by least residual.
- For comparison, a pure polynomial library has 20 terms: the monomials of degree ≤ 3 in (x, y) and the same terms times k.

**Data.**
- Four trajectories at each of two carrying capacities, each with 0 ≤ t ≤ 40 and Δt = 0.1, with spline derivatives and threshold 0.1.
- "Straddling" uses K = 2.5 and K = 4. "Below" uses K = 2 and K = 2.5, so all of its data converge to a stable equilibrium.
- The Hopf threshold of each learned model is found by continuing its equilibrium in K and locating the zero of the trace (Brent's method, det > 0 checked).
- There are 5 noise realisations per row.

| training K | noise | selected h (median) | correct support | learned K_H (median, range) | polynomial library: K_H of the 5 runs |
|---|---|---|---|---|---|
| 2.5, 4 | 0 % | 1.000 | 1.00 | 3.0003 | 4.21 (all 5) |
| 2.5, 4 | 1 % | 0.992 | 1.00 | 3.012 (3.009–3.018) | none in 5 |
| 2.5, 4 | 5 % | 0.978 | 1.00 | 3.032 (3.021–3.050) | 5.06, 3.96, 3.67, 4.60; 1 none |
| 2, 2.5 | 0 % | 1.000 | 1.00 | 3.0005 | none in 5 |
| 2, 2.5 | 1 % | 0.988 | 1.00 | 3.016 (3.007–3.026) | 3.47, 3.50; 3 none |
| 2, 2.5 | 2 % | 0.981 | 1.00 | 3.025 (3.012–3.045) | 4.44, 3.45, 3.63; 2 none |
| 2, 2.5 | 5 % | 0.962 | 1.00 | 3.053 (3.018–3.083) | 3.69, 3.45, 4.12; 2 none |

True value: K_H = 3. "None" means the trace of the learned model does not change sign for 1.5 ≤ K ≤ 8.

![Hopf threshold](docs/rosenzweig_macarthur_hopf.png)

*Figure 2. Models learned from the "below" design (K = 2 and 2.5, 2 % noise, first realisation). Left: limit cycles at K = 4, a value outside the training range; the polynomial model has a stable equilibrium there and no cycle. Right: prey equilibrium (solid when stable) and range of x on the limit cycle against K. Vertical lines mark K_H; grey bands mark the training values.*

- With the rational term, STLSQ finds the exact support in every run.
- The learned Hopf threshold is within 3 % of K_H = 3 up to 5 % noise. This holds even when all training data come from the stable side of the bifurcation.
- At K = 4 the learned cycle has period 26.92, against 27.11 for the true cycle.
- The selected h is biased low, 0.96–0.99 instead of 1. The smoothing spline flattens the peaks of the trajectories, and this bias moves K_H upwards. The bias grows with the noise level.
- The polynomial library fits the training data but does not reproduce the bifurcation. Its threshold is wrong by 15–70 % or absent, and its support is dense: 9 to 27 of the 40 coefficients are nonzero.

### 4. Hudson's Bay lynx and hare, 1900–1920

The data are hare (prey x) and lynx (predator y) in thousands of pelts, 21 annual values. The model is Lotka–Volterra x' = αx − βxy, y' = δxy − γy.

**SINDy:** least squares on the library {x, y, xy}, with the states and derivatives from a GCV smoothing spline (threshold 0). The trajectory is simulated from the smoothed first value.

**Trajectory least squares:** all 4 parameters and the 2 initial values are fitted to the counts by `scipy.optimize.least_squares`, starting from the SINDy estimate. Starting from the values reported by Howard (2009) gives the same optimum.

| | α | β | γ | δ | period of the fitted orbit (years) | RMS residual (thousands) |
|---|---|---|---|---|---|---|
| SINDy, spline derivatives | 0.570 | 0.0248 | 0.890 | 0.0244 | 10.00 | 8.11 |
| trajectory least squares | 0.481 | 0.0248 | 0.926 | 0.0275 | 10.40 | 3.76 |

The observed major peaks are hare 1903 and 1913, and lynx 1904 and 1915: a cycle of 10–11 years. Both fits reproduce it. The periods of the linearisation, 2π/√(αγ), are shorter: 8.8 and 9.4 years.

SINDy overshoots the peaks: its residual is twice that of the trajectory fit, which optimises exactly this criterion. With the full degree-2 library and threshold 0.02, sparse regression does not select Lotka–Volterra. It keeps constant terms and, for lynx, a linear x term (`results/lynx_hare/summary.json`).

**Limits:**
- There are only 21 points, about two cycles.
- Pelts are a proxy for abundance, affected by trapping effort and prices.
- Lotka–Volterra is a crude, structurally unstable model with a continuum of closed orbits.
- No uncertainty is quantified here; see Carpenter's Bayesian treatment of the same data.

## Reproducibility

- Tested with Python 3.13.1, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and pysindy 2.1.0 on macOS (Apple M1).
- Noise is drawn from `numpy.random.default_rng(seed)`, with seeds 0–9 in experiment 1 and 0–19 in experiment 2. In experiment 3 each trajectory gets `default_rng([seed, i])`, with seeds 0–4.
- The ODEs are integrated with DOP853 at rtol 1e-10 and atol 1e-12.
- The scripts and the tests set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and `BLIS_NUM_THREADS` to 1 before NumPy is imported.
- Rerunning gives identical files on the same machine. The tests compare the rounded values written by the scripts exactly; other BLAS/LAPACK builds may change the last digits.

## Data

The lynx–hare series is the file `knitr/lotka-volterra/hudson-bay-lynx-hare.csv` of the Stan `example-models` repository, at commit `d52cde56962939abfcc522e3b795e0b7de4813b9`. It is the file used in B. Carpenter's case study *Predator-Prey Population Dynamics: the Lotka-Volterra model in Stan* (https://mc-stan.org/learn-stan/case-studies/lotka-volterra-predator-prey.html). `experiments/lynx_hare_data.py` downloads it from

https://raw.githubusercontent.com/stan-dev/example-models/d52cde56962939abfcc522e3b795e0b7de4813b9/knitr/lotka-volterra/hudson-bay-lynx-hare.csv

and checks the checksums below. The data are not redistributed here. If the download fails with an SSL certificate error, set `SSL_CERT_FILE` to your system's CA bundle (for example `/etc/ssl/cert.pem` on macOS).

| File | SHA-256 |
|---|---|
| `data/raw/hudson-bay-lynx-hare.csv` (raw) | `66d3b24d30221a5654ab48cc461ea1d3f725f8f5719016f702cfb56610b4ee63` |
| `data/lynx_hare.csv` (processed: year, hare, lynx) | `51ab3a3912b247c09e12058593abbcf5cbe65f15dd9db7f7e0d5184d655500e4` |

**Provenance and licence.**
- The file states that the values were taken from P. Howard, *Modeling basics*, lecture notes for Math 442, Texas A&M University (2009).
- The case study traces them further to J. M. Mahaffy's lecture notes (San Diego State University) and to Purves, Sadava, Orians and Heller, *Life: The Science of Biology*.
- The series is usually attributed to Hudson's Bay Company records as compiled by D. A. MacLulich (1937) and reproduced in E. P. Odum, *Fundamentals of Ecology* (1953). I have not checked these 21 values against those sources.
- The Stan `example-models` repository licenses its content under BSD-3 unless stated otherwise, and the case study text is CC BY-NC 4.0. No licence is stated for the numbers themselves, which are historical counts.

## Methods

| Component | Function | Reference |
|---|---|---|
| SINDy, STLSQ | `sindy.stlsq`, `sindy.fit` | S. L. Brunton, J. L. Proctor, J. N. Kutz, PNAS 113(15), 3932–3937 (2016), [doi:10.1073/pnas.1517384113](https://doi.org/10.1073/pnas.1517384113) |
| Parameter as a state with zero derivative | `rosenzweig_macarthur.rational_library` | same paper |
| Savitzky–Golay derivative | `derivatives.savitzky_golay` (window 1 time unit, cubic) | A. Savitzky, M. J. E. Golay, Anal. Chem. 36(8), 1627–1639 (1964), [doi:10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047) |
| Smoothing spline with GCV | `derivatives.smoothing_spline` (`scipy.interpolate.make_smoothing_spline`) | P. Craven, G. Wahba, Numer. Math. 31, 377–403 (1979), [doi:10.1007/BF01404567](https://doi.org/10.1007/BF01404567) |
| Complex-step Jacobian | `SparseModel.jacobian` | W. Squire, G. Trapp, SIAM Rev. 40(1), 110–112 (1998), [doi:10.1137/S003614459631241X](https://doi.org/10.1137/S003614459631241X) |
| Lotka–Volterra | `lotka_volterra.py` | V. Volterra, Nature 118, 558–560 (1926), [doi:10.1038/118558a0](https://doi.org/10.1038/118558a0) |
| Open-access fishery | `fishery.py` | H. S. Gordon, J. Polit. Econ. 62(2), 124–142 (1954), [doi:10.1086/257497](https://doi.org/10.1086/257497); V. L. Smith, Am. Econ. Rev. 58(3), 409–431 (1968) (no DOI) |
| Rosenzweig–MacArthur, Holling type II | `rosenzweig_macarthur.py` | M. L. Rosenzweig, R. H. MacArthur, Am. Nat. 97, 209–223 (1963), [doi:10.1086/282272](https://doi.org/10.1086/282272); C. S. Holling, Can. Entomol. 91(7), 385–398 (1959), [doi:10.4039/Ent91385-7](https://doi.org/10.4039/Ent91385-7); M. L. Rosenzweig, Science 171, 385–387 (1971), [doi:10.1126/science.171.3969.385](https://doi.org/10.1126/science.171.3969.385) |
| ODE integration, least squares, splines | SciPy | P. Virtanen et al., Nat. Methods 17, 261–272 (2020), [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2) |
| Cross-check of STLSQ (test only) | `pysindy.STLSQ` | B. M. de Silva et al., J. Open Source Softw. 5(49), 2104 (2020), [doi:10.21105/joss.02104](https://doi.org/10.21105/joss.02104) |

**STLSQ.** Start from the least-squares solution of Θ Ξ = Ẋ. Then repeat until the support stops changing, at most 10 times: set coefficients with |Ξᵢⱼ| < λ to zero and refit each equation on the remaining columns. The threshold λ is in the units of the coefficients, so the models above are scaled to have states of order one.

## Layout

```
src/sindypop/
    library.py               candidate terms: polynomials, parameter products, Holling type II
    sindy.py                 STLSQ, SparseModel (vector field, complex-step Jacobian, Newton equilibria)
    derivatives.py           finite differences, Savitzky-Golay, smoothing spline, noise model
    dynamics.py              simulation, periodic orbits, equilibrium continuation, Hopf threshold
    models.py                coefficient matrix of a known model in a library
    lotka_volterra.py        experiment 1 model and trial
    fishery.py               experiment 2 model and identification
    rosenzweig_macarthur.py  experiment 3 model, libraries and identification
    lynx_hare.py             experiment 4 data and trajectory fit
    plotting.py              figure style
experiments/                 one script per experiment; common.py sets paths and threads
reference_results/           values reported above
docs/                        the two README figures
tests/
```

## License

MIT; see `LICENSE`.
