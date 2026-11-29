# Numerical Methods for Engineering Computation – Stormwater Detention Basin

EOE358 individual practical examination (Set 1), Chanakya University, 2026–27
**Yashas G Hombal** · 24UG00341

## About the project

A detention basin stores stormwater during rain and releases it slowly through an outlet, so drains downstream don't flood. This project checks whether the basin stays within its safe water level during a 30-minute design shower. Each question in the exam covers one step of that check, using a different numerical method:

| Question | What it answers | Methods used |
|---|---|---|
| Q1 | What starting water depth gives the target storage? | Bisection, false position, secant, Newton, fixed-point iteration |
| Q2 | How fast does water leave through the outlet? | Newton and chord methods for a 2×2 nonlinear system |
| Q3 | Can the level transmitter be trusted? | Lagrange and Neville interpolation, least squares, leave-one-out cross-validation |
| Q4 | Does the water level stay below the limit during the storm? | Euler, 2nd-order Taylor, RK4, trapezoidal and Simpson's rules |
| Q5 | Can treatment handle the water over the next week? | ARMA, ARIMA, SARIMA forecasting against a seasonal-naive benchmark |

## Main results

- **Q1:** starting depth 1.1200 m, which is 10 mm under the 1.13 m limit.
- **Q2:** outlet model M(w) = 4.300 w^1.480. It passes the held-out check.
- **Q3:** the quadratic calibration passes. A 10 mV sensor offset would equal about 7 mm of depth.
- **Q4:** the basin ends the storm at 1.3412 m, **40 mm above** the 1.3012 m limit, and 112 mm above it if debris partly blocks the outlet.
- **Q5:** treatment demand is forecast to exceed capacity on Friday 27 November by about 1.9 m³.

**Conclusion:** the starting depth from Q1 passes the static limit but fails the storm test. Starting at about 1.02 m or lower would keep the basin within its limit.

## Repository contents

```
src/solve_eoe358_set1.py    main program: solves Q1–Q5, saves figures and logs
src/build_report.py         rebuilds the PDF report from the results (needs LaTeX)
src/report_template.tex     report template
record_1.csv                daily transfer data used in Q5
figures/                    the 8 graphs used in the report
logs/                       iteration logs, traces and all results (results.json)
EOE358_Set1_24UG00341_Yashas_G_Hombal.pdf    final report
EOE358_Set1_24UG00341_Annexure.zip           submission annexure
```

## How to run

You need Python 3.12 or later.

```bash
pip install -r requirements.txt
python src/solve_eoe358_set1.py
```

The program prints every result in the terminal (about 6 seconds), saves the graphs to `figures/`, and writes the logs to `logs/`. A copy of the terminal output is saved in `logs/run_output.txt`.

To rebuild the PDF report as well (needs pdflatex, e.g. MiKTeX or TeX Live):

```bash
python src/build_report.py
```

## Notes

All root finders, the Newton and chord solvers, the interpolation routines, the ODE solvers and the quadrature rules are written from scratch. Libraries are used only for linear solves and least squares (NumPy), time-series fitting (statsmodels), plotting (Matplotlib) and cross-checks (SciPy).
