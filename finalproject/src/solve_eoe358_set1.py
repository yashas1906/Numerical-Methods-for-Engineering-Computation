#!/usr/bin/env python3
"""
EOE358 Numerical Methods for Engineering Computation
Individual practical examination, Set 1 - Stormwater detention basin

Student      : Yashas G Hombal
Registration : 24UG00341   (suffix ends in 1 -> Set 1, penultimate digit j = 4)

Run from the project root:
    python src/solve_eoe358_set1.py

Outputs
    figures/  fig1..fig8 PNG files (300 dpi)
    logs/     iteration logs, diagnostics, plotted values (CSV / TXT / JSON)
    logs/results.json  every number quoted in the report (full precision)

All root finders, Newton/chord solvers, Lagrange/Neville interpolation,
ODE steppers and quadrature rules are implemented below from scratch.
Library routines are used only for: linear solves (numpy.linalg.solve),
least-squares fits (numpy.linalg.lstsq), time-series estimation
(statsmodels), plotting (matplotlib) and independent checks (scipy).
"""

import csv
import json
import math
import os
import platform
import sys
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Paths and global settings
# ----------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
LOG = os.path.join(ROOT, "logs")
os.makedirs(FIG, exist_ok=True)
os.makedirs(LOG, exist_ok=True)
np.set_printoptions(legacy="1.25", precision=12)   # print np.float64 as plain numbers


class _Tee:
    """Mirror stdout into logs/run_output.txt so the run output is archived."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s)

    def flush(self):
        self.o.flush(); self.f.flush()


sys.stdout = _Tee(os.path.join(LOG, "run_output.txt"))


def find_data_file():
    """Locate the Q5 record (clean name first, then the downloaded name)."""
    for name in ("record_1.csv", "record_1(in).csv"):
        for folder in (ROOT, os.path.join(ROOT, "data")):
            p = os.path.join(folder, name)
            if os.path.exists(p):
                return p
    raise FileNotFoundError("record_1.csv not found in project root or data/")


REG_NO = "24UG00341"
J = int(REG_NO[-2])          # penultimate numeric digit of the suffix -> 4
SET_NO = int(REG_NO[-1])     # last digit -> Set 1

# Colour palette (validated categorical order: blue, orange, aqua, yellow, magenta)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK = "#191919"
INK2 = "#666666"
REF = "#191919"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.6, "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
})

R = {"meta": {"student": "Yashas G Hombal", "reg_no": REG_NO, "set": SET_NO, "j": J}}


def save_csv(name, header, rows):
    with open(os.path.join(LOG, name), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([repr(float(x)) if isinstance(x, (float, np.floating)) else x for x in r])


def banner(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


# ============================================================================
# Q1  Select the operating point
# ============================================================================
banner("Q1  OPERATING POINT")
L_BASIN = 35.0
D = 218.2656 * (1.0 + 0.002 * (J - 4))
A_BR, B_BR = 0.5, 1.7
Z_LIMIT = 1.13
TOL1, MAX1 = 1e-8, 150
print(f"Registration {REG_NO}: Set {SET_NO}, j = {J}")
print(f"Q1 target D = 218.2656[1 + 0.002(j - 4)] = {D!r} m^3")


def Yvol(z):
    return L_BASIN * (4.0 * z + 1.4 * z * z)


def f1(z):
    return (Yvol(z) - D) / D


def df1(z):
    return L_BASIN * (4.0 + 2.8 * z) / D


zm = 0.5 * (A_BR + B_BR)
print(f"f(0.5) = {f1(A_BR)!r}, f(1.7) = {f1(B_BR)!r}, product = {f1(A_BR)*f1(B_BR)!r} (<0: sign change)")


def bisection(f, a, b, tol, nmax):
    fa = f(a)
    trace = []
    c = a
    for k in range(1, nmax + 1):
        c = 0.5 * (a + b)
        fc = f(c)
        trace.append((k, a, b, c, fc))
        if abs(fc) <= tol:
            break
        if fa * fc < 0:
            b = c
        else:
            a, fa = c, fc
    return c, trace


def false_position(f, a, b, tol, nmax):
    fa, fb = f(a), f(b)
    trace = []
    c = a
    for k in range(1, nmax + 1):
        c = b - fb * (b - a) / (fb - fa)
        fc = f(c)
        trace.append((k, a, b, c, fc))
        if abs(fc) <= tol:
            break
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return c, trace


def secant(f, x0, x1, tol, nmax):
    f0, f1v = f(x0), f(x1)
    trace = []
    x2 = x1
    for k in range(1, nmax + 1):
        x2 = x1 - f1v * (x1 - x0) / (f1v - f0)
        f2 = f(x2)
        trace.append((k, x0, x1, x2, f2))
        if abs(f2) <= tol:
            break
        x0, f0, x1, f1v = x1, f1v, x2, f2
    return x2, trace


def newton(f, df, x0, tol, nmax):
    x = x0
    trace = []
    for k in range(1, nmax + 1):
        fx, dfx = f(x), df(x)
        xn = x - fx / dfx
        fn = f(xn)
        trace.append((k, x, fx, dfx, xn, fn))
        x = xn
        if abs(fn) <= tol:
            break
    return x, trace


def fixed_point(f, x0, slope, tol, nmax):
    """g(z) = z - f(z)/f'(z_m): chord iteration with frozen slope."""
    x = x0
    trace = []
    for k in range(1, nmax + 1):
        xn = x - f(x) / slope
        fn = f(xn)
        trace.append((k, x, xn, fn))
        x = xn
        if abs(fn) <= tol:
            break
    return x, trace


roots = {}
traces = {}
r, t = bisection(f1, A_BR, B_BR, TOL1, MAX1); roots["Bisection"] = r; traces["Bisection"] = t
r, t = false_position(f1, A_BR, B_BR, TOL1, MAX1); roots["False position"] = r; traces["False position"] = t
r, t = secant(f1, A_BR, B_BR, TOL1, MAX1); roots["Secant"] = r; traces["Secant"] = t
r, t = newton(f1, df1, zm, TOL1, MAX1); roots["Newton"] = r; traces["Newton"] = t
SLOPE_M = df1(zm)
r, t = fixed_point(f1, zm, SLOPE_M, TOL1, MAX1); roots["Fixed point"] = r; traces["Fixed point"] = t

# residual history |f| per update for every method
hist = {}
for m, tr in traces.items():
    hist[m] = [abs(row[-1]) for row in tr]

# exact root of the quadratic for verification (closed form)
z_exact = (-4.0 + math.sqrt(16.0 + 4 * 1.4 * D / L_BASIN)) / (2 * 1.4)

print(f"\n{'Method':16s}{'root z (m)':>22s}{'|f(z)|':>14s}{'updates':>9s}{'|z - z_exact|':>16s}")
q1_table = []
for m in roots:
    z = roots[m]
    print(f"{m:16s}{z:22.15f}{abs(f1(z)):14.3e}{len(traces[m]):9d}{abs(z - z_exact):16.3e}")
    q1_table.append({"method": m, "root": z, "abs_f": abs(f1(z)), "updates": len(traces[m]),
                     "err_exact": abs(z - z_exact)})

# Operating point: Newton (quadratic, smallest residual); all methods agree to 1e-8 tolerance.
Z_STAR = roots["Newton"]
margin_q1 = Z_LIMIT - Z_STAR
print(f"\nz* = {Z_STAR!r} m (Newton);  closed-form root = {z_exact!r}")
print(f"Signed margin (upper limit 1.13 m) = 1.13 - z* = {margin_q1!r} m -> "
      f"{'MET' if margin_q1 >= 0 else 'NOT MET'}")

# Hand-check of the first Newton update from z_m = 1.1
Yzm = Yvol(zm)
hand = {
    "zm": zm, "Y_zm": Yzm, "f_zm": f1(zm), "fp_zm": df1(zm),
    "z1": zm - f1(zm) / df1(zm),
    "z1_simplified": zm + (D - Yzm) / (L_BASIN * (4 + 2.8 * zm)),
}
print("Hand Newton update: Y(1.1) = 35(4.4 + 1.694) = {:.6f}; f = {:.10f}; f' = {:.10f}; z1 = {:.12f}"
      .format(Yzm, hand["f_zm"], hand["fp_zm"], hand["z1"]))

# chord-iteration contraction factor |g'(z*)| = |1 - f'(z*)/f'(z_m)|
gprime = abs(1 - df1(Z_STAR) / SLOPE_M)
# false-position asymptotic ratio (fixed endpoint 1.7)
fp_ratios = [hist["False position"][k + 1] / hist["False position"][k] for k in range(len(hist["False position"]) - 1)]

# first point of divergence between paired methods
def first_diff(xa, xb):
    for k, (p, q) in enumerate(zip(xa, xb)):
        if abs(p - q) > 1e-15 * max(1, abs(p)):
            return k + 1
    return None

fp_iter = [row[3] for row in traces["False position"]]
sec_iter = [row[3] for row in traces["Secant"]]
nw_iter = [row[4] for row in traces["Newton"]]
fx_iter = [row[2] for row in traces["Fixed point"]]
div_fp_sec = first_diff(fp_iter, sec_iter)
div_nw_fx = first_diff(nw_iter, fx_iter)
print(f"False position and secant share update 1 (z = {fp_iter[0]:.12f}); they differ from update {div_fp_sec}.")
print(f"Newton and fixed point share update 1 (z = {nw_iter[0]:.12f}); they differ from update {div_nw_fx}.")
print(f"Chord contraction |g'(z*)| = {gprime:.6e}; false-position late ratio = {fp_ratios[-1]:.6f}")

R["q1"] = {
    "D": D, "j": J, "bracket": [A_BR, B_BR], "zm": zm, "f_a": f1(A_BR), "f_b": f1(B_BR),
    "fp_a": df1(A_BR), "fp_b": df1(B_BR), "fp_zm": SLOPE_M,
    "table": q1_table, "z_star": Z_STAR, "z_exact": z_exact, "limit": Z_LIMIT,
    "margin": margin_q1, "hand": hand, "gprime": gprime, "fp_ratio_last": fp_ratios[-1],
    "fp_ratio_first": fp_ratios[0],
    "div_fp_sec": div_fp_sec, "div_nw_fx": div_nw_fx,
    "fp_iter": fp_iter[:4], "sec_iter": sec_iter[:4], "nw_iter": nw_iter, "fx_iter": fx_iter,
    "hist": hist,
}

# logs
with open(os.path.join(LOG, "q1_iteration_log.txt"), "w") as fh:
    fh.write(f"Q1 iteration log  j={J}  D={D!r} m^3  bracket [0.5,1.7]  tol |f|<=1e-8, max 150\n")
    fh.write(f"f(z)=[35(4z+1.4z^2)-D]/D ; f'(z)=35(4+2.8z)/D\n\n")
    for m in ("Bisection", "False position", "Secant"):
        fh.write(f"--- {m} ---\n{'k':>4s} {'a / z_(k-2)':>20s} {'b / z_(k-1)':>20s} {'z_k':>20s} {'f(z_k)':>14s}\n")
        for k, a, b, c, fc in traces[m]:
            fh.write(f"{k:4d} {a:20.15f} {b:20.15f} {c:20.15f} {fc:14.6e}\n")
        fh.write("\n")
    fh.write(f"--- Newton (z0 = {zm}) ---\n{'k':>4s} {'z_(k-1)':>20s} {'f':>14s} {'f_prime':>14s} {'z_k':>20s} {'f(z_k)':>14s}\n")
    for k, x, fx, dfx, xn, fn in traces["Newton"]:
        fh.write(f"{k:4d} {x:20.15f} {fx:14.6e} {dfx:14.10f} {xn:20.15f} {fn:14.6e}\n")
    fh.write(f"\n--- Fixed point g(z)=z-f(z)/f'(zm), f'(zm)={SLOPE_M!r} ---\n{'k':>4s} {'z_(k-1)':>20s} {'z_k':>20s} {'f(z_k)':>14s}\n")
    for k, x, xn, fn in traces["Fixed point"]:
        fh.write(f"{k:4d} {x:20.15f} {xn:20.15f} {fn:14.6e}\n")
for m, tr in traces.items():
    save_csv(f"q1_trace_{m.replace(' ', '_').lower()}.csv",
             ["k", "z_k", "f_z_k"], [(row[0], row[-2] if m in ("Newton", "Fixed point") else row[3], row[-1]) for row in tr])

# Figure 1: basin curve + residual derivative
zz = np.linspace(A_BR, B_BR, 241)
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
ax[0].plot(zz, Yvol(zz), color=C[0], label="Stored volume Y(z)")
ax[0].axhline(D, color=C[1], ls="--", lw=1.4, label=f"Target D = {D:.4f} m$^3$")
ax[0].axvline(Z_LIMIT, color=INK2, ls=":", lw=1.2, label="Permitted depth 1.13 m")
ax[0].plot([Z_STAR], [Yvol(Z_STAR)], "o", ms=7, color=C[0], mec="white", mew=1.5)
ax[0].annotate(f"z* = {Z_STAR:.6f} m", (Z_STAR, Yvol(Z_STAR)), xytext=(0.55, 300),
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8), color=INK, fontsize=9)
ax[0].set_xlabel("Water depth z (m)"); ax[0].set_ylabel("Volume (m$^3$)")
ax[0].set_title("(a) Storage curve and target"); ax[0].legend(loc="upper left", fontsize=8)
ax[0].set_ylim(0, 470)
ax2 = ax[1]
ax2.plot(zz, f1(zz), color=C[0], label="f(z) = (Y - D)/D")
ax2.plot(zz, df1(zz), color=C[2], ls="--", label="f'(z) = 35(4 + 2.8z)/D")
ax2.axhline(0, color=INK2, lw=0.8)
ax2.plot([A_BR, B_BR], [f1(A_BR), f1(B_BR)], "s", ms=6, color=C[1], label="Bracket ends (sign change)")
ax2.set_xlabel("Water depth z (m)"); ax2.set_ylabel("Dimensionless")
ax2.set_title("(b) Residual and its derivative"); ax2.legend(loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_q1_basin_curve.png")); plt.close(fig)
save_csv("q1_plot_values_curve.csv", ["z", "Y", "f", "fprime"],
         [(z, Yvol(z), f1(z), df1(z)) for z in zz[::10]])

# Figure 2: convergence
fig, ax = plt.subplots(figsize=(7.4, 3.9))
mk = ["o", "s", "^", "D", "v"]
for i, (m, h) in enumerate(hist.items()):
    ax.semilogy(range(1, len(h) + 1), np.maximum(h, 1e-18), marker=mk[i], ms=4.5 if m != "Bisection" else 3,
                color=C[i], lw=1.4, label=f"{m} ({len(h)} updates)")
ax.axhline(TOL1, color=INK2, ls=":", lw=1.0)
ax.text(29.5, TOL1 * 2.0, "tolerance 10$^{-8}$", color=INK2, fontsize=8, ha="right")
ax.set_xlabel("Update k"); ax.set_ylabel("|f(z_k)|  (log scale)")
ax.set_title("Q1 residual magnitude by update")
ax.legend(fontsize=8, loc="upper right")
ax.set_xlim(0, 31)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_q1_convergence.png")); plt.close(fig)

# ============================================================================
# Q2  Commission the two-parameter model  M(w) = a w^b
# ============================================================================
banner("Q2  TWO-PARAMETER OUTLET MODEL")
W = np.array([0.7, 1.55])
Yobs = np.array([2.536376, 8.225444])
W_CHK, Y_CHK = 1.15, 5.241319
P0 = np.array([4.128, 1.5466])
TOL2, MAX2 = 1e-8, 100


def F2(p, y=Yobs):
    a, b = p
    return (a * W ** b - y) / y


def J2(p, y=Yobs):
    a, b = p
    return np.column_stack([W ** b / y, a * W ** b * np.log(W) / y])


def solve_newton2(p0, y, frozen):
    p = p0.copy()
    J0 = J2(p0, y)
    hist_ = []
    Fp = F2(p, y)
    hist_.append((0, p[0], p[1], Fp[0], Fp[1], np.max(np.abs(Fp)), np.nan, np.nan))
    for k in range(1, MAX2 + 1):
        Jk = J0 if frozen else J2(p, y)
        delta = np.linalg.solve(Jk, -Fp)
        p = p + delta
        Fp = F2(p, y)
        hist_.append((k, p[0], p[1], Fp[0], Fp[1], np.max(np.abs(Fp)), delta[0], delta[1]))
        if np.max(np.abs(Fp)) <= TOL2:
            break
    return p, hist_


p_chord, h_chord = solve_newton2(P0, Yobs, frozen=True)
p_newt, h_newt = solve_newton2(P0, Yobs, frozen=False)
A_FIT, B_FIT = p_newt
b_closed = math.log(Yobs[1] / Yobs[0]) / math.log(W[1] / W[0])
a_closed = Yobs[0] / W[0] ** b_closed
print(f"Start (a,b) = {tuple(P0)};  F(p0) = {F2(P0)}")
print(f"J(p0) =\n{J2(P0)}")
print(f"Chord  : a = {p_chord[0]!r}, b = {p_chord[1]!r}, updates = {len(h_chord)-1}")
print(f"Newton : a = {p_newt[0]!r}, b = {p_newt[1]!r}, updates = {len(h_newt)-1}")
print(f"Closed form (two-point log fit): a = {a_closed!r}, b = {b_closed!r}")
print(f"First corrections  chord {h_chord[1][6:8]}  newton {h_newt[1][6:8]}")

# perturbed refit (+1 % on second identification reading)
Ypert = Yobs.copy(); Ypert[1] *= 1.01
p_pert, h_pert = solve_newton2(P0, Ypert, frozen=False)
rel_a = (p_pert[0] - A_FIT) / A_FIT
rel_b = (p_pert[1] - B_FIT) / B_FIT
print(f"Perturbed y2 = {Ypert[1]!r}: a = {p_pert[0]!r} ({100*rel_a:+.5f} %), b = {p_pert[1]!r} ({100*rel_b:+.5f} %)")

M_chk = A_FIT * W_CHK ** B_FIT
margin_q2 = 0.065 - abs(M_chk - Y_CHK)
print(f"Held-out M(1.15) = {M_chk!r} m^3/min, measured 5.241319, error = {M_chk - Y_CHK:+.6f}")
print(f"Signed margin 0.065 - |M - y| = {margin_q2!r} m^3/min -> {'ACCEPT' if margin_q2 >= 0 else 'REJECT'}")

# convergence ratio diagnostics for chord method
chord_res = [h[5] for h in h_chord]
chord_ratio = [chord_res[k + 1] / chord_res[k] for k in range(len(chord_res) - 1) if chord_res[k] > 0]

R["q2"] = {
    "p0": P0.tolist(), "F0": F2(P0).tolist(), "J0": J2(P0).tolist(),
    "J_final": J2(p_newt).tolist(),
    "chord": {"a": p_chord[0], "b": p_chord[1], "updates": len(h_chord) - 1,
              "hist": [list(map(float, h)) for h in h_chord]},
    "newton": {"a": A_FIT, "b": B_FIT, "updates": len(h_newt) - 1,
               "hist": [list(map(float, h)) for h in h_newt]},
    "closed": {"a": a_closed, "b": b_closed},
    "chord_ratio": chord_ratio,
    "pert": {"y2": Ypert[1], "a": p_pert[0], "b": p_pert[1], "rel_a": rel_a, "rel_b": rel_b,
             "updates": len(h_pert) - 1, "hist": [list(map(float, h)) for h in h_pert]},
    "M_chk": M_chk, "err_chk": M_chk - Y_CHK, "margin": margin_q2,
}

with open(os.path.join(LOG, "q2_iteration_log.txt"), "w") as fh:
    fh.write("Q2 iteration log  M(w)=a w^b,  F_i=(a w_i^b - y_i)/y_i,  start (4.128, 1.5466), tol ||F||inf<=1e-8\n")
    fh.write("J = [[w1^b/y1, a w1^b ln w1 / y1], [w2^b/y2, a w2^b ln w2 / y2]]\n\n")
    for name, hh in (("Chord / fixed Jacobian J(p0)", h_chord), ("Newton (current Jacobian)", h_newt),
                     ("Newton, perturbed y2*1.01", h_pert)):
        fh.write(f"--- {name} ---\n{'k':>3s} {'a':>20s} {'b':>20s} {'F1':>13s} {'F2':>13s} {'||F||inf':>12s} {'da':>13s} {'db':>13s}\n")
        for k, a, b, Fa, Fb, nF, da, db in hh:
            fh.write(f"{int(k):3d} {a:20.15f} {b:20.15f} {Fa:13.5e} {Fb:13.5e} {nF:12.4e} {da:13.5e} {db:13.5e}\n")
        fh.write("\n")
for name, hh in (("chord", h_chord), ("newton", h_newt), ("newton_perturbed", h_pert)):
    save_csv(f"q2_trace_{name}.csv", ["k", "a", "b", "F1", "F2", "Finf", "da", "db"], hh)

# Figure 3
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
ax[0].semilogy([h[0] for h in h_chord], [max(h[5], 1e-18) for h in h_chord], "o-", color=C[1], ms=5,
               label=f"Fixed-Jacobian (chord), {len(h_chord)-1} updates")
ax[0].semilogy([h[0] for h in h_newt], [max(h[5], 1e-18) for h in h_newt], "s-", color=C[0], ms=5,
               label=f"Newton, {len(h_newt)-1} updates")
ax[0].axhline(TOL2, color=INK2, ls=":", lw=1)
ax[0].text(0.05, TOL2 * 2.2, "tolerance 10$^{-8}$", color=INK2, fontsize=8)
ax[0].set_xlabel("Update k"); ax[0].set_ylabel(r"$\|F\|_\infty$ (log scale)")
ax[0].set_title("(a) Residual histories"); ax[0].legend(fontsize=8, loc="upper right")
ww = np.linspace(0.6, 1.65, 200)
ax[1].plot(ww, A_FIT * ww ** B_FIT, color=C[0], label=f"M(w) = {A_FIT:.5f} w^{B_FIT:.5f}")
ax[1].plot(W, Yobs, "o", color=C[0], ms=7, mec="white", mew=1.5, label="Identification readings")
ax[1].plot([W_CHK], [Y_CHK], "D", color=C[1], ms=7, mec="white", mew=1.5, label="Independent check (1.15 m)")
ax[1].set_xlabel("Head w (m)"); ax[1].set_ylabel("Discharge (m$^3$/min)")
ax[1].set_title("(b) Fitted rating curve"); ax[1].legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_q2_residuals.png")); plt.close(fig)


def Mout(s):
    return A_FIT * s ** B_FIT


# ============================================================================
# Q3  Verify the basin level transmitter
# ============================================================================
banner("Q3  LEVEL TRANSMITTER")
U_STAR = (Z_STAR - 0.5) / (1.7 - 0.5)
print(f"u* = (z* - 0.5)/1.2 = {U_STAR!r}")


def Vn(u):
    return 0.42 + 2.8 * np.log(1.0 + 0.85 * u)


def Vn3(u):
    return 2.0 * 2.8 * 0.85 ** 3 / (1.0 + 0.85 * u) ** 3


nodes = np.array([0.25, 0.50, 0.75])
vals = Vn(nodes)


def lagrange(x, xs, ys):
    tot = 0.0
    basis = []
    for i in range(len(xs)):
        Li = 1.0
        for k in range(len(xs)):
            if k != i:
                Li *= (x - xs[k]) / (xs[i] - xs[k])
        basis.append(Li)
        tot += ys[i] * Li
    return tot, basis


def neville(x, xs, ys):
    n = len(xs)
    Q = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Q[i][0] = ys[i]
    for jj in range(1, n):
        for i in range(jj, n):
            Q[i][jj] = ((x - xs[i - jj]) * Q[i][jj - 1] - (x - xs[i]) * Q[i - 1][jj - 1]) / (xs[i] - xs[i - jj])
    return Q[n - 1][n - 1], Q


P_lag, Lbasis = lagrange(U_STAR, nodes, vals)
P_nev, Qtab = neville(U_STAR, nodes, vals)
V_true = float(Vn(U_STAR))
M3 = Vn3(0.25)       # |V'''| decreasing on [0.25, 0.75] -> max at left end
wprod = abs((U_STAR - 0.25) * (U_STAR - 0.5) * (U_STAR - 0.75))
B_rem = M3 / 6.0 * wprod
act_err = abs(V_true - P_lag)
print(f"Nominal nodes V = {vals.tolist()}")
print(f"Lagrange P2(u*) = {P_lag!r}; Neville = {P_nev!r}; diff = {P_lag - P_nev:.3e}")
print(f"Vn(u*) = {V_true!r}; actual |error| = {act_err:.6e}; M3 = {M3!r}; bound B = {B_rem:.6e}")

# Field calibration
U5 = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
V5 = np.array([0.4221, 0.9422, 1.4075, 1.7909, 2.1618])
U_CHK, V_CHK = 0.64, 1.6213


def lsq(u, v, deg):
    A = np.vander(u, deg + 1, increasing=True)          # columns 1, u, u^2
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return coef


def peval(coef, u):
    return sum(c * u ** k for k, c in enumerate(coef))


fits, loo = {}, {}
for deg in (1, 2):
    coef = lsq(U5, V5, deg)
    res = V5 - peval(coef, U5)
    errs, coefs_loo = [], []
    for i in range(5):
        mask = np.arange(5) != i
        ci = lsq(U5[mask], V5[mask], deg)
        pred = peval(ci, U5[i])
        errs.append(pred - V5[i])
        coefs_loo.append((ci.tolist(), pred))
    errs = np.array(errs)
    fits[deg] = {"coef": coef.tolist(), "resid": res.tolist(),
                 "rmse_fit": float(np.sqrt(np.mean(res ** 2)))}
    loo[deg] = {"err": errs.tolist(), "rmse": float(np.sqrt(np.mean(errs ** 2))), "coefs": coefs_loo}
    print(f"deg {deg}: coef (c0,c1,..) = {coef}, LOO errors = {errs}, LOO RMSE = {loo[deg]['rmse']:.6f} V")

WIN = 1 if loo[1]["rmse"] < loo[2]["rmse"] else 2
cw = np.array(fits[WIN]["coef"])
dcw = np.array([k * cw[k] for k in range(1, len(cw))])
V_ustar = float(peval(cw, U_STAR))
V_chkfit = float(peval(cw, U_CHK))
margin_q3 = 0.018 - abs(V_chkfit - V_CHK)
slope_ustar = float(peval(dcw, U_STAR))
dz_offset = (1.7 - 0.5) * 0.010 / abs(slope_ustar)
worst_pt = int(np.argmax(np.abs(loo[WIN]["err"])))
sq = np.array(loo[WIN]["err"]) ** 2
share_worst = sq[worst_pt] / sq.sum()
print(f"Winning degree = {WIN}; V_fit(u*) = {V_ustar!r}; V_fit(0.64) = {V_chkfit!r}")
print(f"Check margin 0.018 - |V_fit(0.64) - 1.6213| = {margin_q3!r} V -> {'RETAIN' if margin_q3 >= 0 else 'RECALIBRATE'}")
print(f"V'_fit(u*) = {slope_ustar!r} V per unit u; |dz| for +0.010 V = {dz_offset!r} m "
      f"vs Q1 margin {margin_q1!r} m (ratio {dz_offset/margin_q1:.3f})")
print(f"Largest LOO contributor: u = {U5[worst_pt]} ({100*share_worst:.1f} % of squared LOO error)")

# nominal-law comparison of the bench data (for discussion)
dev_nom = V5 - Vn(U5)

R["q3"] = {
    "u_star": U_STAR, "nodes": nodes.tolist(), "vals": vals.tolist(), "P_lag": P_lag,
    "L_basis": Lbasis, "P_nev": P_nev, "Q": Qtab, "diff": P_lag - P_nev, "V_true": V_true,
    "M3": M3, "wprod": wprod, "B": B_rem, "act_err": act_err, "ratio_B_act": B_rem / act_err,
    "fits": fits, "loo": loo, "win": WIN, "V_ustar": V_ustar, "V_chkfit": V_chkfit,
    "err_chk": V_chkfit - V_CHK, "margin": margin_q3, "slope": slope_ustar, "dz": dz_offset,
    "dz_over_margin": dz_offset / margin_q1, "worst_u": float(U5[worst_pt]),
    "worst_share": share_worst, "dev_nom": dev_nom.tolist(),
    "Vn_chk": float(Vn(U_CHK)),
}

with open(os.path.join(LOG, "q3_traces.txt"), "w") as fh:
    fh.write(f"Q3 traces   u* = (z*-0.5)/1.2 = {U_STAR!r}\n\n")
    fh.write("Nominal node values Vn(u) = 0.42 + 2.8 ln(1+0.85u)\n")
    for x, y in zip(nodes, vals):
        fh.write(f"  u = {x:.2f}   Vn = {y!r}\n")
    fh.write("\nNeville table Q[i][j] (rows i = node, column j = order)\n")
    for i in range(3):
        fh.write("  " + "  ".join(f"{Qtab[i][k]:.15f}" if k <= i else " " * 17 for k in range(3)) + "\n")
    fh.write("\nNeville recurrence, final row (i=2, j=2):\n")
    fh.write(f"  Q22 = [(u*-u0) Q21 - (u*-u2) Q11]/(u2-u0)\n")
    fh.write(f"      = [({U_STAR:.15f}-0.25)({Qtab[2][1]:.15f}) - ({U_STAR:.15f}-0.75)({Qtab[1][1]:.15f})]/0.5\n")
    fh.write(f"      = {Qtab[2][2]!r}\n")
    fh.write(f"\nLagrange basis at u*: {Lbasis}\nP2(u*) = {P_lag!r}\n")
    fh.write(f"M3 = 2(2.8)(0.85^3)/(1+0.85*0.25)^3 = {M3!r};  B = {B_rem!r};  actual = {act_err!r}\n\n")
    for deg in (1, 2):
        fh.write(f"Degree {deg} full fit coefficients (c0, c1, c2...): {fits[deg]['coef']}\n")
        fh.write(f"  LOO RMSE = {loo[deg]['rmse']!r} V\n")
        for i in range(5):
            ci, pred = loo[deg]["coefs"][i]
            fh.write(f"  omit u={U5[i]:.2f}: coef={['%.10f' % c for c in ci]}  pred={pred:.10f}  meas={V5[i]}  err={pred - V5[i]:+.6e}\n")
        fh.write("\n")
save_csv("q3_loo.csv", ["u", "V_meas", "loo_err_deg1", "loo_err_deg2", "fit_deg1", "fit_deg2"],
         [(U5[i], V5[i], loo[1]["err"][i], loo[2]["err"][i], peval(np.array(fits[1]["coef"]), U5[i]),
           peval(np.array(fits[2]["coef"]), U5[i])) for i in range(5)])

# Figure 4
uu = np.linspace(0, 1, 201)
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
c1, c2 = fits[1]["coef"], fits[2]["coef"]
ax[0].plot(uu, Vn(uu), color=INK2, ls=":", lw=1.3, label="Nominal law Vn(u)")
ax[0].plot(uu, peval(np.array(c1), uu), color=C[1], ls="--", label=f"Linear LS (LOO RMSE {loo[1]['rmse']*1000:.1f} mV)")
ax[0].plot(uu, peval(np.array(c2), uu), color=C[0], label=f"Quadratic LS (LOO RMSE {loo[2]['rmse']*1000:.1f} mV)")
ax[0].plot(U5, V5, "o", color=INK, ms=6, mec="white", mew=1.2, label="Bench readings")
ax[0].plot([U_CHK], [V_CHK], "D", color=C[2], ms=7, mec="white", mew=1.2, label="Independent check u = 0.64")
ax[0].axvline(U_STAR, color=INK2, lw=0.8, ls="-.")
ax[0].text(U_STAR + 0.01, 0.5, f"u* = {U_STAR:.4f}", color=INK2, fontsize=8)
ax[0].set_xlabel("Normalized input u"); ax[0].set_ylabel("Voltage (V)")
ax[0].set_title("(a) Field calibration fits"); ax[0].legend(fontsize=7.5, loc="upper left")
x = np.arange(5); wbar = 0.38
ax[1].bar(x - wbar / 2 - 0.01, np.array(loo[1]["err"]) * 1000, wbar, color=C[1], label="Linear")
ax[1].bar(x + wbar / 2 + 0.01, np.array(loo[2]["err"]) * 1000, wbar, color=C[0], label="Quadratic")
ax[1].axhline(0, color=INK2, lw=0.8)
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{v:.2f}" for v in U5])
ax[1].set_xlabel("Omitted point u"); ax[1].set_ylabel("LOO prediction error (mV)")
ax[1].set_title("(b) Leave-one-out errors"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_q3_field_calibration.png")); plt.close(fig)

# ============================================================================
# Q4  Transient operating requirement
# ============================================================================
banner("Q4  TRANSIENT TEST")
H = 30.0
S_LIM = 1.3012


def inflow(t):
    return 6.0 + 3.0 * math.sin(math.pi * t / H)


def make_rhs(kfac=1.0):
    def f(t, s):
        return (inflow(t) - kfac * Mout(s)) / (L_BASIN * (4.0 + 2.8 * s))

    def ft(t, s):
        return 3.0 * (math.pi / H) * math.cos(math.pi * t / H) / (L_BASIN * (4.0 + 2.8 * s))

    def fs(t, s):
        A = L_BASIN * (4.0 + 2.8 * s)
        dM = kfac * A_FIT * B_FIT * s ** (B_FIT - 1.0)
        return -dM / A - 2.8 * f(t, s) / (4.0 + 2.8 * s)

    return f, ft, fs


f4, f4t, f4s = make_rhs(1.0)


def euler(f, s0, N):
    h = H / N; t = np.linspace(0, H, N + 1); s = np.empty(N + 1); s[0] = s0
    for n in range(N):
        s[n + 1] = s[n] + h * f(t[n], s[n])
    return t, s


def taylor2(f, ft, fs, s0, N):
    h = H / N; t = np.linspace(0, H, N + 1); s = np.empty(N + 1); s[0] = s0
    for n in range(N):
        fv = f(t[n], s[n])
        spp = ft(t[n], s[n]) + fs(t[n], s[n]) * fv
        s[n + 1] = s[n] + h * fv + 0.5 * h * h * spp
    return t, s


def rk4(f, s0, N):
    h = H / N; t = np.linspace(0, H, N + 1); s = np.empty(N + 1); s[0] = s0
    for n in range(N):
        k1 = f(t[n], s[n])
        k2 = f(t[n] + h / 2, s[n] + h / 2 * k1)
        k3 = f(t[n] + h / 2, s[n] + h / 2 * k2)
        k4 = f(t[n] + h, s[n] + h * k3)
        s[n + 1] = s[n] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, s


# first updates, N = 12
h12 = H / 12
f0 = f4(0.0, Z_STAR); ft0 = f4t(0.0, Z_STAR); fs0 = f4s(0.0, Z_STAR)
first = {
    "h": h12, "s0": Z_STAR, "I0": inflow(0.0), "M0": Mout(Z_STAR), "A0": L_BASIN * (4 + 2.8 * Z_STAR),
    "f0": f0, "ft0": ft0, "fs0": fs0, "spp0": ft0 + fs0 * f0,
    "euler_s1": Z_STAR + h12 * f0,
    "taylor_s1": Z_STAR + h12 * f0 + 0.5 * h12 ** 2 * (ft0 + fs0 * f0),
}
print(f"s(0) = z* = {Z_STAR!r}; I(0) = 6; M(z*) = {first['M0']!r}; A(z*) = {first['A0']!r}")
print(f"f(0,z*) = {f0!r}; f_t = {ft0!r}; f_s = {fs0!r}; s'' = {first['spp0']!r}")
print(f"Euler s1 = {first['euler_s1']!r};  Taylor s1 = {first['taylor_s1']!r}  (h = 2.5 min)")

runs = {}
for N in (12, 24):
    runs[("Euler", N)] = euler(f4, Z_STAR, N)
    runs[("Taylor-2", N)] = taylor2(f4, f4t, f4s, Z_STAR, N)
    runs[("RK4", N)] = rk4(f4, Z_STAR, N)
t_ref, s_ref = rk4(f4, Z_STAR, 240)
S_REF = s_ref[-1]
# reference self-check: RK4 with 480 steps
S_REF480 = rk4(f4, Z_STAR, 480)[1][-1]
end_tab = []
print(f"\nReference RK4 (N=240) s(30) = {S_REF!r}  (N=480: {S_REF480!r}, diff {abs(S_REF-S_REF480):.2e})")
print(f"{'Method':10s}{'N':>4s}{'s_N(30)':>22s}{'|err|':>14s}")
for (m, N), (t, s) in runs.items():
    e = abs(s[-1] - S_REF)
    end_tab.append({"method": m, "N": N, "sH": s[-1], "err": e})
    print(f"{m:10s}{N:4d}{s[-1]:22.15f}{e:14.4e}")
ratios = {}
for m in ("Euler", "Taylor-2", "RK4"):
    e12 = abs(runs[(m, 12)][1][-1] - S_REF); e24 = abs(runs[(m, 24)][1][-1] - S_REF)
    ratios[m] = {"e12": e12, "e24": e24, "ratio": e12 / e24, "order": math.log2(e12 / e24)}
    print(f"{m}: error ratio e12/e24 = {e12/e24:.4f}  -> observed order {math.log2(e12/e24):.3f}")

# max state over the run (peak)
t24, s24 = runs[("RK4", 24)]
S24 = s24[-1]
imax = int(np.argmax(s_ref))
print(f"Peak depth (reference) = {s_ref[imax]:.6f} m at t = {t_ref[imax]:.2f} min")

# quadrature on the 24-step RK4 grid


def trap(y, h):
    return h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1])


def simpson(y, h):
    n = len(y) - 1
    assert n % 2 == 0
    return h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])


h24 = H / 24
Mgrid = Mout(s24)
fgrid = np.array([f4(t, s) for t, s in zip(t24, s24)])
Igrid = np.array([inflow(t) for t in t24])
Q_tr = trap(Mgrid, h24); Q_si = simpson(Mgrid, h24)
In_tr = trap(Igrid, h24); In_si = simpson(Igrid, h24)
In_exact = 6 * H + 3 * 2 * H / math.pi
Rf_tr = S24 - Z_STAR - trap(fgrid, h24)
Rf_si = S24 - Z_STAR - simpson(fgrid, h24)
# storage change implied by geometry vs mass balance
dV_geom = Yvol(S24) - Yvol(Z_STAR)
print(f"Discharged volume: trapezoid = {Q_tr!r} m^3, Simpson = {Q_si!r} m^3, diff = {Q_tr-Q_si:.4e}")
print(f"Inflow volume exact = {In_exact!r}; trap = {In_tr!r}; Simpson = {In_si!r}")
print(f"Closure R_trap = {Rf_tr:.4e} m, R_Simpson = {Rf_si:.4e} m")
print(f"Storage change Y(s_H)-Y(s_0) = {dV_geom!r} m^3; inflow - outflow (Simpson) = {In_si - Q_si!r}")

# changed condition: outlet 0.85 M(s)
f4d, _, _ = make_rhs(0.85)
t24d, s24d = rk4(f4d, Z_STAR, 24)
S24D = s24d[-1]
s_refd = rk4(f4d, Z_STAR, 240)[1]
margin_ref = S_LIM - S_REF
margin_24 = S_LIM - S24
margin_deb = S_LIM - S24D
shift = S24D - S24
num_err24 = abs(S24 - S_REF)
print(f"\nPrediction before debris run: less outflow -> net storage gain -> terminal depth RISES")
print(f"Margins (1.3012 - s(30)): reference {margin_ref!r}; 24-step {margin_24!r}; debris {margin_deb!r}")
print(f"Debris shift = {shift!r} m;  baseline 24-step numerical error = {num_err24:.3e} m; ratio {shift/num_err24:.3e}")
Q_si_deb = simpson(0.85 * Mout(s24d), h24)

# Supporting design checks (beyond the brief): time at which the reference
# trajectory first crosses the limit, and the initial depth that would just
# meet the terminal limit (bisection on the RK4 N=240 terminal depth).
ic = int(np.argmax(s_ref > S_LIM))
t_cross = t_ref[ic - 1] + (S_LIM - s_ref[ic - 1]) * (t_ref[ic] - t_ref[ic - 1]) / (s_ref[ic] - s_ref[ic - 1])


def required_s0(rhs, lo=0.5, hi=Z_STAR, tol=1e-10):
    g = lambda s0: rk4(rhs, s0, 240)[1][-1] - S_LIM
    glo = g(lo)
    for _ in range(100):
        mid = 0.5 * (lo + hi); gm = g(mid)
        if abs(hi - lo) < tol:
            break
        if glo * gm < 0:
            hi = mid
        else:
            lo, glo = mid, gm
    return 0.5 * (lo + hi)


s0_req = required_s0(f4)
s0_req_deb = required_s0(f4d)
print(f"Reference trajectory crosses 1.3012 m at t = {t_cross:.4f} min")
print(f"Initial depth that just meets s(30) = 1.3012 m: baseline {s0_req:.6f} m; debris {s0_req_deb:.6f} m")

R["q4"] = {
    "first": first, "end_tab": end_tab, "S_REF": S_REF, "S_REF480": S_REF480, "ratios": ratios,
    "S24": S24, "peak": float(s_ref[imax]), "t_peak": float(t_ref[imax]),
    "Q_tr": Q_tr, "Q_si": Q_si, "Q_diff": Q_tr - Q_si, "In_tr": In_tr, "In_si": In_si,
    "In_exact": In_exact, "R_tr": Rf_tr, "R_si": Rf_si, "dV_geom": dV_geom,
    "S24D": S24D, "S_refD": float(s_refd[-1]), "margin_ref": margin_ref, "margin_24": margin_24,
    "margin_deb": margin_deb, "shift": shift, "num_err24": num_err24, "Q_si_deb": Q_si_deb,
    "limit": S_LIM, "a": A_FIT, "b": B_FIT, "t_cross": t_cross, "s0_req": s0_req,
    "s0_req_deb": s0_req_deb, "V_s0_req": Yvol(s0_req),
}
save_csv("q4_histories.csv", ["t", "euler12", "taylor12", "rk4_12"],
         [(runs[("Euler", 12)][0][i], runs[("Euler", 12)][1][i], runs[("Taylor-2", 12)][1][i],
           runs[("RK4", 12)][1][i]) for i in range(13)])
save_csv("q4_histories_24.csv", ["t", "euler24", "taylor24", "rk4_24", "rk4_24_debris", "M(s)", "f(t,s)", "I(t)"],
         [(t24[i], runs[("Euler", 24)][1][i], runs[("Taylor-2", 24)][1][i], s24[i], s24d[i], Mgrid[i], fgrid[i], Igrid[i])
          for i in range(25)])
save_csv("q4_reference_rk4_240.csv", ["t", "s"], list(zip(t_ref, s_ref)))

# Figure 5: methods vs reference
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True)
mk = {"Euler": "o", "Taylor-2": "s", "RK4": "^"}
col = {"Euler": C[1], "Taylor-2": C[2], "RK4": C[0]}
for i, N in enumerate((12, 24)):
    a_ = ax[i]
    a_.plot(t_ref, s_ref, color=REF, lw=1.0, label="RK4, N = 240 (reference)")
    for m in ("Euler", "Taylor-2", "RK4"):
        t, s = runs[(m, N)]
        a_.plot(t, s, marker=mk[m], ms=4, lw=1.1, ls="--", color=col[m], label=f"{m}, N = {N}")
    a_.axhline(S_LIM, color=C[4], ls=":", lw=1.3, label="Terminal limit 1.3012 m")
    a_.set_xlabel("Time t (min)"); a_.set_title(f"({'ab'[i]}) N = {N}, $\\Delta t$ = {H/N:g} min")
    a_.legend(fontsize=7.5, loc="lower right")
ax[0].set_ylabel("Water depth s (m)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_q4_transient_methods.png")); plt.close(fig)

# Figure 6: debris
fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.plot(t24, s24, "o-", ms=4, color=C[0], label=f"Baseline M(s), RK4 N=24: s(30) = {S24:.5f} m")
ax.plot(t24d, s24d, "s-", ms=4, color=C[1], label=f"Debris 0.85 M(s), RK4 N=24: s(30) = {S24D:.5f} m")
ax.axhline(S_LIM, color=C[4], ls=":", lw=1.3, label="Terminal limit 1.3012 m")
ax.axhline(Z_LIMIT, color=INK2, ls="-.", lw=0.9, label="Initial-depth limit 1.13 m")
ax.set_xlabel("Time t (min)"); ax.set_ylabel("Water depth s (m)")
ax.set_title("Q4 changed-condition run (same 24-step RK4 grid)")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_q4_debris_comparison.png")); plt.close(fig)

# ============================================================================
# Q5  Forecast the next operating week
# ============================================================================
banner("Q5  WEEKLY FORECAST")
import pandas as pd
import statsmodels
from statsmodels.tsa.arima.model import ARIMA

DATA = find_data_file()
df = pd.read_csv(DATA)
df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
y = df["value"].to_numpy(dtype=float)
dates = df["date"].dt.date.tolist()
assert len(y) == 84 and df["day"].tolist() == list(range(1, 85))
assert str(dates[0]) == "2026-08-31" and pd.Timestamp(dates[0]).day_name() == "Monday"
CAP = 342.5
NTR = 70
ytr, yte = y[:NTR], y[NTR:]
print(f"Data file: {os.path.basename(DATA)}  ({len(y)} days, {dates[0]} .. {dates[-1]})")


def acf(x, lag):
    x = np.asarray(x, float); xm = x - x.mean()
    return float(np.sum(xm[lag:] * xm[:-lag]) / np.sum(xm ** 2))


rho1, rho7 = acf(ytr, 1), acf(ytr, 7)
wd_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
wd_means = [float(ytr[i::7].mean()) for i in range(7)]
print(f"Training ACF: rho1 = {rho1:.4f}, rho7 = {rho7:.4f}")
print("Training weekday means: " + ", ".join(f"{n} {v:.2f}" for n, v in zip(wd_names, wd_means)))

SPECS = {
    "ARMA(1,1)": dict(order=(1, 0, 1), seasonal_order=(0, 0, 0, 0), trend="c"),
    "ARIMA(1,1,1)": dict(order=(1, 1, 1), seasonal_order=(0, 0, 0, 0), trend="t"),
    "SARIMA(1,0,1)(0,1,0)7": dict(order=(1, 0, 1), seasonal_order=(0, 1, 0, 7), trend="t"),
}


def fit_model(series, spec):
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        mod = ARIMA(series, **spec)
        res = mod.fit(method="statespace", method_kwargs={"maxiter": 2000})
    conv = bool(res.mle_retvals.get("converged", True)) if res.mle_retvals else True
    msgs = sorted({type(w.message).__name__ for w in wlist})
    return res, conv, msgs


def resid_acf(res, spec):
    d = spec["order"][1] + spec["seasonal_order"][1] * spec["seasonal_order"][3]
    e = np.asarray(res.resid)[d:]       # drop burn-in residuals from differencing
    return acf(e, 1), acf(e, 7)


def metrics(f, a):
    e = np.asarray(f) - np.asarray(a)
    return float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2)))


models = {}
fc_val = {}
for name, spec in SPECS.items():
    res, conv, msgs = fit_model(ytr, spec)
    r1, r7 = resid_acf(res, spec)
    fc = np.asarray(res.forecast(14))
    mae, rmse = metrics(fc, yte)
    params = {k: float(v) for k, v in zip(res.param_names, res.params)}
    models[name] = {"params": params, "converged": conv, "warnings": msgs, "aic": float(res.aic),
                    "llf": float(res.llf), "r1": r1, "r7": r7, "mae": mae, "rmse": rmse,
                    "fc": fc.tolist(), "trend": spec["trend"]}
    fc_val[name] = fc
    print(f"{name:24s} conv={conv}  params={ {k: round(v, 4) for k, v in params.items()} }")
    print(f"{'':24s} resid acf1={r1:+.4f} acf7={r7:+.4f}  MAE={mae:.4f} RMSE={rmse:.4f}  AIC={res.aic:.2f}")

snaive = np.tile(ytr[-7:], 2)
mae_n, rmse_n = metrics(snaive, yte)
fc_val["Seasonal naive"] = snaive
print(f"{'Seasonal naive':24s} MAE={mae_n:.4f} RMSE={rmse_n:.4f}")

best = min(SPECS, key=lambda m: (round(models[m]["mae"], 10), models[m]["rmse"]))
print(f"Selected model: {best}  (beats benchmark: {models[best]['mae'] < mae_n})")

# individual replay n = 49 + j
NREP = 49 + J
res_rep, conv_rep, _ = fit_model(y[:NREP], SPECS[best])
fc_rep = np.asarray(res_rep.forecast(7))
act_rep = y[NREP:NREP + 7]
err_rep = fc_rep - act_rep
mae_rep, rmse_rep = metrics(fc_rep, act_rep)
iw = int(np.argmax(np.abs(err_rep)))
print(f"\nReplay n = 49 + j = {NREP}: forecast days {NREP+1}-{NREP+7} ({dates[NREP]} .. {dates[NREP+6]})")
for i in range(7):
    print(f"  day {NREP+1+i:2d} {dates[NREP+i]} {pd.Timestamp(dates[NREP+i]).day_name()[:3]}  "
          f"fc={fc_rep[i]:8.3f} act={act_rep[i]:6.1f} err={err_rep[i]:+8.3f}")
print(f"Replay MAE = {mae_rep:.4f}; largest miss {dates[NREP+iw]} error {err_rep[iw]:+.4f} m^3")

# full-data refit and operating forecast
res_full, conv_full, msgs_full = fit_model(y, SPECS[best])
fc_full = np.asarray(res_full.forecast(7))
fdates = pd.date_range(pd.Timestamp(dates[-1]) + pd.Timedelta(days=1), periods=7)
pi = res_full.get_forecast(7).conf_int(alpha=0.05)
cap_margin = CAP - fc_full
print("\nOperating forecast (full refit):")
for d_, v_, m_ in zip(fdates, fc_full, cap_margin):
    print(f"  {d_.date()} {d_.day_name()[:3]}  {v_:8.3f} m^3   margin {m_:+8.3f}")
over = [(str(d_.date()), float(v_)) for d_, v_ in zip(fdates, fc_full) if v_ > CAP]
imin = int(np.argmin(cap_margin))
print(f"Dates above 342.5 m^3: {over if over else 'none'}; tightest {fdates[imin].date()} margin {cap_margin[imin]:+.3f}")

R["q5"] = {
    "rho1": rho1, "rho7": rho7, "wd_means": wd_means, "models": models,
    "snaive": {"mae": mae_n, "rmse": rmse_n, "fc": snaive.tolist()}, "best": best,
    "test_actual": yte.tolist(),
    "replay": {"n": NREP, "fc": fc_rep.tolist(), "act": act_rep.tolist(), "err": err_rep.tolist(),
               "mae": mae_rep, "rmse": rmse_rep, "worst_idx": iw, "worst_date": str(dates[NREP + iw]),
               "worst_err": float(err_rep[iw]), "dates": [str(d) for d in dates[NREP:NREP + 7]],
               "converged": conv_rep, "params": {k: float(v) for k, v in zip(res_rep.param_names, res_rep.params)}},
    "full": {"params": {k: float(v) for k, v in zip(res_full.param_names, res_full.params)},
             "converged": conv_full, "fc": fc_full.tolist(), "dates": [str(d.date()) for d in fdates],
             "lo95": pi[:, 0].tolist(), "hi95": pi[:, 1].tolist(), "margin": cap_margin.tolist(),
             "over": over, "tight_date": str(fdates[imin].date()), "tight_margin": float(cap_margin[imin])},
    "cap": CAP, "data_file": os.path.basename(DATA),
}
save_csv("q5_validation_forecasts.csv",
         ["day", "date", "actual"] + list(fc_val.keys()),
         [(NTR + 1 + i, str(dates[NTR + i]), yte[i]) + tuple(fc_val[k][i] for k in fc_val) for i in range(14)])
with open(os.path.join(LOG, "q5_model_summaries.txt"), "w") as fh:
    fh.write(f"Q5 model summaries (statsmodels {statsmodels.__version__}, exact Gaussian MLE via Kalman filter)\n\n")
    for name, spec in SPECS.items():
        res, _, _ = fit_model(ytr, spec)
        fh.write(f"===== {name} on days 1-70 =====\n{res.summary()}\n\n")
    fh.write(f"===== {best} replay on days 1-{NREP} =====\n{res_rep.summary()}\n\n")
    fh.write(f"===== {best} full refit on days 1-84 =====\n{res_full.summary()}\n")

# Figure 7: series + weekday means
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.9, 1]})
days = np.arange(1, 85)
ax[0].plot(days[:NTR], ytr, color=C[0], lw=1.2, marker="o", ms=2.5, label="Training (days 1-70)")
ax[0].plot(days[NTR - 1:], y[NTR - 1:], color=C[1], lw=1.2, marker="o", ms=2.5, label="Held-out (days 71-84)")
ax[0].axhline(CAP, color=C[4], ls=":", lw=1.3, label="Capacity 342.5 m$^3$")
ax[0].set_xlabel("Day (day 1 = Mon 31 Aug 2026)"); ax[0].set_ylabel("Daily transfer (m$^3$)")
ax[0].set_title("(a) Daily transfer record"); ax[0].legend(fontsize=7.5, loc="lower left", ncol=3)
ax[0].set_ylim(200, 355)
ax[1].bar(range(7), wd_means, color=C[0], width=0.62)
for i, v in enumerate(wd_means):
    ax[1].text(i, v + 2, f"{v:.1f}", ha="center", fontsize=7.5, color=INK)
ax[1].set_xticks(range(7)); ax[1].set_xticklabels(wd_names)
ax[1].set_ylim(200, 335); ax[1].set_ylabel("Mean transfer (m$^3$)")
ax[1].set_title("(b) Training weekday means")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig7_q5_series_weekdays.png")); plt.close(fig)

# Figure 8: validation forecasts + operating forecast
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True)
dd = np.arange(NTR + 1, 85)
ax[0].plot(np.arange(57, 71), y[56:70], color=INK2, lw=1.0, label="Training (last 2 weeks)")
ax[0].plot(dd, yte, "o-", color=INK, lw=1.4, ms=4, label="Actual")
mk5 = {"ARMA(1,1)": ("^", C[1]), "ARIMA(1,1,1)": ("v", C[3]), "SARIMA(1,0,1)(0,1,0)7": ("s", C[0]),
       "Seasonal naive": ("D", C[2])}
for k, (m_, c_) in mk5.items():
    lab = k + (f"  MAE {models[k]['mae']:.2f}" if k in models else f"  MAE {mae_n:.2f}")
    ax[0].plot(dd, fc_val[k], marker=m_, ms=3.5, ls="--", lw=1.1, color=c_, label=lab)
ax[0].axhline(CAP, color=C[4], ls=":", lw=1.2)
ax[0].set_xlabel("Day"); ax[0].set_ylabel("Daily transfer (m$^3$)")
ax[0].set_title("(a) Held-out validation, days 71-84"); ax[0].legend(fontsize=7, loc="lower left")
ax[1].plot(np.arange(71, 85), y[70:], "o-", color=INK, lw=1.2, ms=3.5, label="Observed (days 71-84)")
fd = np.arange(85, 92)
ax[1].fill_between(fd, pi[:, 0], pi[:, 1], color=C[0], alpha=0.15, lw=0, label="95 % interval")
ax[1].plot(fd, fc_full, "s-", color=C[0], ms=4, label=f"{best} forecast")
ax[1].axhline(CAP, color=C[4], ls=":", lw=1.3, label="Capacity 342.5 m$^3$")
ax[1].set_xticks(list(range(71, 92, 2)))
ax[1].set_xlabel("Day (85 = Mon 23 Nov 2026)")
ax[1].set_title("(b) Full refit: 23-29 Nov 2026"); ax[1].legend(fontsize=7, loc="lower left")
ax[0].set_ylim(200, 380)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig8_q5_forecast_validation.png")); plt.close(fig)

# ============================================================================
# Independent checks (scipy) - verification only, not used in the answers
# ============================================================================
banner("INDEPENDENT CHECKS (scipy)")
import scipy
from scipy.optimize import brentq, fsolve
from scipy.integrate import solve_ivp, simpson as sp_simpson, trapezoid as sp_trap
from scipy.interpolate import lagrange as sp_lagrange

chk = {}
chk["brentq_root"] = brentq(f1, A_BR, B_BR, xtol=1e-15)
chk["fsolve_ab"] = fsolve(lambda p: F2(np.array(p)), P0, xtol=1e-12).tolist()
chk["sp_lagrange"] = float(sp_lagrange(nodes, vals)(U_STAR))
chk["polyfit1"] = np.polyfit(U5, V5, 1)[::-1].tolist()
chk["polyfit2"] = np.polyfit(U5, V5, 2)[::-1].tolist()
sol = solve_ivp(f4, (0, H), [Z_STAR], method="DOP853", rtol=1e-12, atol=1e-14)
chk["solve_ivp_sH"] = float(sol.y[0, -1])
chk["sp_trap"] = float(sp_trap(Mgrid, t24)); chk["sp_simpson"] = float(sp_simpson(Mgrid, x=t24))
for k, v in chk.items():
    print(f"{k:14s}: {v}")
R["checks"] = chk
R["checks_diff"] = {
    "root": abs(chk["brentq_root"] - Z_STAR),
    "a": abs(chk["fsolve_ab"][0] - A_FIT), "b": abs(chk["fsolve_ab"][1] - B_FIT),
    "lag": abs(chk["sp_lagrange"] - P_lag),
    "ivp": abs(chk["solve_ivp_sH"] - S_REF),
    "trap": abs(chk["sp_trap"] - Q_tr), "simp": abs(chk["sp_simpson"] - Q_si),
    "poly1": float(np.max(np.abs(np.array(chk["polyfit1"]) - np.array(fits[1]["coef"])))),
    "poly2": float(np.max(np.abs(np.array(chk["polyfit2"]) - np.array(fits[2]["coef"])))),
}
print("Max deviations:", {k: f"{v:.2e}" for k, v in R["checks_diff"].items()})

R["meta"]["versions"] = {
    "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
    "pandas": pd.__version__, "statsmodels": statsmodels.__version__, "scipy": scipy.__version__,
    "platform": platform.platform(),
}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


with open(os.path.join(LOG, "results.json"), "w") as fh:
    json.dump(_clean(R), fh, indent=1)

banner("SUMMARY")
print(f"j = {J};  Q1 target D = {D!r} m^3")
print(f"Q1 z* = {Z_STAR:.12f} m, margin {margin_q1:+.6e} m  -> {'MET' if margin_q1 >= 0 else 'NOT MET'}")
print(f"Q2 a = {A_FIT:.10f}, b = {B_FIT:.10f}; check margin {margin_q2:+.6f} m^3/min -> {'ACCEPT' if margin_q2 >= 0 else 'REJECT'}")
print(f"Q3 degree {WIN}; check margin {margin_q3:+.6f} V -> {'RETAIN' if margin_q3 >= 0 else 'RECALIBRATE'}; |dz| = {dz_offset:.6f} m")
print(f"Q4 s_ref(30) = {S_REF:.10f} m, margin {margin_ref:+.6f} m; debris margin {margin_deb:+.6f} m")
print(f"Q5 selected {best}; validation MAE {models[best]['mae']:.3f}; replay MAE {mae_rep:.3f}; "
      f"tightest day {fdates[imin].date()} margin {cap_margin[imin]:+.3f} m^3")
print("\nFigures ->", FIG, "\nLogs    ->", LOG)
