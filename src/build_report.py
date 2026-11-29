#!/usr/bin/env python3
"""
Build the EOE358 Set 1 engineering report (LaTeX -> PDF).

Every number in the report is read from logs/results.json, written by
src/solve_eoe358_set1.py, so the report always matches the latest run.

    python src/solve_eoe358_set1.py
    python src/build_report.py          # writes report/report.tex and runs pdflatex twice
"""
import json
import math
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(ROOT, "report")
os.makedirs(REP, exist_ok=True)
R = json.load(open(os.path.join(ROOT, "logs", "results.json")))
q1, q2, q3, q4, q5 = R["q1"], R["q2"], R["q3"], R["q4"], R["q5"]
meta, ver = R["meta"], R["meta"]["versions"]
OUT_PDF = "EOE358_Set1_24UG00341_Yashas_G_Hombal.pdf"


def f(x, d=4):
    return f"{x:.{d}f}"


def tm(s):
    """Typeset a text-mode number with a true minus sign."""
    return s.replace("-", "$-$")


def sg(x, d=4):
    return tm(f"{x:+.{d}f}")


def sci(x, d=2):
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return rf"{m:.{d}f}\times10^{{{e}}}"


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


V = {}
# ---------------- Q1 -------------------------------------------------------
tab = {r["method"]: r for r in q1["table"]}
V.update(
    D=f(q1["D"], 4), j=str(meta["j"]), fa=f(q1["f_a"], 6), fb=sg(q1["f_b"], 6),
    fpa=f(q1["fp_a"], 6), fpb=f(q1["fp_b"], 6), fpzm=f(q1["fp_zm"], 10),
    zstar=f(q1["z_star"], 12), zstar6=f(q1["z_star"], 6), m1=f(q1["margin"], 6),
    m1sci="$" + sci(q1["margin"], 6) + "$", m1pct=pct(q1["margin"] / q1["limit"], 2),
    hY=f(q1["hand"]["Y_zm"], 4), hf=f(q1["hand"]["f_zm"], 10), hfp=f(q1["hand"]["fp_zm"], 10),
    hz1=f(q1["hand"]["z1"], 12), gprime="$" + sci(q1["gprime"], 3) + "$",
    fpr=f(q1["fp_ratio_last"], 4), nbis=str(tab["Bisection"]["updates"]),
    nfp=str(tab["False position"]["updates"]), nsec=str(tab["Secant"]["updates"]),
    nnew=str(tab["Newton"]["updates"]), nfix=str(tab["Fixed point"]["updates"]),
    fp3=f(q1["fp_iter"][2], 9), sec3=f(q1["sec_iter"][2], 9),
    nw2=f(q1["nw_iter"][1], 10), fx2=f(q1["fx_iter"][1], 10),
    zexact=f(q1["z_exact"], 12),
)
rows = []
for m in ("Bisection", "False position", "Secant", "Newton", "Fixed point"):
    r = tab[m]
    rows.append(rf"{m} & {r['root']:.12f} & ${sci(r['abs_f'])}$ & {r['updates']} & ${sci(r['err_exact'])}$ \\")
V["q1rows"] = "\n".join(rows)

# ---------------- Q2 -------------------------------------------------------
c, n, p = q2["chord"], q2["newton"], q2["pert"]
J0 = q2["J0"]
V.update(
    F01=f(q2["F0"][0], 6), F02=f(q2["F0"][1], 6),
    J011=f(J0[0][0], 6), J012=f(J0[0][1], 6), J021=f(J0[1][0], 6), J022=f(J0[1][1], 6),
    da1=f(n["hist"][1][6], 6), db1=f(n["hist"][1][7], 6),
    ca=f(c["a"], 10), cb=f(c["b"], 10), cn=str(c["updates"]),
    na=f(n["a"], 10), nb=f(n["b"], 10), nn=str(n["updates"]),
    a5=f(n["a"], 5), b5=f(n["b"], 5),
    cla=f(q2["closed"]["a"], 10), clb=f(q2["closed"]["b"], 10),
    pa=f(p["a"], 8), pb=f(p["b"], 8), pra=pct(p["rel_a"], 4), prb=pct(p["rel_b"], 4),
    prat=f(p["rel_b"] / p["rel_a"], 2), py2=f(p["y2"], 6),
    Mchk=f(q2["M_chk"], 6), echk=sg(q2["err_chk"], 6), m2=sg(q2["margin"], 6),
    m2use=pct(abs(q2["err_chk"]) / 0.065, 1),
    cr=f(sum(q2["chord_ratio"][1:]) / len(q2["chord_ratio"][1:]), 3),
    n2res="$" + sci(n["hist"][2][5]) + "$", c2res="$" + sci(c["hist"][2][5]) + "$",
    n3res="$" + sci(n["hist"][3][5]) + "$",
)
rows = []
L = max(len(c["hist"]), len(n["hist"]))
for k in range(L):
    a_ = rf"${sci(c['hist'][k][5])}$" if k < len(c["hist"]) else "--"
    b_ = rf"${sci(n['hist'][k][5])}$" if k < len(n["hist"]) else "--"
    rows.append(rf"{k} & {a_} & {b_} \\")
V["q2hist"] = "\n".join(rows)

# ---------------- Q3 -------------------------------------------------------
fit1, fit2 = q3["fits"]["1"]["coef"], q3["fits"]["2"]["coef"]
loo1, loo2 = q3["loo"]["1"], q3["loo"]["2"]
win = q3["win"]
U5 = [0.0, 0.25, 0.5, 0.75, 1.0]
V5 = [0.4221, 0.9422, 1.4075, 1.7909, 2.1618]
rows = []
for i in range(5):
    rows.append(rf"{U5[i]:.2f} & {V5[i]:.4f} & {sg(1000*loo1['err'][i], 2)} & {sg(1000*loo2['err'][i], 2)} \\")
V["q3loo"] = "\n".join(rows)
Qt = q3["Q"]
vn_nom_ustar = q3["V_true"]
V.update(
    ustar=f(q3["u_star"], 10), n1=f(q3["vals"][0], 10), n2=f(q3["vals"][1], 10), n3=f(q3["vals"][2], 10),
    Plag=f(q3["P_lag"], 12), Pnev=f(q3["P_nev"], 12), Pdiff="$" + sci(q3["diff"], 1) + "$",
    Vtrue=f(q3["V_true"], 10), acterr="$" + sci(q3["act_err"], 4) + "$", M3=f(q3["M3"], 6),
    wprod="$" + sci(q3["wprod"], 4) + "$", Brem="$" + sci(q3["B"], 4) + "$", BoA=f(q3["ratio_B_act"], 2),
    L0=f(q3["L_basis"][0], 6), L1=f(q3["L_basis"][1], 6), L2=f(q3["L_basis"][2], 6),
    Q11=f(Qt[1][1], 12), Q21=f(Qt[2][1], 12), Q22=f(Qt[2][2], 12),
    c10=f(fit1[0], 5), c11=f(fit1[1], 5), c20=f(fit2[0], 7), c21=f(fit2[1], 7), c22=f(-fit2[2], 7),
    r1=f(loo1["rmse"], 6), r2=f(loo2["rmse"], 6), r1mv=f(1000 * loo1["rmse"], 1), r2mv=f(1000 * loo2["rmse"], 1),
    rratio=f(loo1["rmse"] / loo2["rmse"], 2),
    fr1=f(1000 * q3["fits"]["1"]["rmse_fit"], 1), fr2=f(1000 * q3["fits"]["2"]["rmse_fit"], 1),
    worstu=f(q3["worst_u"], 2), worsts=pct(q3["worst_share"], 1),
    worste=sg(1000 * loo2["err"][4], 2),
    Vus=f(q3["V_ustar"], 6), Vchk=f(q3["V_chkfit"], 6), e3=sg(q3["err_chk"], 6), m3=sg(q3["margin"], 6),
    slope=f(q3["slope"], 6), dz=f(q3["dz"], 6), dzpct=pct(q3["dz_over_margin"], 1),
    flipV=f(q1["margin"] * q3["slope"] / 1.2, 4),
    dnom=sg(1000 * (q3["V_ustar"] - vn_nom_ustar), 2),
    dnomz=f(1.2 * abs(q3["V_ustar"] - vn_nom_ustar) / q3["slope"], 4),
    Vnchk=f(q3["Vn_chk"], 6),
    wc0=f(q3["loo"]["2"]["coefs"][4][0][0], 10), wc1=f(q3["loo"]["2"]["coefs"][4][0][1], 10),
    wc2=f(q3["loo"]["2"]["coefs"][4][0][2], 10), wpred=f(q3["loo"]["2"]["coefs"][4][1], 10),
)

# ---------------- Q4 -------------------------------------------------------
fi = q4["first"]
V.update(
    s0=f(fi["s0"], 12), M0=f(fi["M0"], 8), A0=f(fi["A0"], 6), f0=f(fi["f0"], 10), ft0=f(fi["ft0"], 10),
    fs0=f(fi["fs0"], 10), spp0=f(fi["spp0"], 10), eu1=f(fi["euler_s1"], 10), ty1=f(fi["taylor_s1"], 10),
    sref=f(q4["S_REF"], 10), sref480="$" + sci(abs(q4["S_REF"] - q4["S_REF480"])) + "$",
    ivpdiff="$" + sci(R["checks_diff"]["ivp"]) + "$",
    peak=f(q4["peak"], 6), tpeak=f(q4["t_peak"], 2), tcross=f(q4["t_cross"], 2),
    QT=f(q4["Q_tr"], 6), QS=f(q4["Q_si"], 6), QD="$" + sci(q4["Q_diff"], 3) + "$",
    QDrel="$" + sci(abs(q4["Q_diff"]) / q4["Q_si"], 2) + "$",
    RT="$" + sci(q4["R_tr"], 3) + "$", RS="$" + sci(q4["R_si"], 3) + "$",
    RTS=f(abs(q4["R_tr"] / q4["R_si"]), 0),
    Inex=f(q4["In_exact"], 4), InS=f(q4["In_si"], 4), dVg=f(q4["dV_geom"], 4),
    bal=f(q4["In_si"] - q4["Q_si"], 4),
    s24=f(q4["S24"], 10), s24d=f(q4["S24D"], 10), mref=sg(q4["margin_ref"], 6), m24=sg(q4["margin_24"], 6),
    mdeb=sg(q4["margin_deb"], 6), shift=f(q4["shift"], 6), nerr="$" + sci(q4["num_err24"]) + "$",
    shratio="$" + sci(q4["shift"] / q4["num_err24"], 1) + "$",
    s0req=f(q4["s0_req"], 4), s0reqd=f(q4["s0_req_deb"], 4), Vreq=f(q4["V_s0_req"], 2),
    dVreq=f(R["q1"]["D"] - q4["V_s0_req"], 2), QSdeb=f(q4["Q_si_deb"], 4),
    mrefcm=f(-100 * q4["margin_ref"], 1),
)
rows = []
for r in q4["end_tab"]:
    rows.append(rf"{r['method']} & {r['N']} & {r['sH']:.10f} & ${sci(r['err'])}$ & {sg(q4['limit'] - r['sH'], 6)} \\")
V["q4rows"] = "\n".join(rows)
V["exratio"] = "about $" + sci(abs(q4["margin_ref"]) / q4["num_err24"], 1) + "$"
import csv as _csv
with open(os.path.join(ROOT, "logs", "q4_histories_24.csv")) as fh:
    rd = list(_csv.DictReader(fh))
rows = []
for r in rd:
    fval = tm(f"{float(r['f(t,s)']):.8f}")
    rows.append(rf"{float(r['t']):.2f} & {float(r['euler24']):.8f} & {float(r['taylor24']):.8f} & "
                rf"{float(r['rk4_24']):.8f} & {float(r['rk4_24_debris']):.8f} & {float(r['M(s)']):.6f} & "
                rf"{fval} \\")
V["q4hist"] = "\n".join(rows)
rows = []
for m in ("Euler", "Taylor-2", "RK4"):
    r = q4["ratios"][m]
    rows.append(rf"{m} & ${sci(r['e12'])}$ & ${sci(r['e24'])}$ & {r['ratio']:.3f} & {r['order']:.3f} \\")
V["q4ratio"] = "\n".join(rows)
for m, k in (("Euler", "eu"), ("Taylor-2", "ty"), ("RK4", "rk")):
    V[k + "rat"] = f(q4["ratios"][m]["ratio"], 2)
    V[k + "ord"] = f(q4["ratios"][m]["order"], 2)
V["e12eu"] = "$" + sci(q4["ratios"]["Euler"]["e12"]) + "$"
V["e24eu"] = "$" + sci(q4["ratios"]["Euler"]["e24"]) + "$"
V["e24rk"] = "$" + sci(q4["ratios"]["RK4"]["e24"]) + "$"

# ---------------- Q5 -------------------------------------------------------
mods = q5["models"]
best = q5["best"]
nice = {"ARMA(1,1)": "ARMA$(1,1)$", "ARIMA(1,1,1)": "ARIMA$(1,1,1)$",
        "SARIMA(1,0,1)(0,1,0)7": r"SARIMA$(1,0,1)(0,1,0)_7$"}
pn = {"const": "mean $\\mu$", "x1": "trend/drift", "ar.L1": "$\\phi_1$", "ma.L1": "$\\theta_1$",
      "sigma2": "$\\sigma^2$"}
rows = []
for k, m in mods.items():
    pr = ", ".join(f"{pn[a]} = {tm(f'{b:.4f}')}" for a, b in m["params"].items())
    rows.append(rf"{nice[k]} & {pr} & {'yes' if m['converged'] else 'no'} & {sg(m['r1'], 3)} & {sg(m['r7'], 3)} & {m['aic']:.1f} \\")
V["q5fit"] = "\n".join(rows)
rows = []
for k, m in mods.items():
    rows.append(rf"{nice[k]} & {m['mae']:.3f} & {m['rmse']:.3f} \\")
rows.append(rf"Seasonal naive (days 64--70 repeated) & {q5['snaive']['mae']:.3f} & {q5['snaive']['rmse']:.3f} \\")
V["q5val"] = "\n".join(rows)
rp = q5["replay"]
import datetime as _dt
wd = lambda s: _dt.date.fromisoformat(s).strftime("%a %d %b")
rows = []
for i in range(7):
    rows.append(rf"{rp['n']+1+i} & {wd(rp['dates'][i])} & {rp['fc'][i]:.2f} & {rp['act'][i]:.1f} & {sg(rp['err'][i], 2)} \\")
V["q5rep"] = "\n".join(rows)
V.update(rd1=str(rp["n"] + 1), rd7=str(rp["n"] + 7), rdd1=wd(rp["dates"][0]), rdd7=wd(rp["dates"][6]))
fu = q5["full"]
rows = []
for i in range(7):
    flag = r"\textbf{exceeds}" if fu["fc"][i] > q5["cap"] else "within"
    rows.append(rf"{85+i} & {wd(fu['dates'][i])} 2026 & {fu['fc'][i]:.2f} & {fu['lo95'][i]:.1f}--{fu['hi95'][i]:.1f} & {sg(fu['margin'][i], 2)} & {flag} \\")
V["q5fc"] = "\n".join(rows)
sb = mods[best]
fp = fu["params"]
allow = abs(fu["tight_margin"]) + 1.645 * sb["rmse"]
V.update(
    rho1=f(q5["rho1"], 4), rho7=f(q5["rho7"], 4),
    wdm=", ".join(f"{d} {v:.1f}" for d, v in zip(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], q5["wd_means"])),
    bmae=f(sb["mae"], 3), brmse=f(sb["rmse"], 3), nmae=f(q5["snaive"]["mae"], 3), nrmse=f(q5["snaive"]["rmse"], 3),
    impr=pct(1 - sb["mae"] / q5["snaive"]["mae"], 1),
    smr7=sg(sb["r7"], 3), smr1=sg(sb["r1"], 3),
    armar7=sg(mods["ARMA(1,1)"]["r7"], 3), arimar7=sg(mods["ARIMA(1,1,1)"]["r7"], 3),
    armamae=f(mods["ARMA(1,1)"]["mae"], 2), arimamae=f(mods["ARIMA(1,1,1)"]["mae"], 2),
    armamu=f(mods["ARMA(1,1)"]["params"]["const"], 2), arimath=f(mods["ARIMA(1,1,1)"]["params"]["ma.L1"], 4),
    armath=f(mods["ARMA(1,1)"]["params"]["ma.L1"], 4),
    arimadr=sg(mods["ARIMA(1,1,1)"]["params"]["x1"], 4),
    sx1=f(sb["params"]["x1"], 4), sx7=f(7 * sb["params"]["x1"], 3),
    rn=str(rp["n"]), rmae=f(rp["mae"], 3), rrmse=f(rp["rmse"], 3),
    rwd=wd(rp["worst_date"]), rwe=sg(rp["worst_err"], 2),
    fx1=f(fp["x1"], 4), fx7=f(7 * fp["x1"], 3), fphi=f(fp["ar.L1"], 4), fth=f(fp["ma.L1"], 4),
    fsig=f(fp["sigma2"], 3),
    over=", ".join(f"{wd(d)} 2026 ({v:.2f}~m$^3$)" for d, v in fu["over"]) if fu["over"] else "none",
    tight=wd(fu["tight_date"]), tmarg=sg(fu["tight_margin"], 2), texc=f(abs(fu["tight_margin"]), 2),
    allow=f(allow, 1), allowr=str(int(math.ceil(allow / 5.0) * 5)),
    wedhi=f(fu["hi95"][2], 2), thuhi=f(fu["hi95"][3], 2), frihi=f(fu["hi95"][4], 2),
    satm=f(fu["margin"][5], 1), sunm=f(fu["margin"][6], 1),
)

# ---------------- checks / meta ------------------------------------------
cd = R["checks_diff"]
V.update(
    ck_root="$" + sci(cd["root"]) + "$", ck_a="$" + sci(cd["a"]) + "$", ck_b="$" + sci(cd["b"]) + "$",
    ck_lag="$" + sci(cd["lag"]) + "$" if cd["lag"] else "0 (bit-identical)", ck_ivp="$" + sci(cd["ivp"]) + "$",
    ck_tr="$" + sci(cd["trap"]) + "$", ck_si="$" + sci(cd["simp"]) + "$",
    ck_p1="$" + sci(cd["poly1"]) + "$", ck_p2="$" + sci(cd["poly2"]) + "$",
    brent=f(R["checks"]["brentq_root"], 12), ivp=f(R["checks"]["solve_ivp_sH"], 12),
    py=ver["python"], np=ver["numpy"], mpl=ver["matplotlib"], pd=ver["pandas"], sm=ver["statsmodels"],
    sp=ver["scipy"], plat=ver["platform"].replace("_", r"\_"),
)

# rounded values for running text (tables keep full precision)
V.update(
    zs4=f(q1["z_star"], 4), m1r=f(q1["margin"], 4), m1mm=f(1000 * q1["margin"], 1),
    sref4=f(q4["S_REF"], 4), s24d4=f(q4["S24D"], 4), mref4=sg(q4["margin_ref"], 4),
    mdeb4=sg(q4["margin_deb"], 4), mrefmm=f(-1000 * q4["margin_ref"], 0),
    mdebmm=f(-1000 * q4["margin_deb"], 0), m2r=sg(q2["margin"], 4), m3mv=f(1000 * q3["margin"], 1),
    e3mv=f(1000 * q3["err_chk"], 1), dz4=f(q3["dz"], 4), dzmm=f(1000 * q3["dz"], 1),
    shiftmm=f(1000 * q4["shift"], 0), peak4=f(q4["peak"], 4), Mchk4=f(q2["M_chk"], 4),
    echk4=f(q2["err_chk"], 4), Vchk4=f(q3["V_chkfit"], 4), slope4=f(q3["slope"], 4),
    s0reqmm=f(1000 * (q1["z_star"] - q4["s0_req"]), 0),
)

TEMPLATE = open(os.path.join(ROOT, "src", "report_template.tex"), encoding="utf-8").read()
out = TEMPLATE
for k, v in V.items():
    out = out.replace(f"<<{k}>>", str(v))
missing = [ln for ln in out.splitlines() if "<<" in ln and ">>" in ln]
if missing:
    print("Unfilled placeholders:\n" + "\n".join(missing[:20]))
    sys.exit(1)
tex = os.path.join(REP, "report.tex")
open(tex, "w", encoding="utf-8").write(out)
print("wrote", tex)

if "--no-pdf" not in sys.argv:
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                           cwd=REP, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(r.stdout[-4000:])
            sys.exit("pdflatex failed")
    over = [ln for ln in open(os.path.join(REP, "report.log"), errors="replace") if ln.startswith("Overfull")]
    print(f"{len(over)} overfull box(es)" + ("".join("\n  " + ln.strip() for ln in over)))
    # keep only report.tex in report/: the final PDF goes to the project root
    shutil.move(os.path.join(REP, "report.pdf"), os.path.join(ROOT, OUT_PDF))
    for ext in (".aux", ".log", ".out", ".toc"):
        p = os.path.join(REP, "report" + ext)
        if os.path.exists(p):
            os.remove(p)
    print("PDF ->", os.path.join(ROOT, OUT_PDF))
