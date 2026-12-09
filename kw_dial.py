"""Kadowaki-Woods-type plot (as v15 Fig. kw) with MATTG added as a gate-driven trajectory.
x = B (coefficient of ln(1/T) in C/T, per volume), y = alpha*gamma_b (per volume); Q = y/x.
Material points as in Ref. [SkrgicStojkovic2026] (v15, Fig. KW), same inputs.

MATTG (estimate, illustrative):
 y(D) = gamma_bd*alpha_d = (pi g e^2 k_B / 6 hbar) n_d dR/dT  [numerator of Q_dial, Sec. 3],
   dR/dT = a(1 + D^2/D0^2), a = 3.4 Ohm/K, D0 = 0.129 V/nm (device D3, 12-32 K slopes, R ~ rho),
   n_d from the D1 Dirac pocket at nu=3, F = 1.1 T, g = 4.
 x = B_total ~ flat-band own log b*gamma_bf*lambda_f, b = 3/2 (conformal), lambda_f = kappa/pi ~ 1,
   gamma_bf = (N_f/N_d) gamma_bd with N_f/N_d ~ 100 (range 30-300), N_d = 4.5 /eV per moire cell, theta = 1.27 deg.
 2D -> per volume with thickness 1.0 nm (3 layers); this rescales x and y equally, Q unchanged.
 Field-induced shift of x: dB = dy / Q_dial, Q_dial = 2.457 (conformal flat band)."""
import os, json, numpy as np, matplotlib
HERE = os.path.dirname(os.path.abspath(__file__))
matplotlib.use("Agg")
import matplotlib.pyplot as plt, scienceplots  # noqa
plt.style.use(["science", "no-latex"])
plt.rcParams.update({"font.size": 8, "axes.labelsize": 10.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "mathtext.fontset": "cm", "savefig.dpi": 300})
CONF, BOS, CUP, RU, KON, FM, MAT = "#009E73", "#0072B2", "0.2", "#CC79A7", "#D55E00", "#E69F00", "#56B4E9"
NA = 0.60221
QS = 4*np.pi**3/(21*1.2020569031595942); QD = QS/2
R = [("LSCO $p=0.24$","cu",2.2,1.9,2.5,94.3,10.1,9.8,10.1),("LSCO $p=0.25$","cu",2.1,1.8,2.4,94.3,9.35,8.44,10.2),
 ("Nd-LSCO","cu",2.87,2.87,3.02,93.3,9.0,6.7,11.3),("Eu-LSCO","cu",2.63,2.56,2.70,93.3,6.6,4.9,8.3),
 (r"Sr$_3$Ru$_2$O$_7$","ru",36,36/1.15,36*1.15,78.3,4.7,3.7,6.1),(r"CeCu$_{5.9}$Au$_{0.1}$","ko",578,578/1.15,578*1.15,105,1.8,0.4,3.6),
 (r"YbRh$_2$Si$_2$","ko",151,140,170,79.1,0.6,0.17,3.4),(r"CeCoIn$_5$","ko",400,220,400,160.7,0.18,0.10,0.40),
 ("YbAgGe","ko",318,220,460,59.4,0.29,0.073,1.13),(r"Ce$_3$Pd$_{20}$Si$_6$","ko",1329,1329,1390,463,0.27,0.22,0.32),
 (r"Ce$_2$PdIn$_8$","ko",195,190,200,268,0.38,0.096,1.78),(r"CeRh$_6$Ge$_4$","fm",290,280,300,170.4,0.043,0.010,0.115)]
sty = {"cu": (CUP,"o",CUP), "ru": (RU,"D",RU), "ko": (KON,"s",KON), "fm": (FM,"^",FM)}

# ---- MATTG numbers (SI) ----
e, hbar, kB, h = 1.602176634e-19, 1.054571817e-34, 1.380649e-23, 6.62607015e-34
g, F = 4, 1.1
n_d = g*F*e/h                      # m^-2
a, D0 = 3.4, 0.129                 # Ohm/K, V/nm
thick_cm = 1.0e-7
def per_cm3(J_per_K2_m2): return J_per_K2_m2*1e3/1e4/thick_cm   # J/K^2 m^2 -> mJ/K^2 cm^3
Ds = np.array([0.0, 0.10, 0.14, 0.20, 0.24, 0.27, 0.30, 0.34, 0.38])
y = per_cm3(np.pi*g*e**2*kB/(6*hbar)*n_d*a*(1+Ds**2/D0**2))
theta = np.radians(1.27); Lm = 0.246e-9/(2*np.sin(theta/2)); Acell_cm2 = np.sqrt(3)/2*Lm**2*1e4
N_d = 4.5/1.602176634e-19                                  # per J per cell
gam_d = np.pi**2/3*kB**2*N_d/Acell_cm2*1e3/thick_cm        # mJ/K^2 cm^3
lam_f, b = 1.0, 1.5
Bf = {r: b*r*gam_d*lam_f for r in (30, 100, 300)}
x = Bf[100] + (y - y[0])/QD + 0*y

fig, ax = plt.subplots(figsize=(3.375, 3.2))
X0, X1, Y0, Y1 = 0.004, 30, 1e-5, 40
xs = np.logspace(np.log10(X0), np.log10(X1), 50)
ax.fill_between(xs, 9*xs, 12*xs, color=BOS, alpha=0.18, lw=0, zorder=0)
ax.plot(xs, QS*xs, color=CONF, lw=0.9, ls="--", zorder=1)
for q in (1, 0.1, 0.01, 0.001):
    ax.plot(xs, q*xs, color="0.6", lw=0.55, ls="--", zorder=1)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
fig.canvas.draw()
def diag_label(xx, q, txt, color, fac, fs=6.0):
    p1 = ax.transData.transform((xx, q*xx)); p2 = ax.transData.transform((xx*2, q*xx*2))
    ang = np.degrees(np.arctan2(p2[1]-p1[1], p2[0]-p1[0]))
    ax.text(xx, q*xx*fac, txt, color=color, fontsize=fs, ha="center", va="center", rotation=ang, rotation_mode="anchor")
for name, fam, B, Blo, Bhi, V, q, lo, hi in R:
    c, m, fc = sty[fam]; xx = B/(V*NA); yy = q*xx
    ax.errorbar(xx, yy, xerr=[[xx*(1-Blo/B)], [xx*(Bhi/B-1)]], yerr=[[yy-lo*xx], [hi*xx-yy]], fmt="none", ecolor=c, elinewidth=0.6)
    ax.plot(xx, yy, m, ms=3.2, mfc=fc, mec=c if fam != "ko" else "k", mew=0.5)
# MATTG: a band, not points. Height: measured slopes (D=0 -> 0.38 V/nm). Width: the flat band's own log, guessed (N_f/N_d = 30-300).
xl = Bf[30] + (y - y[0])/QD; xr = Bf[300] + (y - y[0])/QD
ax.fill_betweenx(y, xl, xr, color=MAT, alpha=0.35, lw=0, zorder=2)
ax.plot(x, y, "-", color=MAT, lw=0.8, zorder=3)
ax.annotate("", xy=(x[-1], y[-1]*1.9), xytext=(x[-1], y[-1]*1.05), arrowprops=dict(arrowstyle="-|>", color=MAT, lw=0.9))
ax.text(xr[0]*1.3, np.sqrt(y[0]*y[-1]), "MATTG,\n$D=0\\to0.38$ V/nm\n(estimate)", color="#1f6f99", fontsize=6.4, va="center")
diag_label(0.35, 10.5, "Yukawa-SYK", BOS, 1.0, 6.0)
diag_label(0.09, QS, r"$Q=4.91$", CONF, 0.62, 6.0)
for q, xx in ((1, 17), (0.1, 17), (0.01, 17), (0.001, 17)):
    diag_label(xx, q, f"$Q={q:g}$", "0.4", 1.45)
ax.text(0.03, 0.07, "cuprates", color=CUP, fontsize=7, ha="center")
ax.text(0.42, 0.12, "Kondo\nlattices", color=KON, fontsize=6.6, ha="center")
fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
ax.xaxis.set_major_formatter(fmt)
ax.set_xlabel(r"$B$ (mJ K$^{-2}$ cm$^{-3}$)"); ax.set_ylabel(r"$\alpha\gamma_b$ (mJ K$^{-2}$ cm$^{-3}$)")
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True); os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "fig_kw_dial.pdf")); fig.savefig(os.path.join(HERE, "figures", "fig_kw_dial.png"), dpi=220)
res = dict(n_d_cm2=n_d*1e-4, gamma_bd=gam_d, Bf={k: v for k, v in Bf.items()}, D=Ds.tolist(), y=y.tolist(), x=x.tolist(),
           Q_d=(y/x).tolist(), dx_over_x=float((x[-1]-x[0])/x[0]), alpha_d_at_038=float(y[-1]/gam_d))
json.dump(res, open(os.path.join(HERE, "outputs", "kw_dial_numbers.json"), "w"), indent=1)
for k, v in res.items(): print(k, v)
