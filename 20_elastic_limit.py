"""Elastic scattering and the dial ratio (Sec. 3, Table I, Appendix C).

With an elastic rate Gamma_c added to the borrowed rate, the resistivity is
rho = K / < 1/(Gamma_c + pi*lambda*k_B*T*phi(x)) >, averaged with -dn_F/dx.
  clean limit (Gamma_c -> 0):  C_b = pi / <1/phi>
  dirty limit (Gamma_c >> Gamma_in): C_b = pi * <phi>
Q_dial uses the field derivative of the slope at fixed Gamma_c, so the
prefactor that enters is d(lambda*C_b)/d(lambda) at fixed Gamma_c.
Also: the dirty-limit ceiling over monotonic spectra (step mixtures, zero
floor), which is exact because C_b and b_dial are then both linear in the
mixture weights; and the range of R_el/R_in for device D3 below 10 K.
"""
import numpy as np

x = np.linspace(-80, 80, 64001)
dx = x[1] - x[0]
F = 1 / (4 * np.cosh(x / 2) ** 2)
mean = lambda f: np.sum(f * F) * dx
nF = lambda z: 0.5 * (1 - np.tanh(z / 2))


def phi_from_derivative(dphi, phi0):
    c = np.concatenate([[0], np.cumsum((dphi[1:] + dphi[:-1]) / 2) * dx])
    return phi0 + c - c[len(x) // 2]


def phi_step(s):
    # chi_s(y) = sgn(y) theta(|y|-s): phi' = 1 - n_F(x-s) - n_F(x+s), phi(0) = 2 ln coth(s/2)
    return phi_from_derivative(1 - nF(x - s) - nF(x + s), 2 * np.log(1 / np.tanh(s / 2)))


def phi_conformal():
    # conformal bath, w = tanh(y/2): phi(x) = x coth(x/2), phi(0) = 2
    with np.errstate(invalid="ignore", divide="ignore"):
        p = x / np.tanh(x / 2)
    p[len(x) // 2] = 2.0
    return p


def H(g, phi):
    return 1 / mean(1 / (g + phi))


def Cb(g, phi):
    """Slope prefactor d(rate)/d(lambda k_B T) at elastic ratio g = Gamma_c/(pi lambda k_B T)."""
    if g == 0:
        return np.pi * H(0, phi)
    h = 1e-4 * g
    return np.pi * (H(g, phi) - g * (H(g + h, phi) - H(g - h, phi)) / (2 * h))


def Cb_field(g, phi):
    """Field-differential prefactor d(lambda*C_b)/d(lambda) at fixed Gamma_c."""
    h = 1e-3 * g
    return Cb(g, phi) - g * (Cb(g + h, phi) - Cb(g - h, phi)) / (2 * h)


bdial = lambda Iw: 2 * (1 + 3 * Iw / np.pi ** 2)
zeta3 = 1.2020569031595942

print("== limits ==")
pc = phi_conformal()
Iw_c = np.pi ** 2 / 6  # int_0^inf y (1 - tanh(y/2)) dy
s0 = -np.log((3 - np.sqrt(5)) / 2)
pg = phi_step(s0)
Iw_g = s0 ** 2 / 2
print("conformal: clean C_b = %.3f  Q_dial = %.3f  (2 pi^3/21 zeta(3) = %.3f)" % (np.pi / mean(1 / pc), np.pi / mean(1 / pc) / bdial(Iw_c), 2 * np.pi ** 3 / 21 / zeta3))
print("conformal: dirty C_b = %.3f (pi^3/4 = %.3f)  Q_dial = %.3f (pi^3/12 = %.3f)" % (np.pi * mean(pc), np.pi ** 3 / 4, np.pi * mean(pc) / bdial(Iw_c), np.pi ** 3 / 12))
print("golden gap s0 = %.4f: clean C_b = %.3f Q_dial = %.3f | dirty C_b = %.3f Q_dial = %.3f" % (
    s0, np.pi / mean(1 / pg), np.pi / mean(1 / pg) / bdial(Iw_g), np.pi * mean(pg), np.pi * mean(pg) / bdial(Iw_g)))

print("\n== conformal bath between the limits (Gamma_c/<Gamma_in>) ==")
pm = mean(pc)
for r in [0.5, 1, 2, 4, 6, 10, 20, 100]:
    g = r * pm
    print("ratio %5g: C_b = %.3f  field-differential C_b = %.3f  Q_dial = %.3f" % (r, Cb(g, pc), Cb_field(g, pc), Cb_field(g, pc) / bdial(Iw_c)))

print("\n== dirty-limit ceiling over step mixtures with zero floor ==")
ss = np.concatenate([np.linspace(0.05, 0.96, 200), np.linspace(s0, 8, 400)])
P = np.array([mean(phi_step(s)) for s in ss])
cp = -2 * np.log(1 - np.exp(-ss)) - ss
Iw = ss ** 2 / 2
best = (0, None)
for i in np.where(cp > 1e-12)[0]:
    for j in np.where(cp <= 0)[0]:
        p = -cp[j] / (cp[i] - cp[j])
        v = np.pi * (p * P[i] + (1 - p) * P[j]) / bdial(p * Iw[i] + (1 - p) * Iw[j])
        if v > best[0]:
            best = (v, (ss[i], ss[j], p))
ok = cp <= 0
q = np.pi * P / bdial(Iw)
print("single steps with c' <= 0: max Q_dial = %.3f at s = %.3f" % (q[ok].max(), ss[ok][q[ok].argmax()]))
print("zero-floor pairs: max Q_dial = %.3f at s = %.3f, %.3f (weight %.3f on the first)" % (best[0], *best[1]))

print("\n== device D3: R_el / R_in below 10 K ==")
a, D0 = 3.4, 0.129           # slope law a(1 + D^2/D0^2), Ohm/K and V/nm (09_slope_law.py)
Rel = (0.61e3, 0.65e3)        # elastic offsets, Ohm (06_four_parameter_law.py)
for D in [0.10, 0.38]:
    s = a * (1 + D ** 2 / D0 ** 2)
    for T in [5, 10]:
        print("D = %.2f V/nm, T = %2d K: R_in = %5.0f Ohm, R_el/R_in = %4.1f-%4.1f" % (D, T, s * T, Rel[0] / (s * T), Rel[1] / (s * T)))
