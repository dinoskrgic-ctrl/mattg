"""Size of the beyond-O(V^2) part of the field-induced free energy, with a Dirac
cone DOS N(xi) = N0 (1 + xi/EF) on [-EF, Lam] (Dirac point at -EF).
Exact per-k:  dOmega = -T sum_n Tr ln[1 - V^2 g_f G_d]  ->  -T sum 2Re[ I(z-u) - I(z) ],
I(a) = int N ln(a - xi),  u = V^2 g_f(z).  Split: linear = -u I'(z); rest = nonlinear."""
import numpy as np, solve
from scipy import special
def F(t, a, EF):
    return (1+a/EF)*(t*np.log(t)-t) - (t*t*np.log(t)/2 - t*t/4)/EF
def I(a, EF, Lam):  return F(a+EF, a, EF) - F(a-Lam, a, EF)
def Ip(a, EF, Lam): return (1+a/EF)*np.log((a+EF)/(a-Lam)) - (Lam+EF)/EF
def parts(M, V2, T, EF, Lam, W=2e4):
    w, S = M.sigma_mats(T, W); z = 1j*w; u = V2*M.gf(z, S)
    lin = -u*Ip(z, EF, Lam)
    Ipp = np.log((z+EF)/(z-Lam))/EF + (1+z/EF)*(1/(z+EF) - 1/(z-Lam))
    nl = 0.5*u*u*Ipp   # leading beyond-linear term
    def summ(t):
        tot = 2*np.real(t).sum(); a = np.real(t[-1])*w[-1]**2
        return tot + 2*a/(2*np.pi*T)**2*special.polygamma(1, len(w)+0.5)
    return -T*summ(lin), -T*summ(nl)
def fitB(T, Om):
    L=np.log(T); X=np.stack([np.ones_like(T),T,T**2,T**2*L,T**3,T**3*L,T**4,T**4*L],1)
    sc=np.abs(X).max(0); c=np.linalg.lstsq(X/sc,Om,rcond=None)[0]/sc
    return 2*c[3], np.sqrt(np.mean((X@c-Om)**2))
if __name__=='__main__':
    EF, Lam = 20.0, 200.0
    M = solve.Model('conformal', Delta=19.0, Lam=Lam)
    T = np.exp(np.linspace(np.log(0.02), np.log(0.25), 40))
    for V2 in [10.8, 36.0, 108.0]:
        P = np.array([parts(M, V2, t, EF, Lam) for t in T])
        Bl, rl = fitB(T, P[:,0]); Bn, rn = fitB(T, P[:,1])
        Y = V2/19**2
        # reference: O(V^2), Delta->inf, flat DOS N0 at E_F: B = 3*(pi^2/3) N0 Y lam
        print(f"Y={Y:.3f}  B_lin/(pi^2 N0 Y)={Bl/(np.pi**2*Y):.4f} (expect ~1)  B_nonlin/B_lin={Bn/Bl:+.2e}  rms {rl:.1e} {rn:.1e}", flush=True)
