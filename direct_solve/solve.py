"""Direct, all-orders-in-V solve of Dirac carriers hybridized with a flat band
whose self-energy comes from an independent local bath. No use of b_dial=2b,
of the |Sigma_f|<<Delta expansion, or of O(V^2) truncation.

Model (per Dirac momentum k): d_k (flat DOS N_d on [-Lam,Lam]) couples with V/sqrt2
to two flat levels f_+-  at +-Delta; f has local self-energy Sigma_f from a fixed
(independent) bath:  rho_Sigma(eps) = -Im Sigma_f/pi = (lam/2)[ |eps| theta(wc-|eps|)
+ T (phi(eps/T) - |eps|/T) ].  Phi linear in G_f => Omega = -T Tr ln(-G^-1) exactly.
DeltaOmega(V,T) = -T N_d sum_n [L(z-V^2 g_f) - L(z)], L(a)=(a+Lam)ln(a+Lam)-(a-Lam)ln(a-Lam).
Transport: Sigma_d(w) = V^2 g_f(w) exactly; rate 2/<1/Gamma>, Gamma = -Im Sigma_d.
"""
import numpy as np, sys, json
from scipy import integrate, special

# ---- bath shapes phi(x) ----
def phi_conf(x):
    x = np.asarray(x, float); out = np.empty_like(x)
    small = np.abs(x) < 1e-6
    out[small] = 2.0 + x[small]**2/6
    xs = x[~small]; out[~small] = xs/np.tanh(xs/2)
    return out
S0 = 2*np.log((1+np.sqrt(5))/2)
def phi_step(x, s=S0):
    x = np.asarray(x, float)
    return (2*np.log(1/np.tanh(s/2)) + x
            - (np.logaddexp(0, s) - np.logaddexp(0, s - x))
            - (np.logaddexp(0, -s) - np.logaddexp(0, -s - x)))
SHAPES = {'conformal': phi_conf, 'step_s0': phi_step}

# ---- precomputed scaling functions of x ----
def make_tables(phi):
    ex = lambda u: phi(np.array([u]))[0] - abs(u)
    # Matsubara thermal piece h(x) = int_0^inf (phi(u)-u)/(x^2+u^2) du
    def h(x):
        return integrate.quad(lambda u: ex(u)/(x*x+u*u), 0, 80, limit=400)[0]
    # real-axis thermal Hilbert piece H(x) = P int (phi(u)-|u|)/(x-u) du
    def H(x):
        f = lambda u: ex(u)
        a, b = -80.0, 80.0
        if abs(x) >= 79: 
            return integrate.quad(lambda u: f(u)/(x-u), a, b, limit=400)[0]
        # quad cauchy weight computes P int f(u)/(u-x)
        return -integrate.quad(f, a, b, weight='cauchy', wvar=x, limit=400)[0]
    xg = np.linspace(-60, 60, 2401)
    Hg = np.array([H(x) for x in xg])
    return h, xg, Hg

class Model:
    def __init__(self, shape, lam=1.0, Delta=19.0, Lam=400.0, wc=100.0, Nd=None):
        self.phi = SHAPES[shape]; self.lam=lam; self.Delta=Delta; self.Lam=Lam; self.wc=wc
        self.Nd = 1/(2*Lam) if Nd is None else Nd
        self.h, self.xg, self.Hg = make_tables(self.phi)
        self._hcache = {}
        # c' floor and own-channel numbers from the formulas (for comparison only)
    def hn(self, nmax):
        if nmax not in self._hcache:
            # h(x_n) for n=0..nmax: exact quad for n<2000, asymptotic beyond
            n = np.arange(nmax+1); x = (2*n+1)*np.pi
            out = np.empty(nmax+1)
            m = min(nmax+1, 2000)
            out[:m] = [self.h(xx) for xx in x[:m]]
            if nmax+1 > m:
                mom0 = integrate.quad(lambda u: self.phi(np.array([u]))[0]-u, 0, 80, limit=400)[0]
                out[m:] = mom0/x[m:]**2
            self._hcache[nmax] = out
        return self._hcache[nmax]
    def sigma_mats(self, T, W):
        nmax = int(W/(2*np.pi*T)); n = np.arange(nmax+1); w = (2*n+1)*np.pi*T
        S = -1j*w*self.lam*(0.5*np.log1p(self.wc**2/w**2) + self.hn(nmax))
        return w, S
    def gf(self, z, S):
        D = self.Delta
        return 0.5*(1/(z-D-S) + 1/(z+D-S))
    def L(self, a):
        Lm = self.Lam
        return (a+Lm)*np.log(a+Lm) - (a-Lm)*np.log(a-Lm)
    def dOmega(self, V2, T, W=4e4):
        w, S = self.sigma_mats(T, W); z = 1j*w
        g = self.gf(z, S)
        term = self.L(z - V2*g) - self.L(z)
        tot = 2*np.real(term).sum()
        # tail: term ~ -V2 g L'(z) ~ a/w^2 ; estimate a from last point, add analytic tail
        a = np.real(term[-1])*w[-1]**2
        N = len(w)
        tail = 2*a/(2*np.pi*T)**2 * special.polygamma(1, N+0.5)
        return -T*self.Nd*(tot + tail)
    # real axis
    def sigma_real(self, w, T):
        x = w/T; lam=self.lam
        imS = -(np.pi/2)*lam*(np.abs(w)*(np.abs(w)<self.wc) + T*(self.phi(x)-np.abs(x)))
        with np.errstate(divide='ignore'):
            reS0 = -(lam/2)*w*np.log(np.abs((self.wc**2-w**2)/w**2))
        reS0 = np.where(w==0, 0.0, reS0)
        reS = reS0 + (lam/2)*T*np.interp(x, self.xg, self.Hg)
        return reS + 1j*imS
    def rate(self, V2, T, Gc=0.0):
        x = np.linspace(-40, 40, 8001); w = x*T
        S = self.sigma_real(w, T)
        Gam = Gc + V2*(-np.imag(self.gf(w+0j, S)))
        wt = 1/(4*np.cosh(x/2)**2)
        inv = np.trapezoid(wt/Gam, x)
        return 2/inv

def run(shape, V2s, Ts, **kw):
    M = Model(shape, **kw)
    res = {'shape': shape, 'params': dict(lam=M.lam, Delta=M.Delta, Lam=M.Lam, wc=M.wc), 'V2': list(V2s), 'T': list(Ts)}
    Om = np.array([[M.dOmega(V2, T) for T in Ts] for V2 in V2s])
    Rt = np.array([[M.rate(V2, T) for T in Ts] for V2 in V2s])
    res['Omega'] = Om.tolist(); res['rate'] = Rt.tolist()
    return M, res

if __name__ == '__main__':
    shape = sys.argv[1]
    V2s = [0.25, 1.0, 4.0, 16.0, 36.0, 64.0, 108.0]
    Ts = list(np.exp(np.linspace(np.log(0.05), np.log(2.0), 41)))
    M, res = run(shape, V2s, Ts)
    json.dump(res, open(f'out_{shape}.json','w'))
    print('done', shape)
