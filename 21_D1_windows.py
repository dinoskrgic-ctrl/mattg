"""Device D1 (Appendix D): Window and reference-temperature robustness of the D1 collapse (raw colour-map data, no smoothing),
and the T of the resistance maximum in D1. Input: data/S4_D1_nu*.csv digitized from Supplemental Fig. S4 of Zhang et al. (colour map)."""
import numpy as np, os
from scipy.optimize import least_squares
h=os.path.dirname(os.path.abspath(__file__)); Ds=np.array([0,0.1,0.2,0.3])
for nu in (2.3,2.4,2.5):
    a=np.loadtxt(os.path.join(h,'data',f'S4_D1_nu{nu}.csv'),delimiter=',')
    for (Tref,lo,hi) in [(8,10,30),(10,12,26),(12,14,32),(12,14,44),(15,18,40),(20,22,44)]:
        Tg=np.arange(lo,hi+0.1,1.0); M=[]
        for D in Ds:
            b=a[a[:,0]==D]; o=np.argsort(b[:,1]); g=np.interp(np.r_[Tref,Tg],b[o,1],b[o,2]); M.append(g[1:]-g[0])
        M=np.array(M); U,sv,Vt=np.linalg.svd(M); W=np.abs(U[:,0]*sv[0]); W/=W[0]; r=[]
        for p in (1,2):
            def fr(q):
                w=Ds**p+abs(q[0])**p; G=(w@M)/(w@w); return (M-np.outer(w,G)).ravel()
            b=min((least_squares(fr,[x]) for x in [0.03,0.08,0.13,0.2]),key=lambda z:z.cost); r.append((abs(b.x[0]),1e3*np.sqrt(np.mean(b.fun**2))))
        print(f'nu {nu} ref {Tref} K window {lo}-{hi} K  W/W0 {np.round(W,2)}  p=1: D0 {r[0][0]:.3f} rms {r[0][1]:.0f} Ohm | p=2: D0 {r[1][0]:.3f} rms {r[1][1]:.0f} Ohm')
    tm=[]
    for D in Ds:
        b=a[a[:,0]==D]; k=(b[:,1]>15)&(b[:,1]<b[:,1].max()-1); tm.append(f'D={D}: T_max {b[k][np.argmax(b[k][:,2]),1]:.0f} K, R_max {b[k][:,2].max():.2f} kOhm')
    print('   ',' ; '.join(tm),' (D = 0 panel ends at 50 K, so its T_max is the panel edge)')
