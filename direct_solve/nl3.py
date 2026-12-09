import numpy as np, solve, nonlin, json
EF, Lam, Delta = 20.0, 200.0, 19.0
M = solve.Model('conformal', Delta=Delta, Lam=Lam)
out={}
for V2 in [36.0, 108.0]:
    Y=V2/Delta**2; Bref=np.pi**2*Y*M.lam*1.0   # N0=1 units: O(V^2) prediction b_dial*gamma*lam_d, gamma=pi^2/3 N0
    rows=[]
    for T in [0.05,0.1,0.2,0.4,0.8]:
        h=0.05; ks=np.arange(-3,4); Ts=T*np.exp(ks*h)
        NL=np.array([nonlin.parts(M,V2,t,EF,Lam)[1] for t in Ts])
        p=np.polynomial.polynomial.polyfit(ks*h,NL,6)
        d=[np.polynomial.polynomial.polyval(0,np.polynomial.polynomial.polyder(p,m)) for m in range(4)]
        O,O1,O2,O3=d
        CT=-(O2-O1)/T**2; dCT=-((O3-O2)-2*(O2-O1))/T**2   # d(C/T)/dlnT
        rows.append((T,CT/Bref,-dCT/Bref)); print(f"Y={Y:.2f} T={T}: (C/T)_NL/B={CT/Bref:+.2e}  local log coeff ratio B_NL/B={-dCT/Bref:+.2e}",flush=True)
    out[Y]=rows
json.dump({str(k):v for k,v in out.items()},open('nl3.json','w'))
