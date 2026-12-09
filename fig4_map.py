"""Fig. 4: (beta, eta) map with the Dirac carriers of device D3 moving up with D.
An earlier version drew eta_d(0)=0.012 'for illustration', which omits the factor Y: eta_d = gamma_bd*Y*lam_f/B = Y (N_d/N_f)/b.
Here eta_d = Q_d / C_b with Q_d from the Kadowaki-Woods estimate (outputs/kw_dial_numbers.json, from kw_dial.py) and the flat band
drawn as conformal (beta = 2, C_b = 2 pi^3/7 zeta(3) = 7.37) for illustration."""
import json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, scienceplots  # noqa
plt.style.use(['science','no-latex']); plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':6.5})
here=os.path.dirname(os.path.abspath(__file__))
k=json.load(open(os.path.join(here,'outputs','kw_dial_numbers.json')))
Cb=2*np.pi**3/(7*1.2020569031595942); bf=2.0
etas=np.array(k['Q_d'])/Cb; Ds=np.array(k['D'])
fig,ax=plt.subplots(figsize=(3.4,2.7))
b=np.linspace(1.2,6,200); e=np.logspace(-4.8,0.2,300); B,E=np.meshgrid(b,e); Qm=3.6*B*E
cs=ax.contour(B,E,Qm,levels=[0.001,0.01,0.1,1,4.91,15],colors='0.6',linewidths=0.5,linestyles='--')
ax.clabel(cs,fmt=lambda v:f'Q={v:g}',fontsize=5.5)
ax.plot(2,2/3,'*',color='C2',ms=7,label='conformal bath, own electrons')
QD=np.pi**3/(21*1.2020569031595942)*2
y=np.array(k['y']); Bf={int(r):v for r,v in k['Bf'].items()}
eta=lambda r: y/(Bf[r]+(y-y[0])/QD)/Cb
lo,hi=eta(300),eta(30)
ax.fill_between([bf-0.12,bf+0.12],[lo[0]]*2,[hi[-1]]*2,color='C0',alpha=0.3,lw=0,label=r'Dirac carriers of D3, $D=0\to0.38$ V/nm (estimate)')
ax.plot([bf]*len(Ds),etas,'-',color='C0',lw=0.8)
ax.annotate('',xy=(bf,hi[-1]*2.2),xytext=(bf,hi[-1]*1.05),arrowprops=dict(arrowstyle='-|>',color='C0',lw=0.8))
ax.set_yscale('log'); ax.set_ylim(2e-5,1.5); ax.set_xlim(1.2,6)
ax.set_xlabel(r'$\beta$ (bath slowness, inherited from the flat band)'); ax.set_ylabel(r'$\eta$ (share of the logarithm)')
ax.legend(loc='center right',bbox_to_anchor=(1,0.62),frameon=True,framealpha=0.9)
fig.savefig(os.path.join(here,'figures','fig4_map.pdf')); fig.savefig(os.path.join(here,'figures','fig4_map.png'),dpi=300)
print('eta_d:',dict(zip(Ds.round(2),etas)));print('band',lo[0],hi[-1])
