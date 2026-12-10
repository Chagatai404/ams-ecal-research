"""DEVELOPMENT check (not registered, electrons only, no classifier): our realistic-regime Geant4 electrons at 80-100 GeV against the
ISS/AMS-MC peak positions read by eye from Vagelli Fig 4.17 (PDF p.100). Truth energy and truth axis are used; scintillator level,
no photoelectrons, no saturation, no material above the ECAL, no zero suppression (a threshold scan is shown)."""
import numpy as np, json, sys, yaml
B='C:/Users/ASUS/ams-ecal-qml/data/'
sys.path.insert(0,'C:/Users/ASUS/ams-ecal-qml/src')
f=np.load(B+'geant4_realistic_regime_pilot_electron/pilot/E50GeV/events.npz')
E=f['primary_energy_gev'];g=f['readout_grid_mev'].astype(float);th=f['primary_theta_rad'];ph=f['primary_phi_rad']
x0=f['entry_x_mm'];y0=f['entry_y_mm']
print('band',E.min(),E.max(),'theta max deg',np.degrees(th).max())
from ams_ecal.multiscale_estimators import realistic_regime_analysis as rra
import inspect
mx=None
for n in dir(rra):
    if 'measures' in n.lower() or 'view' in n.lower(): print('helper',n)
sel=(E>=80)&(E<=100)
def stats(g,thr):
    g=np.where(g>=thr,g,0); tot=g.sum((1,2)); L=g.sum(2); idx=np.arange(72)
    f2=L[:,16:].sum(1)/tot
    pk=L.argmax(1)+1
    c=(g*idx).sum(2)/np.where(L>0,L,1)
    # per-view straight-line axis from layer centroids (energy weighted), views = superlayer parity
    lay=np.arange(18); view=(lay//2)%2
    ax=np.zeros_like(c)
    for v in (0,1):
        m=view==v
        for i in range(len(g)):
            w=np.sqrt(L[i,m]); ax[i,m]=np.polyval(np.polyfit(lay[m],c[i,m],1,w=w),lay[m])
    d=np.abs(idx[None,None,:]-ax[...,None])*9.0  # mm
    r3=(g*np.clip((30-(d-4.5))/9,0,1)).sum((1,2))/tot
    wid=np.sqrt((g*(d/9)**2).sum((1,2))/tot)
    q=lambda a:[round(float(np.percentile(a,p)),4) for p in (16,50,84)]
    return dict(n=len(g),last2=q(f2),peak_layer=q(pk),frac_3cm=q(r3),rms_width_cells=q(wid),occupied=q((g>0).sum((1,2))))
# fiducial: shower axis >= 50 mm inside the edges at front and back
zb=166.5; xb=x0+zb*np.tan(th)*np.cos(ph); yb=y0+zb*np.tan(th)*np.sin(ph)
fid=(np.abs(x0)<274)&(np.abs(y0)<274)&(np.abs(xb)<274)&(np.abs(yb)<274)
out={'vagelli_fig4.17_by_eye':{'last2 mode ISS/MC':'~0.043/0.043','peak position mode (cell units) ISS/MC':'~8.9/8.8','fraction within 3 cm mode ISS/MC':'~0.967/0.969','lateral width mode ISS/MC (their definition)':'~4.3/4.1'}}
for thr in (0.0,0.5,1.0,2.0): out[f'ours_thr_{thr}MeV_scint']=stats(g[sel&fid],thr)
print(json.dumps(out,indent=0)); json.dump(out,open(sys.argv[1],'w'),indent=1)
