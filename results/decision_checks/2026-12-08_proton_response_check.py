"""DEVELOPMENT check (not registered, no classifier): is our Geant4 proton energy response on the AMS electron-calibrated scale
compatible with the AMS 400 GeV beam-test protons (Vagelli Fig 4.18 right; Crespo Fig 5.47)?

Electron-equivalent energy: E_rec = k * E_vis / (1 - leak(f_last2)), with k and the leakage line fitted on normal-incidence
electrons only (the AMS 'last layers' idea, Adloff 2013 / Crespo Sec 5), then applied unchanged to protons.
"""
import numpy as np, json, sys
B='C:/Users/ASUS/ams-ecal-qml/data/'
def load(p):
    f=np.load(B+p+'/events.npz'); g=f['readout_grid_mev'].astype(float)/1e3
    return g, f['truth_occurred'], f['truth_depth_x0'], f['truth_pi0_gamma_energy_mev']/1e3
el={}
for e in (200,400,800): el[e]=load(f'geant4_highenergy_pilot_electron/pilot/E{e}GeV')[0]
for e in (50,100): el[e]=np.load(B+f'geant4_electron_sample/baseline/E{e}GeV/events.npz')['readout_grid_mev'].astype(float)/1e3
# fit: E_true/E_vis = a + b * f_last2 (linear, electrons, all energies)
X=[];Y=[];W=[]
for e,g in el.items():
    v=g.sum((1,2)); f2=g[:,16:].sum((1,2))/v
    X.append(f2);Y.append(e/v);W.append(np.full(len(v),1/len(v)))
X=np.concatenate(X);Y=np.concatenate(Y);W=np.concatenate(W)
A=np.vstack([np.ones_like(X),X]).T; sw=np.sqrt(W)[:,None]
a,b=np.linalg.lstsq(A*sw,Y*sw[:,0],rcond=None)[0]
def rec(g):
    v=g.sum((1,2)); f2=np.where(v>0,g[:,16:].sum((1,2))/np.where(v>0,v,1),0)
    return v*(a+b*f2), v*a0, f2
a0=np.mean([np.median(e/g.sum((1,2))) for e,g in el.items()])
out={'fit':{'a':a,'b':b,'a0_no_leak_correction':a0},'electrons':{},'protons':{}}
for e,g in el.items():
    r,_,f2=rec(g); out['electrons'][e]=dict(n=len(r),median_ratio=float(np.median(r)/e),rel_sd=float(r.std()/r.mean()),f_last2=float(np.median(f2)))
    X_=f2
fmax=max(np.percentile((g[:,16:].sum((1,2))/g.sum((1,2))),99) for g in el.values())
for e in (500,1000,2000):
    g,occ,dep,pi0=load(f'geant4_highenergy_pilot_proton/pilot/E{e}GeV')
    r,r0,f2=rec(g); rcap=g.sum((1,2))*(a+b*np.minimum(f2,fmax))
    q=lambda x:[round(float(np.percentile(x,p)),3) for p in (5,25,50,75,95)]
    d=dict(n=len(r),frac_interacting=float(occ.mean()),
      mean_all_leakcorr=float(r.mean()/e),mean_all_capped=float(rcap.mean()/e),mean_all_nocorr=float(r0.mean()/e),
      interacting_leakcorr_q=q(r[occ]/e),interacting_capped_q=q(rcap[occ]/e),interacting_nocorr_q=q(r0[occ]/e),
      f_last2_interacting_median=float(np.median(f2[occ])))
    h,ed=np.histogram(r[occ]/e,bins=np.arange(0,1.55,0.1)); d['hist_leakcorr_interacting_0p1']=h.tolist()
    h,ed=np.histogram(rcap[occ]/e,bins=np.arange(0,1.55,0.1)); d['hist_capped_interacting_0p1']=h.tolist()
    early=occ&(dep<5); d['early_interacting_lt5X0']=dict(n=int(early.sum()),leakcorr_q=q(r[early]/e),capped_q=q(rcap[early]/e))
    out['protons'][e]=d
out['f_last2_electron_p99_max']=float(fmax)
json.dump(out,open(sys.argv[1],'w'),indent=1,default=float); print(json.dumps(out,indent=1,default=float))
