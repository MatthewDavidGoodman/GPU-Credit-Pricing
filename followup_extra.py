"""Second referee audit: conditional sensitivity, inverse pricing and fairer structural fit.
All private-loan parameters are scenario assumptions; no market calibration is claimed.
Run after the historical/refined pipeline from the project root.
"""
from pathlib import Path
import sys, itertools, numpy as np, pandas as pd
from dataclasses import replace
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm, chi2
P=Path(__file__).resolve().parent; O=P/'referee_results'; O.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'refined_analysis')); import refine as r
sys.path.insert(0,str(P/'market_calibration')); import gpu_credit_curve_adapter as g
D=pd.Timestamp('2026-12-08'); snap=pd.read_csv(P/'market_calibration/data/sofr_curve.csv'); nn=np.array([r.yr(D,x) for x in snap.date]); zz=snap.discount_factor.to_numpy(); DF=lambda t:r.discount(t,nn,zz)
curves=pd.read_csv(P/'results/extension/normalized_collateral_curves.csv').set_index('month'); M=36; dt=1/12; t=np.arange(1,M+1)*dt; mid=t-dt/2; B=1-np.arange(M)/M; theta=.35
rf=(1-np.sum(DF(t)/M))/np.sum(DF(t)*B*dt)
# A synthetic par CDS target is stripped with the same OIS curve as the payoffs.
h=[]
for j,(T,quote) in enumerate(zip(g.ENDS,g.QUOTES)):
    z=np.arange(round(4*T)+1)/4; a,b=z[:-1],z[1:]; u=(a+b)/2
    def obj(x):
        s0=g.survival(a,g.ENDS[:j+1],np.r_[h,x]); s1=g.survival(b,g.ENDS[:j+1],np.r_[h,x]); dp=s0-s1
        A=np.sum((b-a)*(DF(b)*s1+.5*DF(u)*dp)); L=.6*np.sum(DF(u)*dp)
        return L-quote/1e4*A
    h.append(brentq(obj,0,10,xtol=1e-13))
h=np.array(h); total=h[:3].sum(); pd3=1-np.exp(-total)
shapes={'back_loaded':h[:3],'flat':np.repeat(total/3,3),'front_loaded':h[:3][::-1]}
# Pathwise cash flows; paired delta-method SE conditional on fitted monthly intensity scales.
def pv_components(cfg,st,chip, haircut=.2, knot=1.,sigma=None,reported=False,theta_c=theta, parent=None, good=.9,bad=0.):
    s=cfg.sigma if sigma is None else sigma; f=curves[chip].to_numpy().copy(); f[-1]*=knot
    V=1/.8 if not reported else g.LOANS[chip]['collateral']/g.LOANS[chip]['principal']; cap=.75 if not reported else g.LOANS[chip]['cap']/g.LOANS[chip]['principal']
    n=cfg.paths; principal=np.zeros(n); ann=np.zeros(n); cdsann=np.zeros(n); rec=np.zeros((4,n)); loss=np.zeros((4,n)); annual=np.zeros(3)
    for k,(S,dp,W,U) in enumerate(st['states']):
        u=mid[k]; C=V*np.exp(np.interp(u,[0,1,2,3],np.log(f)))*np.exp(-s*cfg.rho*theta_c*u-.5*s*s*u+s*(cfg.rho*W+np.sqrt(1-cfg.rho**2)*U)); sale=(1-haircut)*C; lim=np.minimum(B[k],sale); deficiency=B[k]-lim; stress=W<-.75
        frac=np.where(stress,.25,.9)
        if parent is not None:
            ps,pp,_,_=parent['states'][k]; sm=np.sqrt(ps*(ps+pp)); frac=good*sm+bad*(1-sm)
        runoff=1-u/3; warranty=np.minimum.reduce([deficiency,np.full(n,cap*runoff),.8*np.maximum(.75*V*runoff-sale,0)])*(~stress)
        R=np.array([lim,lim+frac*deficiency,lim+warranty,lim+warranty+frac*(deficiency-warranty)])
        rec+=DF(u)*dp*R; loss+=DF(u)*dp*(B[k]-R); annual[k//12]+=np.mean(DF(u)*dp*deficiency)
        principal+=DF(t[k])*S/M; ann+=DF(t[k])*S*B[k]*dt; cdsann+=B[k]*dt*(DF(t[k])*S+.5*DF(u)*dp)
    numerator=1-principal-rec; c=numerator.mean(axis=1)/ann.mean(); influence=(numerator-c[:,None]*ann)/ann.mean()*1e4
    F=V*f[-1]*np.exp(-s*cfg.rho*theta_c*3); K=.35*V; vol=s*np.sqrt(3); d1=(np.log(F/K)+.5*vol**2)/vol; d2=d1-vol
    put=DF(3)*(K*norm.cdf(-d2)-F*norm.cdf(-d1))/V*100
    return dict(spreads=(c-rf)*1e4, se=influence.std(axis=1,ddof=1)/np.sqrt(n), influence=influence,cds=loss.mean(axis=1)/cdsann.mean()*1e4,put=put,annual=annual*100,ann=ann.mean(),pvp=principal.mean(),rec=rec.mean(axis=1))
base=g.Scenario(paths=40000,seed=431,beta=.4)

# Additional inverse and dependence tests.
# Operating coupon inverse at stated contractual debt service; report discrete-root residuals.
import operating_scenarios as op
rows=[]
for chip in g.LOANS:
 for structure in ['Limited','Combined']:
  if chip=='B300' and structure=='Combined':continue
  def eval_theta(theta):
   rr,_=op.calc(chip,theta,n=40000); return next(x for x in rr if x['structure']==structure)
  a,b=0.,3.; za,zb=eval_theta(a),eval_theta(b)
  if (za['price_at_reference_coupon']-100)*(zb['price_at_reference_coupon']-100)>0:
   rows.append([chip,structure,np.nan,np.nan,np.nan,za['price_at_reference_coupon'],zb['price_at_reference_coupon']]);continue
  for i in range(18):
   mid0=(a+b)/2; z=eval_theta(mid0)
   if z['price_at_reference_coupon']>100:a=mid0
   else:b=mid0
  root=(a+b)/2; z=eval_theta(root); rows.append([chip,structure,root,z['PD'],z['price_at_reference_coupon']-100,za['price_at_reference_coupon'],zb['price_at_reference_coupon']])
pd.DataFrame(rows,columns=['chip','structure','theta_implied','PD3','price_residual','price_theta0','price_theta3']).to_csv(O/'followup_operating_inverse.csv',index=False)
# Sampling errors for the operating baseline (conditional on inputs).
baseop=[]
for chip in g.LOANS:
 for th in [0.,.35,.7]:
  rr,_=op.calc(chip,th,n=40000);baseop.extend(rr)
pd.DataFrame(baseop).to_csv(O/'followup_operating_se.csv',index=False)
# Joint threshold coupling: project and parent share the systemic Brownian factor; mixture of
# independent and shared uniform default thresholds. Conditional marginal default distributions preserved.
cs=pd.read_csv(P/'refined_analysis/results/dated_snapshot_cds.csv'); ce=cs['T'].to_numpy(); ch=cs.hazard.to_numpy(); st=g.q_states(base,h); z=pv_components(base,st,'B200'); rows=[]
for bp in [0.,.4,.8,1.2]:
 parent=g.q_states(replace(base,beta=bp),ch,ce); fp=1-st['states'][-1][0]; fg=1-parent['states'][-1][0]; pp=fp.mean(); pg=fg.mean()
 for eta in [0.,.25,.5,1.]:
  joint=((1-eta)*fp*fg+eta*np.minimum(fp,fg)).mean(); corr=(joint-pp*pg)/np.sqrt(pp*(1-pp)*pg*(1-pg)); pv=0.;
  for k,((S,dp,W,U),(Sg,dpg,_,_)) in enumerate(zip(st['states'],parent['states'])):
   u=mid[k]; f=np.exp(np.interp(u,[0,1,2,3],np.log(curves['B200'].to_numpy()))); C=f/.8*np.exp(-base.sigma*base.rho*theta*u-.5*base.sigma**2*u+base.sigma*(base.rho*W+np.sqrt(1-base.rho**2)*U)); R=np.minimum(B[k],.8*C); deficiency=B[k]-R
   F0=1-S-dp; F1=1-S; Fg=1-np.sqrt(Sg*(Sg+dpg)); both=(1-eta)*dp*(1-Fg)+eta*np.maximum(F1-np.maximum(F0,Fg),0.)
   # zero collectibility on parent default, 90% of deficiency if solvent
   pv+=DF(u)*np.mean(dp*R+.9*both*deficiency)
  spread=((1-z['pvp']-pv)/z['ann']-rf)*1e4; rows.append([bp,eta,corr,pg,spread,z['spreads'][0]])
pd.DataFrame(rows,columns=['parent_beta','shared_threshold_weight','joint_default_corr','parent_PD3','guaranteed_bp','limited_bp']).to_csv(O/'followup_guarantor.csv',index=False)
print(pd.read_csv(O/'followup_operating_inverse.csv').to_string(index=False));print(pd.read_csv(O/'followup_guarantor.csv').to_string(index=False))
# Recompute dependence grid on the internally consistent OIS-stripped synthetic target.
dep=[]
for beta in [0.,.4,.8,1.2]:
 cfg=replace(base,beta=beta); st=g.q_states(cfg,h); z=pv_components(cfg,st,'B200'); s=st['states'][-1][0]; pdq=1-s.mean(); coll=curves['B200'].iloc[-1]/.8*np.exp(-cfg.sigma*cfg.rho*theta*3-.5*cfg.sigma**2*3+cfg.sigma*(cfg.rho*st['W']+np.sqrt(1-cfg.rho**2)*st['U'])); corr=np.mean((1-s-pdq)*(coll-coll.mean()))/(np.sqrt(pdq*(1-pdq))*coll.std());dep.append([beta,np.sqrt(np.expm1(3*beta*beta)),corr,pdq,z['spreads'][0],z['se'][0]])
pd.DataFrame(dep,columns=['beta','CV_3Y','default_collateral_corr','PD3','B200_bp','MC_SE_bp']).to_csv(O/'followup_dependence.csv',index=False)
# Additional diagnostic to distinguish no bracket from numerical failure in coupon hazard inversion.
rows=[]
for chip in g.LOANS:
 for scale in [.1,1,3,6,10,15,20,25,30]:
  try:
   cfg=replace(base,paths=20000); z=pv_components(cfg,g.q_states(cfg,h*scale),chip,reported=True); rows.append([chip,scale,1-g.survival(3,g.ENDS,h*scale),z['spreads'][0],z['spreads'][3],'ok'])
  except ValueError as err:rows.append([chip,scale,np.nan,np.nan,np.nan,str(err)])
pd.DataFrame(rows,columns=['chip','scale','PD3','Limited_bp','Combined_bp','status']).to_csv(O/'followup_inverse_diagnostic.csv',index=False)
