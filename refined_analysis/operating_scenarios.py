"""Generation-specific operating scenarios and equivalent-measure P/Q bridge.
No measured borrower utilization, receipt conversion, costs or project market risk premium.
"""
from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.optimize import brentq
from scipy.special import expit,logit
from scipy.interpolate import PchipInterpolator
from refine import ROOT,P,OUT,discount,surv,yr
N=40000; M=36; DT=1/12; seed=431; rho=.65; sigc=.3743
rng=np.random.default_rng(seed); W=np.cumsum(rng.standard_normal((N,M))*np.sqrt(DT),axis=1); U=np.cumsum(rng.standard_normal((N,M))*np.sqrt(DT),axis=1); Z=np.cumsum(rng.standard_normal((N,M))*np.sqrt(DT),axis=1)
t=np.arange(1,M+1)*DT; mid=t-DT/2
loans=pd.read_csv(P/'data/07_loan_registry_verified.csv').dropna(subset=['principal_usd']).set_index('gpu'); quotes=pd.read_csv(P/'results/extension/peer_quote_statistics.csv').set_index('chip'); curves=pd.read_csv(P/'results/extension/normalized_collateral_curves.csv').set_index('month'); snap=pd.read_csv(OUT/'dated_snapshot_cds.csv'); ends=snap['T'].to_numpy();haz=snap.hazard.to_numpy(); d=pd.Timestamp('2026-12-08'); df=pd.read_csv(P/'market_calibration/data/sofr_curve.csv');nn=np.array([yr(d,x) for x in df.date]);zz=df.discount_factor.to_numpy();DF=lambda u:discount(u,nn,zz)
# Hypothetical CRWV-like parent's conditional Q survival, fitted to observed marginal curve.
parent=np.ones(N); ps=[]; err=[]
for k in range(M):
 w=0 if k==0 else W[:,k-1]; multiplier=np.exp(-.8*w-.5*.8**2*k*DT);target=surv(t[k],ends,haz);a=brentq(lambda a:np.mean(parent*np.exp(-a*multiplier*DT))-target,0,100);parent*=np.exp(-a*multiplier*DT);ps.append(parent.copy());err.append(abs(parent.mean()-target))
ps=np.asarray(ps).T
# Commercial assumptions, not fitted; GPU power rating used as scenario ceiling.
kw={'H200':.7,'B200':1.0,'B300':1.1}; decline=.20; uvol=.35; receipt=.9; eprice=.09; pue=1.25; fixed=200.; aux=.15; idle=.25

def calc(chip,theta=0.,util=.8,rate_decay=decline,haircut=.2,lag=0,elig='stress_excluded',schedule='two_points',n=N,independent=False,rental_sigma=None,contract_share=0.,offtake_hazard=0.,contract_months=36,coupon=None, reserve_coupon=None, collateral_shape="log_linear", collateral_sigma=None):
 f=loans.loc[chip];p=float(f.principal_usd);v=float(f.original_collateral_usd);count=int(f.gpu_count);cp=float(f.stated_rate) if coupon is None else float(coupon);rent=float(quotes.loc[chip,'latest_quote']);sig=float(quotes.loc[chip,'annualized_quote_vol']) if rental_sigma is None else rental_sigma;B=p*(1-np.arange(M)/M);DS=p/M+cp*B*DT
 # dW^P=dW^Q-theta*dt. theta=0 is physical; theta>0 is conditional Q.
 w=W[:n]-theta*t;u=U[:n];z=Z[:n];factor=rho*w+np.sqrt(1-rho*rho)*u
 prices=rent*receipt*np.exp(np.log(1-rate_decay)*t-.5*sig**2*t+sig*factor)
 utilization=expit(logit(util)+uvol*(.6*w+.8*z))
 # Stylized capacity contract: constant committed receipts until counterparty default or expiration.
 trigger=np.random.default_rng(511).exponential(size=n); intensity=offtake_hazard*np.exp(-.6*np.c_[np.zeros(n),W[:n,:-1]]-.5*.6**2*np.r_[0,t[:-1]])
 active=(np.cumsum(intensity*DT,axis=1)<trigger[:,None])&(np.arange(M)[None,:]<contract_months)
 share=contract_share*active
 delivered=share*util+(1-share)*utilization
 energy=count*730*pue*eprice*(aux+kw[chip]*(idle+(1-idle)*delivered));cf=count*730*(share*util*rent*receipt+(1-share)*utilization*prices)-energy-count*fixed
 reserve_cap=(p/M+(cp if reserve_coupon is None else reserve_coupon)*B*DT)[:3].sum(); reserve=np.full(n,reserve_cap); alive=np.ones(n,bool); default=np.full(n,-1);dscr0=(count*730*util*rent*receipt-count*730*pue*eprice*(aux+kw[chip]*(idle+(1-idle)*util))-count*fixed)/DS[0]
 # Excess CFADS replenishes reserves only up to original required level; remaining excess is distributed.
 for k in range(M):
  bad=alive&(cf[:,k]+reserve<DS[k]);default[bad]=k;alive[bad]=False;reserve[alive]=np.clip(reserve[alive]+cf[alive,k]-DS[k],0,reserve_cap)
 ix=np.where(default>=0)[0];k=default[ix]; ti=t[k];recovery_t=np.minimum(ti+lag/12,3);lf=np.log(curves[chip].to_numpy()); mean=(np.exp(np.interp(recovery_t,[0,1,2,3],lf)) if collateral_shape=="log_linear" else np.exp(PchipInterpolator([0,1,2,3],lf)(recovery_t)) if collateral_shape=="smooth_knots" else np.exp(lf[-1]*recovery_t/3) if collateral_shape=="constant_decay" else None);
 if mean is None: raise ValueError("Unknown collateral shape")
 csig=sigc if collateral_sigma is None else collateral_sigma;krec=np.minimum(k+lag,M-1);coll=v*mean*np.exp(-.5*csig**2*recovery_t+csig*(rho*w[ix,krec]+np.sqrt(1-rho*rho)*U[ix,krec])); sale=(1-haircut)*coll*DF(recovery_t)/DF(ti);limited=np.minimum(B[k],sale);deficiency=B[k]-limited
 age=(pd.Timestamp('2026-07-15')-pd.Timestamp(f.disbursement_date)).days/365; cap0=float(f.initial_vsa_cap_usd);caps=float(f.snapshot_vsa_cap_usd)
 if schedule=='two_points': cap=np.interp(ti,[0,age,3],[cap0,caps,0])
 elif schedule=='linear':cap=cap0*(1-ti/3)
 else:cap=np.full(len(ix),caps)
 floor=.75*v*(1-ti/3);st=w[ix,k]<-.75; eligible=np.ones(len(ix),bool) if elig=='all' else (~st if elig=='stress_excluded' else np.zeros(len(ix),bool));warranty=np.minimum.reduce([deficiency,cap,.8*np.maximum(floor-sale,0)])*eligible
 # Guarantor recoverability: Q parent conditional survival from market; distressed payout fraction 25%, otherwise 90%.
 # If parent defaulted, zero collectible here; no independent counterparty recovery estimate.
 parent=ps[ix,k] if not independent else surv(ti,ends,haz);g=np.where(st,.25,.90)*parent
 rec={'Limited':limited,'Guarantee':limited+g*deficiency,'Warranty':limited+warranty,'Combined':limited+warranty+g*(deficiency-warranty)}
 # Conditional revaluation at trial coupon; coupon-consistent pricing regenerates defaults at each trial.
 alive_by=(default[:,None]<0)|(default[:,None]>np.arange(M));payment=alive_by.mean(axis=0);ann=np.sum(DF(t)*B*DT*payment);princip=np.sum(DF(t)*p/M*payment);rf=(p-np.sum(DF(t)*p/M))/np.sum(DF(t)*B*DT);riskann=ann+np.sum(DF(ti)*B[k]*DT)/n;rows=[]
 for name,r in rec.items():
  principal_path=alive_by @ (DF(t)*p/M); ann_path=alive_by @ (DF(t)*B*DT); rec_path=np.zeros(n); rec_path[ix]=DF(ti)*r
  loss=np.sum(DF(ti)*(B[k]-r))/n;rpv=np.sum(DF(ti)*r)/n;par=(p-princip-rpv)/ann if ann>0 else np.nan;rows.append(dict(chip=chip,theta=theta,util=util,trial_coupon=cp,decay=rate_decay,haircut=haircut,lag_months=lag,eligibility=elig,cap_schedule=schedule,structure=name,starting_dscr=dscr0,PD=np.mean(default>=0),PD_SE=np.sqrt(np.mean(default>=0)*(1-np.mean(default>=0))/n),EL_pct=100*loss/p,par_spread_bp=1e4*(par-rf),par_spread_SE_bp=1e4*np.std((p-principal_path-rec_path-par*ann_path)/ann,ddof=1)/np.sqrt(n),CDS_bp=1e4*loss/riskann,price_at_reference_coupon=100*(princip+rpv+cp*ann)/p,par_error=abs((princip+rpv+par*ann)/p-1),loss_given_default=float(np.sum(DF(ti)*(B[k]-r))/max(1,np.sum(DF(ti)*B[k])))))
 assert all(0<=r['loss_given_default']<=1 for r in rows);assert rows[3]['EL_pct']<=min(rows[1]['EL_pct'],rows[2]['EL_pct'])+1e-12
 return rows,default


if __name__=='__main__':
 from scipy.stats import chi2
 import itertools
 O=P/'referee_results';O.mkdir(exist_ok=True);rows=[];joint=[]
 for chip in ['H200','B200','B300']:
  for cs,of,cm in [(0.,0.,36),(.5,0.,36),(.5,.10,36),(.5,.10,24),(.9,.10,36)]:
   for rv in [None,.25]:
    ans,_=calc(chip,.35,contract_share=cs,rental_sigma=rv,offtake_hazard=of,contract_months=cm);rows.extend(dict(x,contract_share=cs,offtake_hazard=of,contract_months=cm,rental_sigma=rv if rv is not None else float(quotes.loc[chip,'annualized_quote_vol'])) for x in ans)
  # This is a deliberately uncalibrated independent-uniform uncertainty ensemble, not a confidence interval.
  prng=np.random.default_rng(20261210);sig=float(quotes.loc[chip,'annualized_quote_vol']);lo=sig*np.sqrt(10/chi2.ppf(.975,10));hi=sig*np.sqrt(10/chi2.ppf(.025,10))
  for j in range(150):
   util=prng.uniform(.65,.9);dec=prng.uniform(.10,.30);hair=prng.uniform(.10,.35);theta=prng.uniform(0,.7);rs=prng.uniform(lo,hi);lag=int(prng.integers(0,5));cs=prng.uniform(0,.9)
   for experiment,share in [('spot_only',0.),('mixed_contract',cs)]:
    ans,_=calc(chip,theta,util=util,rate_decay=dec,haircut=hair,lag=lag,n=5000,rental_sigma=rs,contract_share=share,offtake_hazard=.10,contract_months=24)
    joint.extend(dict(x,draw=j,experiment=experiment,contract_share=share,rental_sigma=rs) for x in ans)
 a=pd.DataFrame(rows);a.to_csv(O/'contract_and_vol_scenarios.csv',index=False);j=pd.DataFrame(joint);j.to_csv(O/'joint_uncertainty_scenarios.csv',index=False)
 print(a[(a.structure=='Limited')][['chip','contract_share','offtake_hazard','contract_months','rental_sigma','PD','par_spread_bp']].to_string(index=False)); print(j.groupby(['experiment','chip','structure']).par_spread_bp.quantile([.05,.5,.95]).unstack().to_string()); print('Scenario quantiles, not statistical confidence intervals; conditional on contract performance.')
