"""Generation-specific operating scenarios and equivalent-measure P/Q bridge.
No measured borrower utilization, receipt conversion, costs or project market risk premium.
"""
from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.optimize import brentq
from scipy.special import expit,logit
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

def calc(chip,theta=0.,util=.8,rate_decay=decline,haircut=.2,lag=0,elig='stress_excluded',schedule='two_points',n=N,independent=False):
 f=loans.loc[chip];p=float(f.principal_usd);v=float(f.original_collateral_usd);count=int(f.gpu_count);cp=float(f.stated_rate);rent=float(quotes.loc[chip,'latest_quote']);sig=float(quotes.loc[chip,'annualized_quote_vol']);B=p*(1-np.arange(M)/M);DS=p/M+cp*B*DT
 # dW^P=dW^Q-theta*dt. theta=0 is physical; theta>0 is conditional Q.
 w=W[:n]-theta*t;u=U[:n];z=Z[:n];factor=rho*w+np.sqrt(1-rho*rho)*u
 prices=rent*receipt*np.exp(np.log(1-rate_decay)*t-.5*sig**2*t+sig*factor)
 utilization=expit(logit(util)+uvol*(.6*w+.8*z))
 energy=count*730*pue*eprice*(aux+kw[chip]*(idle+(1-idle)*utilization));cf=count*730*utilization*prices-energy-count*fixed
 reserve=np.full(n,DS[:3].sum()); alive=np.ones(n,bool); default=np.full(n,-1);dscr0=(count*730*util*rent*receipt-count*730*pue*eprice*(aux+kw[chip]*(idle+(1-idle)*util))-count*fixed)/DS[0]
 # Excess CFADS replenishes reserves only up to original required level; remaining excess is distributed.
 for k in range(M):
  bad=alive&(cf[:,k]+reserve<DS[k]);default[bad]=k;alive[bad]=False;reserve[alive]=np.clip(reserve[alive]+cf[alive,k]-DS[k],0,DS[:3].sum())
 ix=np.where(default>=0)[0];k=default[ix]; ti=t[k];recovery_t=np.minimum(ti+lag/12,3);mean=np.exp(np.interp(recovery_t,[0,1,2,3],np.log(curves[chip].to_numpy())));krec=np.minimum(k+lag,M-1);coll=v*mean*np.exp(-.5*sigc**2*recovery_t+sigc*(rho*w[ix,krec]+np.sqrt(1-rho*rho)*U[ix,krec])); sale=(1-haircut)*coll*DF(recovery_t)/DF(ti);limited=np.minimum(B[k],sale);deficiency=B[k]-limited
 age=(pd.Timestamp('2026-07-15')-pd.Timestamp(f.disbursement_date)).days/365; cap0=float(f.initial_vsa_cap_usd);caps=float(f.snapshot_vsa_cap_usd)
 if schedule=='two_points': cap=np.interp(ti,[0,age,3],[cap0,caps,0])
 elif schedule=='linear':cap=cap0*(1-ti/3)
 else:cap=np.full(len(ix),caps)
 floor=.75*v*(1-ti/3);st=w[ix,k]<-.75; eligible=np.ones(len(ix),bool) if elig=='all' else (~st if elig=='stress_excluded' else np.zeros(len(ix),bool));warranty=np.minimum.reduce([deficiency,cap,.8*np.maximum(floor-sale,0)])*eligible
 # Guarantor recoverability: Q parent conditional survival from market; distressed payout fraction 25%, otherwise 90%.
 # If parent defaulted, zero collectible here; no independent counterparty recovery estimate.
 parent=ps[ix,k] if not independent else surv(ti,ends,haz);g=np.where(st,.25,.90)*parent
 rec={'Limited':limited,'Guarantee':limited+g*deficiency,'Warranty':limited+warranty,'Combined':limited+warranty+g*(deficiency-warranty)}
 # Fixed contractual default paths; par-equivalent coupon is not a new loan with endogenous default response.
 alive_by=(default[:,None]<0)|(default[:,None]>np.arange(M));payment=alive_by.mean(axis=0);ann=np.sum(DF(t)*B*DT*payment);princip=np.sum(DF(t)*p/M*payment);rf=(p-np.sum(DF(t)*p/M))/np.sum(DF(t)*B*DT);riskann=ann+np.sum(DF(ti)*B[k]*DT)/n;rows=[]
 for name,r in rec.items():
  loss=np.sum(DF(ti)*(B[k]-r))/n;rpv=np.sum(DF(ti)*r)/n;par=(p-princip-rpv)/ann if ann>0 else np.nan;rows.append(dict(chip=chip,theta=theta,util=util,decay=rate_decay,haircut=haircut,lag_months=lag,eligibility=elig,cap_schedule=schedule,structure=name,starting_dscr=dscr0,PD=np.mean(default>=0),PD_SE=np.sqrt(np.mean(default>=0)*(1-np.mean(default>=0))/n),EL_pct=100*loss/p,par_spread_bp=1e4*(par-rf),CDS_bp=1e4*loss/riskann,price_at_reference_coupon=100*(princip+rpv+cp*ann)/p,par_error=abs((princip+rpv+par*ann)/p-1),loss_given_default=float(np.sum(DF(ti)*(B[k]-r))/max(1,np.sum(DF(ti)*B[k])))))
 assert all(0<=r['loss_given_default']<=1 for r in rows);assert rows[3]['EL_pct']<=min(rows[1]['EL_pct'],rows[2]['EL_pct'])+1e-12
 return rows,default

def run():
 rows=[];sensitivity=[];bridge=[]
 for chip in loans.index:
  base,dp=calc(chip,0.);rows.extend(base)
  for theta in [.35,.7]:
   result,dq=calc(chip,theta);rows.extend(result);weight=np.exp(-theta*W[:,-1]-.5*theta**2*3);weighted=np.mean(weight*(dp>=0));se=np.std(weight*(dp>=0),ddof=1)/np.sqrt(N);bridge.append([chip,theta,np.mean(dq>=0),weighted,se,weight.mean(),weight.sum()**2/np.sum(weight**2)])
  for u in [.65,.8,.9]:sensitivity.extend(calc(chip,.35,util=u)[0])
  for h in [.1,.2,.35]:sensitivity.extend(calc(chip,.35,haircut=h)[0])
  for lg in [0,2,4]:sensitivity.extend(calc(chip,.35,lag=lg)[0])
  for el in ['none','stress_excluded','all']:sensitivity.extend(calc(chip,.35,elig=el)[0])
  for sc in ['linear','two_points','snapshot_flat']:sensitivity.extend(calc(chip,.35,schedule=sc)[0])
  for dec in [.1,.2,.3]:sensitivity.extend(calc(chip,.35,rate_decay=dec)[0])
 pd.DataFrame(bridge,columns=['chip','theta','drift_PD','weighted_PD','weighted_SE','mean_weight','effective_paths']).to_csv(OUT/'measure_change_check.csv',index=False);a=pd.DataFrame(rows);s=pd.DataFrame(sensitivity);a.to_csv(OUT/'operating_pq.csv',index=False);s.to_csv(OUT/'operating_sensitivities.csv',index=False)
 print(a[a.structure=='Limited'][['chip','theta','starting_dscr','PD','EL_pct','par_spread_bp','CDS_bp']].to_string(index=False));print('maximum parent fit',max(err),'max par error',a.par_error.max());(OUT/'operating_validation.json').write_text(json.dumps(dict(paths=N,seed=seed,parent_survival_fit=max(err),max_par_error=float(a.par_error.max()),P_Q_bridge='Brownian drift tilt; theta scenario, not identified',parameters=dict(quote_realization=receipt,base_utilization=.8,rental_decay=decline,energy_usd_per_kwh=eprice,PUE=pue,fixed_per_GPU_month=fixed,auxiliary_kw=aux,idle_fraction=idle,util_logit_vol=uvol,collateral_vol=sigc)),indent=2))
if __name__=='__main__':run()
