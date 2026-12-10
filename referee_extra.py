"""Supplementary tests: flat versus stripped CDS, structural survival pricing, joint uncertainty."""
from pathlib import Path
import sys,json,numpy as np,pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
P=Path(__file__).resolve().parent;O=P/'referee_results';sys.path.insert(0,str(P/'refined_analysis'));import refine as r
# Reproduce Bloomberg screen PDs with individual-tenor flat hazard vs bootstrapped PD.
d=pd.Timestamp('2026-12-08');q=pd.read_csv(P/'market_calibration/data/cds_quotes.csv');df=pd.read_csv(P/'market_calibration/data/sofr_curve.csv');nn=np.array([r.yr(d,x) for x in df.date]);zz=df.discount_factor.to_numpy();DF=lambda t:r.discount(t,nn,zz);rows=[]
for x in q.itertuples():
 c=r.contract(d,pd.Timestamp(x.maturity),DF,nn);reb,settle=c[-2:];T=c[3];u=x.upfront_pct/100
 def f(h):
  A,L=r.legs(c,np.array([T]),np.array([h]),DF,.4);return L-.05*A-(u-.05*reb)*settle
 h=brentq(f,0,8);rows.append([x.maturity,T,x.bloomberg_pd,h,1-np.exp(-h*T),f(h)])
res=pd.DataFrame(rows,columns=['maturity','T','bloomberg_pd','flat_hazard','flat_pd','pv_residual']);res=res.merge(pd.read_csv(P/'refined_analysis/results/dated_snapshot_cds.csv')[['maturity','pd']],on='maturity');res.to_csv(O/'cds_flat_vs_stripped.csv',index=False)
# Structural first-passage survival plus common RFV payoff, not a pure Merton coupon bond.
# Fit to equity only, compare against CDS-derived survival on identical dates/issues.
def bc_survival(t,V,s,H,DF):
 t=np.asarray(t,float);tt=np.maximum(t,1e-10);rf=-np.log(DF(tt))/tt;mu=rf-.5*s*s;log=np.log(V/H);prob=norm.cdf((-log-mu*tt)/(s*np.sqrt(tt)))+np.exp(-2*mu*log/s**2)*norm.cdf((-log+mu*tt)/(s*np.sqrt(tt)));return np.where(t<=0,1,1-prob)
# for a mathematically coherent flat-rate GBM first passage, use the 1Y OIS zero rate; discount cash flows with full OIS curve.
struct=pd.read_csv(P/'historical_analysis/results/rolling_structural.csv');b=pd.read_csv(P/'refined_analysis/results/dated_bonds.csv');ois=pd.read_csv(P/'refined_analysis/results/dated_ois.csv');out=[]
for x in struct.itertuples():
 o=ois[ois.date==x.date];DF=lambda t:r.discount(t,o['T'].to_numpy(),o.DF.to_numpy());rf=-np.log(DF(1));v=x.asset_bn;s=x.asset_vol
 debt=pd.read_csv(P/'market_calibration/data/quarterly_balance_sheet_usd_millions.csv').set_index('period_end').loc[x.balance_sheet_period,x.boundary]/1000
 for barrier_frac in [.6,.8,1.]:
  S=lambda t:bc_survival(t,v,s,barrier_frac*debt,lambda u:np.exp(-rf*np.asarray(u)))
  grid=np.linspace(0,10,201);assert np.max(np.diff(S(grid)))<1e-9
  for row in b[b.date==x.date].itertuples():
   c,p,acc,cs,st=r.terms(row.issue,row.date);price=r.price(c,p,acc,st,S,DF);out.append([x.date,row.issue,x.boundary,barrier_frac,1-S(1),1-S(3),price,row.straight,row.market])
s=pd.DataFrame(out,columns=['date','issue','boundary','barrier_fraction','PD1','PD3','structural_RFVP','CDS_RFVP','market']);s.to_csv(O/'structural_survival_bond_check.csv',index=False);print(res.to_string(index=False));print(s.groupby(['boundary','barrier_fraction']).apply(lambda x:pd.Series({'observations':len(x),'structural_rmse':np.sqrt(np.mean((x.structural_RFVP-x.market)**2)),'cds_rmse':np.sqrt(np.mean((x.CDS_RFVP-x.market)**2)),'PD3_Dec08':x.loc[x.date=='2026-12-08','PD3'].mean()}),include_groups=False).to_string())
