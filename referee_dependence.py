"""Sensitivity of controlled credit prices to common-factor intensity loadings and guarantor survival."""
from pathlib import Path
import sys, numpy as np,pandas as pd
from dataclasses import replace
from scipy.stats import norm
P=Path(__file__).resolve().parent;O=P/'referee_results';sys.path.insert(0,str(P/'refined_analysis'));import refine as r;sys.path.insert(0,str(P/'market_calibration'));import gpu_credit_curve_adapter as g
D=pd.Timestamp('2026-12-08');snap=pd.read_csv(P/'market_calibration/data/sofr_curve.csv');nn=np.array([r.yr(D,x) for x in snap.date]);zz=snap.discount_factor.to_numpy();DF=lambda t:r.discount(t,nn,zz);curve=pd.read_csv(P/'results/extension/normalized_collateral_curves.csv').set_index('month')['B200'].to_numpy();theta=.35;M=36;dt=1/12;t=np.arange(1,M+1)*dt;mid=t-dt/2;B=1-np.arange(M)/M;rf=(1-np.sum(DF(t)/M))/np.sum(DF(t)*B*dt);base=g.Scenario(paths=40000,seed=431);h=g.bootstrap();cd=pd.read_csv(P/'refined_analysis/results/dated_snapshot_cds.csv');ce=cd['T'].to_numpy();ch=cd.hazard.to_numpy();struct=pd.read_csv(O/'structural_survival_bond_check.csv');s=pd.read_csv(P/'historical_analysis/results/rolling_structural.csv').query("date=='2026-12-08' and boundary=='default_point_ex_leases'").iloc[0];v=s.asset_bn;sig=s.asset_vol;debt=pd.read_csv(P/'market_calibration/data/quarterly_balance_sheet_usd_millions.csv').set_index('period_end').loc[s.balance_sheet_period,s.boundary]/1000;rr=-np.log(DF(1));H=.8*debt;mu=rr-.5*sig**2;log=np.log(v/H);surv=1-norm.cdf((-log-mu*t)/(sig*np.sqrt(t)))-np.exp(-2*mu*log/sig**2)*norm.cdf((-log+mu*t)/(sig*np.sqrt(t)));bh=-np.diff(np.log(np.r_[1,surv]))/dt
rows=[];dep=[]
for beta in [0.,.4,.8,1.2]:
 cfg=replace(base,beta=beta);state=g.q_states(cfg,h);S=state['states'][-1][0];last=curve[-1]/.8*np.exp(-cfg.sigma*cfg.rho*theta*3-.5*cfg.sigma**2*3+cfg.sigma*(cfg.rho*state['W']+np.sqrt(1-cfg.rho**2)*state['U']));pd0=np.mean(1-S);corr=np.mean((1-S-pd0)*(last-last.mean()))/(np.sqrt(pd0*(1-pd0))*last.std());ann=sum(B[k]*dt*DF(t[k])*x[0].mean() for k,x in enumerate(state['states']));pvp=sum(DF(t[k])*x[0].mean()/M for k,x in enumerate(state['states']));loss=[]
 for k,(ss,dp,W,U) in enumerate(state['states']):
  f=np.exp(np.interp(mid[k],[0,1,2,3],np.log(curve)));c=f/.8*np.exp(-cfg.sigma*cfg.rho*theta*mid[k]-.5*cfg.sigma**2*mid[k]+cfg.sigma*(cfg.rho*W+np.sqrt(1-cfg.rho**2)*U));loss.append((np.minimum(B[k],.8*c),dp))
 limited=sum(DF(mid[k])*np.mean(R*dp) for k,(R,dp) in enumerate(loss));base_sp=((1-pvp-limited)/ann-rf)*1e4;dep.append([beta,np.sqrt(np.exp(beta**2*3)-1),corr,pd0,base_sp])
 if beta!=.8:continue
 for name,ends,haz in [('CDS',ce,ch),('BC barrier-only',t,bh)]:
  for bp in [0.,.4,.8,1.2]:
   p=g.q_states(replace(base,beta=bp),haz,ends);ps=p['states'][-1][0];pp=1-ps.mean();pc=np.mean((1-S-pd0)*(1-ps-pp))/np.sqrt(pd0*(1-pd0)*pp*(1-pp))
   for failed_fraction in [0.,.25]:
    for good_fraction in [.5,.9]:
     rec=0.
     for k,((R,dp),(after,dp_p,_,_)) in enumerate(zip(loss,p['states'])):
      pmid=np.sqrt(after*(after+dp_p));fraction=good_fraction*pmid+failed_fraction*(1-pmid);rec+=DF(mid[k])*np.mean(dp*(R+fraction*(B[k]-R)))
     spread=((1-pvp-rec)/ann-rf)*1e4;rows.append([name,bp,pp,pc,good_fraction,failed_fraction,spread,base_sp])
pd.DataFrame(dep,columns=['intensity_loading','multiplier_CV_3Y','default_terminal_collateral_corr','PD_Q','spread_bp']).to_csv(O/'dependence_sanity.csv',index=False);pd.DataFrame(rows,columns=['guarantor_curve','parent_loading','parent_PD3','project_parent_default_corr','solvent_collectibility','failed_collectibility','guarantee_spread_bp','limited_spread_bp']).to_csv(O/'guarantor_dependence.csv',index=False)
print(pd.DataFrame(dep).to_string(index=False));print(pd.DataFrame(rows).to_string(index=False))
