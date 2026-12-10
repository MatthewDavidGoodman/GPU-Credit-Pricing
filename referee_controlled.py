"""Common-survival controlled loan/CDS/put prices using actual dated discount curve and explicit Q collateral drift."""
from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy.stats import norm
P=Path(__file__).resolve().parent;O=P/'referee_results';sys.path.insert(0,str(P/'refined_analysis'));import refine as r;sys.path.insert(0,str(P/'market_calibration'));import gpu_credit_curve_adapter as g
D=pd.Timestamp('2026-12-08');snap=pd.read_csv(P/'market_calibration/data/sofr_curve.csv');nn=np.array([r.yr(D,x) for x in snap.date]);zz=snap.discount_factor.to_numpy();DF=lambda t:r.discount(t,nn,zz);curves=pd.read_csv(P/'results/extension/normalized_collateral_curves.csv').set_index('month');cfg=g.Scenario(paths=40000,seed=431);h=g.bootstrap();state=g.q_states(cfg,h);M=36;dt=1/12;t=np.arange(1,M+1)*dt;mid=t-dt/2;B=1-np.arange(M)/M;rf=(1-np.sum(DF(t)/M))/np.sum(DF(t)*B*dt);ann=sum(B[k]*dt*DF(t[k])*x[0].mean() for k,x in enumerate(state['states']));pvp=sum(DF(t[k])*x[0].mean()/M for k,x in enumerate(state['states']));riskann=sum(B[k]*dt*(DF(t[k])*x[0].mean()+.5*DF(mid[k])*x[1].mean()) for k,x in enumerate(state['states']));out=[]
for theta in [0,.35,.7]:
 for exp,ls in [('common',curves.columns),('reported',list(g.LOANS))]:
  for chip in ls:
   fact=g.LOANS.get(chip);V=1/.8 if exp=='common' else fact['collateral']/fact['principal'];cap=.75 if exp=='common' else fact['cap']/fact['principal'];curve=curves[chip].to_numpy(); rec=np.zeros(4);loss=np.zeros(4)
   for k,(S,dp,W,U) in enumerate(state['states']):
    f=np.exp(np.interp(mid[k],[0,1,2,3],np.log(curve)));coll=V*f*np.exp(-cfg.sigma*cfg.rho*theta*mid[k]-.5*cfg.sigma**2*mid[k]+cfg.sigma*(cfg.rho*W+np.sqrt(1-cfg.rho**2)*U));sale=.8*coll;lim=np.minimum(B[k],sale);de=B[k]-lim;stress=W<-.75;G=np.where(stress,.25,.90);runoff=1-mid[k]/3;Warr=np.minimum(de,np.minimum(cap*runoff,.8*np.maximum(.75*V*runoff-sale,0)))*(~stress);tot=np.array([lim,lim+G*de,lim+Warr,lim+Warr+G*(de-Warr)]);rec+=DF(mid[k])*np.mean(dp*tot,axis=1);loss+=DF(mid[k])*np.mean(dp*(B[k]-tot),axis=1)
   par=(1-pvp-rec)/ann;F=V*curve[-1]*np.exp(-cfg.sigma*cfg.rho*theta*3);K=.35*V;vol=cfg.sigma*np.sqrt(3);d1=(np.log(F/K)+.5*vol**2)/vol;d2=d1-vol;put=DF(3)*(K*norm.cdf(-d2)-F*norm.cdf(-d1))/V
   for k,name in enumerate(['Limited','Guarantee','Warranty','Combined']):out.append([exp,chip,theta,name,(par[k]-rf)*1e4,loss[k]/riskann*1e4,put*100,loss[k]*100,rf*100,1-state['states'][-1][0].mean()])
a=pd.DataFrame(out,columns=['experiment','chip','theta_c','structure','loan_bp','cds_bp','put_pct_collateral','EL_PV_pct','riskfree_par_pct','PD_Q']);a.to_csv(O/'controlled_full_pricing.csv',index=False);print(a[(a.theta_c==.35)&(a.structure=='Limited')].to_string(index=False));print(a[(a.theta_c==.35)&(a.experiment=='reported')].pivot(index='chip',columns='structure',values='loan_bp'))
