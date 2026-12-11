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
# Main controlled table at milder loading, same Q survival for all assets.
state=g.q_states(base,h); main=[]
for mode,cs in [('common',curves.columns),('reported',g.LOANS)]:
 for chip,th in itertools.product(cs,[0.,.35,.7]):
    z=pv_components(base,state,chip,reported=mode=='reported',theta_c=th)
    for k,name in enumerate(['Limited','Guarantee','Warranty','Combined']):
        main.append([mode,chip,th,name,z['spreads'][k],z['se'][k],z['cds'][k],z['put'],*z['annual']])
pd.DataFrame(main,columns=['experiment','chip','theta_c','structure','loan_bp','MC_SE_bp','cds_bp','put_pct','loss_year1_pct','loss_year2_pct','loss_year3_pct']).to_csv(O/'followup_controlled.csv',index=False)
# Paired independent repetitions include re-fitting the marginal survival scales, not just conditional SE.
pairs=[]
for seed in range(431,439):
 cfg=replace(base,seed=seed); st=g.q_states(cfg,h); a=pv_components(cfg,st,'H200'); b=pv_components(cfg,st,'B200'); diff=a['spreads'][0]-b['spreads'][0]; se=(a['influence'][0]-b['influence'][0]).std(ddof=1)/np.sqrt(cfg.paths); pairs.append([seed,a['spreads'][0],b['spreads'][0],diff,se])
pd.DataFrame(pairs,columns=['seed','H200_bp','B200_bp','difference_bp','paired_conditional_SE_bp']).to_csv(O/'followup_paired_mc.csv',index=False)
# Full factorial: 3 hazard shapes × 3 loadings × 3 haircuts × 3 terminal knots × 3 volatilities.
# 12 monthly log returns; iid-normal diagnostic only.
lo=.3743*np.sqrt(11/chi2.ppf(.975,11)); hi=.3743*np.sqrt(11/chi2.ppf(.025,11)); grid=[]
for shape,hz in shapes.items():
 for beta in [0.,.4,.8]:
    cfg=replace(base,beta=beta,paths=20000); st=g.q_states(cfg,hz,g.ENDS[:3]);
    for haircut,sigma in itertools.product([.1,.2,.35],[lo,.3743,hi]):
        b=pv_components(cfg,st,'B200',haircut=haircut,sigma=sigma)
        for knot in [.75,1.,1.25]:
            a=pv_components(cfg,st,'H200',haircut=haircut,sigma=sigma,knot=knot); delta=a['spreads'][0]-b['spreads'][0]; se=(a['influence'][0]-b['influence'][0]).std(ddof=1)/np.sqrt(cfg.paths)
            grid.append([shape,beta,haircut,sigma,knot,a['spreads'][0],b['spreads'][0],delta,se])
pd.DataFrame(grid,columns=['hazard_shape','beta','haircut','sigma_c','H200_terminal_multiplier','H200_bp','B200_bp','difference_bp','paired_SE_bp']).to_csv(O/'followup_h200_surface.csv',index=False)
# Invert a single hazard multiplier with identical shape, cash-flow schedule, OIS, collateral and mild beta.
# This is a credit-only implied PD; observed coupons can include non-credit compensation.
rows=[]
for chip in g.LOANS:
 for structure,k in [('Limited',0),('Combined counterfactual',3)]:
    cp=g.LOANS[chip]['rate']; target=(cp-rf)*1e4; cfg=replace(base,paths=20000)
    def obj(scale):
        st=g.q_states(cfg,h*scale); z=pv_components(cfg,st,chip,reported=True); return z['spreads'][k]-target
    try:
        scale=brentq(obj,.001,30,xtol=1e-6); st=g.q_states(cfg,h*scale); z=pv_components(cfg,st,chip,reported=True); pdq=1-g.survival(3,g.ENDS,h*scale); rows.append([chip,structure,target,scale,pdq,z['spreads'][k],z['spreads'][k]-target])
    except ValueError: rows.append([chip,structure,target,np.nan,np.nan,np.nan,np.nan])
pd.DataFrame(rows,columns=['chip','structure','coupon_excess_bp','hazard_multiplier','implied_PD3','model_spread_bp','residual_bp']).to_csv(O/'followup_coupon_inverse.csv',index=False)
# Corporate snapshot maturity labels vs exact horizon vs daily history convention.
cs=pd.read_csv(P/'refined_analysis/results/dated_snapshot_cds.csv'); hist=pd.read_csv(P/'refined_analysis/results/dated_cds.csv').query("date=='2026-12-08'"); corp=[]
for name,c in [('snapshot_upfront',cs),('historical_conventional',hist)]:
 for T in [1.,3.]: corp.append([name,T,1-r.surv(T,c['T'].to_numpy(),c.hazard.to_numpy())])
pd.DataFrame(corp,columns=['curve','exact_horizon','PD_Q']).to_csv(O/'followup_corporate_pd.csv',index=False)
# Fairer structural comparison: fit one time-invariant barrier multiplier on first 40 dates, freeze for last 26;
# separately fit a barrier to each day's CDS survival (1, 3, 5Y), never to bond prices.
struct=pd.read_csv(P/'historical_analysis/results/rolling_structural.csv').query("boundary=='default_point_ex_leases'"); b=pd.read_csv(P/'refined_analysis/results/dated_bonds.csv'); ois=pd.read_csv(P/'refined_analysis/results/dated_ois.csv'); cds=pd.read_csv(P/'refined_analysis/results/dated_cds.csv'); bs=pd.read_csv(P/'market_calibration/data/quarterly_balance_sheet_usd_millions.csv').set_index('period_end'); dates=sorted(struct.date); cache={}
def bc(t,V,s,H,rate):
    t=np.asarray(t); tt=np.maximum(t,1e-10); mu=rate-.5*s*s; ell=np.log(V/H); d=norm.cdf((-ell-mu*tt)/(s*np.sqrt(tt)))+np.exp(-2*mu*ell/s**2)*norm.cdf((-ell+mu*tt)/(s*np.sqrt(tt))); return np.where(t<=0,1,1-d)
for x in struct.itertuples():
    oo=ois[ois.date==x.date]; n=oo['T'].to_numpy(); z=oo.DF.to_numpy(); disc=lambda t,n=n,z=z:r.discount(t,n,z); rate=-np.log(disc(1)); debt=bs.loc[x.balance_sheet_period,x.boundary]/1000; c=cds[cds.date==x.date]; targets=r.surv(np.array([1,3,5]),c['T'].to_numpy(),c.hazard.to_numpy()); cache[x.date]=(x.asset_bn,x.asset_vol,debt,rate,disc,targets,list(b[b.date==x.date].itertuples()))
def predictions(date,frac):
    V,s,debt,rate,disc,tar,bonds=cache[date]; S=lambda t:bc(t,V,s,frac*debt,rate)
    for row in bonds:
        c,p,acc,_,st=r.terms(row.issue,date); yield row,r.price(c,p,acc,st,S,disc)
def objective(frac):
    e=[(p-row.market)**2 for d in dates[:40] for row,p in predictions(d,frac)];return np.mean(e)
fitted=minimize_scalar(objective,bounds=(.05,1.2),method='bounded',options={'xatol':1e-5}).x; vals=[]; fits=[]
for d in dates:
    V,s,debt,rate,disc,tar,_=cache[d]; fit=minimize_scalar(lambda f:np.mean((bc(np.array([1,3,5]),V,s,f*debt,rate)-tar)**2),bounds=(.05,min(1.2,.99*V/debt)),method='bounded').x; fits.append([d,fit,*tar,*bc(np.array([1,3,5]),V,s,fit*debt,rate)])
    for model,f in [('fixed_0.8',.8),('training_bond_fit',fitted),('daily_CDS_PD_fit',fit)]:
        for row,p in predictions(d,f): vals.append([d,row.issue,'training' if d in dates[:40] else 'holdout',model,f,row.market,p,row.straight])
pd.DataFrame(fits,columns=['date','barrier_fraction','target_S1','target_S3','target_S5','BC_S1','BC_S3','BC_S5']).to_csv(O/'followup_structural_fit.csv',index=False); pd.DataFrame(vals,columns=['date','issue','sample','model','barrier_fraction','market','structural','cds']).to_csv(O/'followup_structural_bonds.csv',index=False)
print('synthetic OIS hazards',h,'PD3',pd3,'collateral volatility interval',lo,hi);print('main',pd.DataFrame(main,columns=['experiment','chip','theta_c','structure','loan_bp','MC_SE_bp','cds_bp','put_pct','loss_year1_pct','loss_year2_pct','loss_year3_pct']).query("experiment=='common' and theta_c==.35 and structure=='Limited'").to_string(index=False));print('pairs',pd.DataFrame(pairs).to_string(index=False));print('surface min max',min(x[7] for x in grid),max(x[7] for x in grid));print(pd.read_csv(O/'followup_coupon_inverse.csv').to_string(index=False));print(pd.read_csv(O/'followup_corporate_pd.csv').to_string(index=False));print('fitted barrier',fitted);print(pd.read_csv(O/'followup_structural_bonds.csv').groupby(['sample','model']).apply(lambda x:pd.Series({'rmse':np.sqrt(np.mean((x.structural-x.market)**2)),'CDS':np.sqrt(np.mean((x.cds-x.market)**2))}),include_groups=False))
