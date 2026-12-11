"""Third referee audit: empirical proxy dependence, jump/regime collateral, structural and basis diagnostics.
Run from project root after refined_analysis/refine.py. All jump/dependence parameters are scenarios.
"""
from pathlib import Path
import sys,itertools,json
import numpy as np,pandas as pd
from scipy.stats import pearsonr,spearmanr,norm
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
P=Path(__file__).resolve().parent; O=P/'referee_results';O.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'refined_analysis'));import refine as r
sys.path.insert(0,str(P/'market_calibration'));import gpu_credit_curve_adapter as g
D=pd.Timestamp('2026-12-08'); raw=pd.read_csv(P/'market_calibration/data/sofr_curve.csv'); nodes=np.array([r.yr(D,x) for x in raw.date]); dfs=raw.discount_factor.to_numpy(); DF=lambda t:r.discount(t,nodes,dfs)
T=3.;dt=1/12;M=36;t=np.arange(1,M+1)*dt;u=t-dt/2;B=1-np.arange(M)/M;rf=(1-np.sum(DF(t)/M))/np.sum(DF(t)*B*dt)
# Use the existing same-OIS synthetic CDS strip; no private credit calibration.
h=[]
for j,(end,q) in enumerate(zip(g.ENDS,g.QUOTES)):
    z=np.arange(round(4*end)+1)/4;a,b=z[:-1],z[1:];mid=(a+b)/2
    def obj(x):
        s0=g.survival(a,g.ENDS[:j+1],np.r_[h,x]);s1=g.survival(b,g.ENDS[:j+1],np.r_[h,x]);dp=s0-s1
        return .6*np.sum(DF(mid)*dp)-q/1e4*np.sum((b-a)*(DF(b)*s1+.5*DF(mid)*dp))
    h.append(brentq(obj,0,10,xtol=1e-13))
h=np.array(h); target=g.survival(t,g.ENDS,h); curves=pd.read_csv(P/'results/extension/normalized_collateral_curves.csv').set_index('month'); knots=curves.index.to_numpy()/12
# Correlate same-frequency log changes, not levels. No forward fill of missing GPU observations.
cds=pd.read_csv(P/'historical_market_data/clean/cds_history.csv');cds=cds[cds.tenor_label.str.replace(' ','').str.lower().isin(['5yr','5y','5year'])].copy();cds['date']=pd.to_datetime(cds.date);cds=cds[cds.date<=D].sort_values('date');assert len(cds)>200
weekly=pd.read_csv(P/'data/01_peer_rental_weekly.csv');weekly['date']=pd.to_datetime(weekly.week_start);monthly=pd.read_csv(P/'data/09_resale_index_team.csv');monthly['date']=pd.to_datetime(monthly.month)+pd.offsets.MonthEnd(0)
rows=[];obs=[]
for name,x,field in [(k,v,'median_usd_per_gpu_hour') for k,v in weekly.groupby('gpu')]+[('mixed_resale',monthly,'index_level')]:
    a=x[['date',field]].sort_values('date');a=a[(a.date>=cds.date.min())&(a.date<=D)]
    a=pd.merge_asof(a,cds[['date','spread_bp']].rename(columns={'date':'cds_date'}),left_on='date',right_on='cds_date',direction='backward',tolerance=pd.Timedelta(days=4)).dropna()
    a['asset_change']=np.log(a[field]).diff();a['cds_change']=np.log(a.spread_bp).diff();a=a.dropna();n=len(a);xv=a.asset_change.to_numpy();yv=a.cds_change.to_numpy();pr=pearsonr(xv,yv);sp=spearmanr(xv,yv);ci=pr.confidence_interval();loo=[pearsonr(np.delete(xv,i),np.delete(yv,i)).statistic for i in range(n)]
    # circular block bootstrap of aligned return pairs; descriptive given the short sample
    rng=np.random.default_rng(431);ix=(rng.integers(n,size=(5000,(n+1)//2,1))+np.arange(2))%n;ix=ix.reshape(5000,-1)[:,:n];xx=xv[ix];yy=yv[ix];xx-=xx.mean(1,keepdims=True);yy-=yy.mean(1,keepdims=True);bs=np.sum(xx*yy,1)/np.sqrt(np.sum(xx**2,1)*np.sum(yy**2,1));lo,hi=np.nanquantile(bs,[.025,.975]);rows.append([name,n,str(a.date.min().date()),str(a.date.max().date()),pr.statistic,pr.pvalue,sp.statistic,ci.low,ci.high,lo,hi,min(loo),max(loo)])
    a.insert(0,'asset',name);obs.append(a[['asset','date','cds_date','asset_change','cds_change']])
pd.DataFrame(rows,columns=['asset','n_returns','first_return_date','last_return_date','pearson','iid_p','spearman','fisher_lo','fisher_hi','block_lo','block_hi','loo_min','loo_max']).to_csv(O/'round3_proxy_dependence.csv',index=False);pd.concat(obs).to_csv(O/'round3_proxy_matched_returns.csv',index=False)
# Analytic CV for instantaneous and integrated multipliers, including fitted deterministic intensity scales.
cv=[]
for beta in [0.,.4,.8,1.2]:
    cfg=g.Scenario(paths=40000,seed=431,beta=beta);st=g.q_states(cfg,h);start=t-dt;weights=st['scales']*dt;cov=np.expm1(beta**2*np.minimum.outer(start,start));cv.append([beta,np.sqrt(np.expm1(3*beta**2)),np.sqrt(weights@cov@weights)/weights.sum(),np.sqrt(np.mean(cov))])
pd.DataFrame(cv,columns=['beta','instantaneous_CV_T3','integrated_hazard_CV_fitted_scales','integrated_multiplier_CV_equal_weights']).to_csv(O/'round3_intensity_cv.csv',index=False)
# Regime shock: shared Poisson counts, J=1-loss per arrival, Q compensation exp(nu*loss*t) preserves unconditional mean.
# gamma links observed regime state at interval start to subsequent intensity; recalibrate monthly marginal survival.
def regime_states(n=40000,seed=431,beta=.4,nu=0.,gamma=0.):
    rng=np.random.default_rng(seed);jrng=np.random.default_rng(seed+991);W=np.zeros(n);U=np.zeros(n);N=np.zeros(n);S=np.ones(n);states=[];scales=[];errors=[]
    for k in range(M):
        mult=np.exp(np.clip(-beta*W-.5*beta**2*k*dt+gamma*N-nu*k*dt*np.expm1(gamma),-25,25));scale=brentq(lambda a:np.mean(S*np.exp(-a*mult*dt))-target[k],0,100,xtol=1e-12);after=S*np.exp(-scale*mult*dt);dp=S-after
        Wmid=W+np.sqrt(dt/2)*rng.standard_normal(n);Umid=U+np.sqrt(dt/2)*rng.standard_normal(n);Nmid=N+jrng.poisson(nu*dt/2,n);W=Wmid+np.sqrt(dt/2)*rng.standard_normal(n);U=Umid+np.sqrt(dt/2)*rng.standard_normal(n);N=Nmid+jrng.poisson(nu*dt/2,n)
        states.append((after,dp,Wmid,Umid,Nmid));scales.append(scale);errors.append(abs(after.mean()-target[k]));S=after
    return states,W,U,N,max(errors)
def price(chip,state,nu,loss,shape,comp=True,sigma=.3743,theta=.35,rho=.65):
    states,W,U,N,err=state;n=len(W);f=curves[chip].to_numpy();lf=np.log(f)
    if shape=='log_linear': mean=lambda x:np.exp(np.interp(x,knots,lf))
    elif shape=='smooth_knots': mean=lambda x:np.exp(PchipInterpolator(knots,lf)(x))
    elif shape=='constant_decay': mean=lambda x:np.exp(lf[-1]*np.asarray(x)/3)
    else:raise ValueError(shape)
    pv=np.zeros(n);ann=np.zeros(n);rec=np.zeros(n);el=np.zeros(n);cdsa=np.zeros(n)
    def collateral(tm,w,z,count):return mean(tm)/.8*np.exp(-sigma*rho*theta*tm-.5*sigma*sigma*tm+sigma*(rho*w+np.sqrt(1-rho*rho)*z)+(nu*loss*tm if comp else 0))*((1-loss)**count)
    for k,(s,dp,w,z,count) in enumerate(states):
        c=collateral(u[k],w,z,count);recovery=np.minimum(B[k],.8*c);pv+=DF(t[k])*s/M;ann+=DF(t[k])*s*B[k]*dt;rec+=DF(u[k])*dp*recovery;el+=DF(u[k])*dp*(B[k]-recovery);cdsa+=B[k]*dt*(DF(t[k])*s+.5*DF(u[k])*dp)
    num=1-pv-rec;c=num.mean()/ann.mean();influence=(num-c*ann)/ann.mean()*1e4;put=DF(3)*np.maximum(.35/.8-collateral(3,W,U,N),0)*.8*100
    assert abs(np.mean(pv+rec+c*ann)-1)<1e-10 and err<1e-9
    return (c-rf)*1e4,influence.std(ddof=1)/np.sqrt(n),el.mean()/cdsa.mean()*1e4,put.mean(),put.std(ddof=1)/np.sqrt(n),influence
out=[]
for nu,gamma in [(0.,0.),(.25,0.),(.25,.7),(.5,.7)]:
    st=regime_states(nu=nu,gamma=gamma)
    for loss,shape,comp in itertools.product(([0.] if nu==0 else [.2,.4]),['log_linear','smooth_knots','constant_decay'],([True] if nu==0 else [True,False])):
        q={chip:price(chip,st,nu,loss,shape,comp) for chip in ['H200','B200','B300']};delta=q['H200'][0]-q['B200'][0];se=(q['H200'][-1]-q['B200'][-1]).std(ddof=1)/np.sqrt(len(q['B200'][-1]))
        for chip,v in q.items():out.append([nu,gamma,loss,shape,comp,chip,*v[:-1],delta,se,st[-1],1-target[-1]])
res=pd.DataFrame(out,columns=['jump_intensity','jump_hazard_loading','jump_loss','interpolation','mean_compensated','chip','loan_bp','MC_SE_bp','cds_bp','put_pct','put_SE_pct','H200_minus_B200_bp','paired_SE_bp','max_survival_error','PD3']);res.to_csv(O/'round3_jump_scenarios.csv',index=False)
base=res.query("jump_intensity==0 and interpolation=='log_linear'");old=pd.read_csv(O/'followup_controlled.csv').query("experiment=='common' and theta_c==0.35 and structure=='Limited'");assert np.max(np.abs(base.set_index('chip').loan_bp-old.set_index('chip').loan_bp.reindex(base.chip).to_numpy()))<1e-6
# Equity-only inversion sensitivity: 20, 60, 90, 120 returns and two liability boundaries; same RFV payoff for spread comparisons.
eq=pd.read_csv(P/'market_calibration/data/equity_closes.csv').sort_values('date');ret=np.log(eq.close_usd).diff().dropna(); roll=pd.read_csv(P/'historical_analysis/results/rolling_structural.csv');last=roll[roll.date=='2026-12-08'];bs=pd.read_csv(P/'market_calibration/data/quarterly_balance_sheet_usd_millions.csv').set_index('period_end');snap=pd.read_csv(P/'refined_analysis/results/dated_snapshot_cds.csv');ce=snap['T'].to_numpy();ch=snap.hazard.to_numpy();Smarket=lambda x:r.surv(x,ce,ch)
def bcs(t,V,s,H,rate):
    t=np.asarray(t);tt=np.maximum(t,1e-10);mu=rate-.5*s*s;ell=np.log(V/H);d=norm.cdf((-ell-mu*tt)/(s*np.sqrt(tt)))+np.exp(-2*mu*ell/s**2)*norm.cdf((-ell+mu*tt)/(s*np.sqrt(tt)));return np.where(t<=0,1,1-d)
def par(S,end=3.):
    a=np.arange(round(end*4))/4;b=a+.25;mid=(a+b)/2;dp=S(a)-S(b);return .6*np.sum(DF(mid)*dp)/np.sum(.25*(DF(b)*S(b)+.5*DF(mid)*dp))*1e4
rate=-np.log(DF(1));eqrows=[]
for item in last.itertuples():
    debt=bs.loc[item.balance_sheet_period,item.boundary]/1000
    for window in [20,60,90,120]:
        vol=ret.tail(window).std(ddof=1)*np.sqrt(252);x=g.kmv_equations(item.equity_bn,vol,debt,r=rate);V=x['V'];s=x['sigma_V']
        S=lambda t:bcs(t,V,s,.8*debt,rate)
        eqrows.append([item.boundary,window,vol,V,s,1-S(1),1-S(3),par(S),par(Smarket)])
pd.DataFrame(eqrows,columns=['boundary','return_window','equity_vol','asset_bn','asset_vol','barrier_only_PD1','barrier_only_PD3','structural_3Y_RFV_par_bp','market_3Y_RFV_par_bp']).to_csv(O/'round3_equity_windows.csv',index=False)
# Basis regimes: common four-issue dates, chronological periods. No independent observations claim.
b=pd.read_csv(P/'referee_results/dated_basis.csv');b=b[b.date.isin(b.groupby('date').issue.nunique().loc[lambda x:x==4].index)].copy();b['period']=np.where(b.date<'2026-09-30','earlier','stress_holdout');z=b.groupby('period').basis_bp.agg(['count','median','min','max']);z['p10']=b.groupby('period').basis_bp.quantile(.1);z['p90']=b.groupby('period').basis_bp.quantile(.9);z.to_csv(O/'round3_basis_regimes.csv')
print(pd.read_csv(O/'round3_proxy_dependence.csv').to_string(index=False));print(pd.read_csv(O/'round3_intensity_cv.csv').to_string(index=False));print(res.query("chip=='B200' and interpolation=='log_linear' and (jump_loss==0.4 or jump_loss==0)").to_string(index=False));print(pd.read_csv(O/'round3_equity_windows.csv').to_string(index=False));print(z)
# Exact-year horizon PDs for the snapshot table; the contractual maturity column is retained separately.
qq=pd.read_csv(P/'market_calibration/data/cds_quotes.csv');hrs=np.array([.5,1,2,3,4,5,7,10]); assert len(qq)==len(hrs)
pd.DataFrame({'horizon_years':hrs,'contractual_T':ce,'contractual_PD':snap.pd,'exact_horizon_PD':1-Smarket(hrs),'BBG_display_PD':snap.bbg_pd}).to_csv(O/'round3_exact_horizons.csv',index=False)
# Decompose the observed gross rate under hypothetical proportional retention and cost wedge.
# USD.AI's public business-model discussion mentions 10% of yield after value insurance;
# this is NOT an observed haircut to any particular loan or a contract-level fee schedule.
op=pd.read_csv(O/'followup_operating_se.csv');out=[]
for chip in g.LOANS:
    a=op[(op.chip==chip)&(op.theta==.35)&(op.structure=='Limited')].iloc[0];gross=g.LOANS[chip]['rate']
    for retention,other_bp in itertools.product([0.,.10],[0.,100.,250.]):
        net=gross*(1-retention)-other_bp/1e4
        out.append([chip,gross,retention,other_bp,net,(net-rf)*1e4,float(a['spread_bp']) if 'spread_bp' in a.index else float(a['par_spread_bp'])])
z=pd.DataFrame(out,columns=['chip','gross_coupon','hypothetical_interest_retention','other_cost_bp','net_equivalent_coupon','net_excess_ois_bp','limited_credit_only_bp']);z['unallocated_bp']=z.net_excess_ois_bp-z.limited_credit_only_bp;z.to_csv(O/'round3_coupon_wedge.csv',index=False)
# Weekly quotes are labelled week_start, not precise timestamps. Repeat at week end (Friday).
rows=[]
for chip,v in weekly.groupby('gpu'):
    a=v[['date','median_usd_per_gpu_hour']].sort_values('date').copy();a['date']+=pd.Timedelta(days=4)
    a=pd.merge_asof(a,cds[['date','spread_bp']].rename(columns={'date':'cds_date'}),left_on='date',right_on='cds_date',direction='backward',tolerance=pd.Timedelta(days=4)).dropna()
    x=np.log(a.median_usd_per_gpu_hour).diff().dropna();y=np.log(a.spread_bp).diff().dropna();p=pearsonr(x,y);ci=p.confidence_interval();rows.append([chip,len(x),p.statistic,ci.low,ci.high])
pd.DataFrame(rows,columns=['asset','n_returns','pearson_week_end','fisher_lo','fisher_hi']).to_csv(O/'round3_week_end_alignment.csv',index=False)
