"""Referee checks; run locally in the authorized master project directory."""
from pathlib import Path
import sys, json
import numpy as np, pandas as pd
from scipy.integrate import quad
from scipy.stats import norm, chi2
from scipy.optimize import brentq
P=Path(__file__).resolve().parent; O=P/'referee_results'; O.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'refined_analysis')); import refine as r
sys.path.insert(0,str(P/'market_calibration')); import gpu_credit_curve_adapter as g
# Black-Cox: one terminal conditional bridge gives an exact conditional payoff, no time discretization.
v,d,h,vol,rate,T=100.,70.,56.,.5,.04,3.
anal=g.black_cox(v,d,rate,vol,T,h)
def payoff(z):
    x=np.log(v)+(rate-.5*vol**2)*T+vol*np.sqrt(T)*z
    survival=-np.expm1(-2*np.log(v/h)*np.maximum(x-np.log(h),0)/(vol**2*T))
    return np.exp(-rate*T)*np.maximum(np.exp(x)-d,0)*survival
z0=(np.log(d/v)-(rate-.5*vol**2)*T)/(vol*np.sqrt(T))
quadrature=v-quad(lambda z: payoff(z)*norm.pdf(z),z0,14,epsabs=1e-11)[0]
assert abs(anal-quadrature)<1e-9
rng=np.random.default_rng(431); n=1000000; z=rng.standard_normal(n); paired=.5*(payoff(z)+payoff(-z)); mc=v-paired.mean(); se=paired.std(ddof=1)/np.sqrt(n)
bridge=pd.DataFrame([dict(method='reflection formula',price=anal,SE=0),dict(method='terminal bridge quadrature',price=quadrature,SE=0),dict(method='terminal bridge antithetic Monte Carlo',price=mc,SE=se)])
bridge.to_csv(O/'bridge_check.csv',index=False)
# Common panel, latest model holdout, train-only bond-specific discount adjustment.
b=pd.read_csv(P/'refined_analysis/results/dated_bonds.csv'); old=pd.read_csv(P/'historical_analysis/results/historical_bond_pricing.csv').rename(columns={'economic_group':'issue','straight':'old_straight'})
b=b.merge(old[['date','issue','old_straight','converted_straight']],on=['date','issue'],validate='one_to_one')
common=b.groupby('date').issue.nunique(); dates=common[common==4].index.to_list(); cut=dates[int(len(dates)*.6)]; panel=b[b.date.isin(dates)].copy(); train=panel[panel.date<cut].copy(); test=panel[panel.date>=cut].copy()
cd=pd.read_csv(P/'refined_analysis/results/dated_cds.csv'); oi=pd.read_csv(P/'refined_analysis/results/dated_ois.csv')
def setup(x):
    co=cd[cd.date==x.date]; o=oi[oi.date==x.date]; nn=o['T'].to_numpy();zz=o.DF.to_numpy();ends=co['T'].to_numpy();haz=co.hazard.to_numpy();DF=lambda t:r.discount(t,nn,zz);S=lambda t:r.surv(t,ends,haz);c,p,acc,cs,st=r.terms(x.issue,x.date);return c,p,acc,st,S,DF
adj=[]
for x in train.itertuples():
    c,p,acc,st,S,DF=setup(x); z=brentq(lambda z:r.price(c,p,acc,st,S,lambda t:DF(t)*np.exp(-z*np.asarray(t)))-x.market,-.5,1);adj.append(z)
train['shift']=adj;means=train.groupby('issue')['shift'].mean(); test['adjusted']=[r.price(c,p,acc,st,S,lambda t:DF(t)*np.exp(-means[x.issue]*np.asarray(t))) for x in test.itertuples() for c,p,acc,st,S,DF in [setup(x)]]
rm=lambda x:float(np.sqrt(np.mean(np.asarray(x)**2)))
summary={}
for name,f in [('all',b),('balanced',panel),('train',train),('holdout',test)]:
    summary[name]={'n':len(f),'dates':f.date.nunique(),**{k:rm(f[k]-f.market) for k in ['old_straight','converted_straight','straight','callable']}}
summary['holdout']['adjusted']=rm(test.adjusted-test.market);summary['holdout']['start']=cut
# Paired moving block bootstrap: sample dates jointly across four bonds, 10-session blocks.
e=panel.assign(old2=(panel.converted_straight-panel.market)**2,new2=(panel.straight-panel.market)**2).groupby('date')[['old2','new2']].mean().to_numpy(); N=len(e); R=np.random.default_rng(918); delta=[]
for i in range(5000):
    idx=(R.integers(0,N,size=int(np.ceil(N/10)))[:,None]+np.arange(10))%N; means2=e[idx.ravel()[:N]].mean(axis=0);delta.append(np.sqrt(means2[0])-np.sqrt(means2[1]))
summary['paired_improvement_balanced_10day_block_ci']=np.quantile(delta,[.025,.5,.975]).tolist()
summary['lag1_errors_by_issue']={k:float(s.straight.sub(s.market).autocorr()) for k,s in panel.groupby('issue')}
# Indicative recovery sensitivity: refit to same conventional quotes, use recovery-of-face in both legs.
rec=[]
for date in dates:
    o=oi[oi.date==date]; nn=o['T'].to_numpy();zz=o.DF.to_numpy();DF=lambda t:r.discount(t,nn,zz);dt=pd.Timestamp(date); qs=r.old.cds.loc[date,r.old.LABELS].to_numpy(float)/1e4
    for R in [.2,.4,.6]:
        ends,haz,_=r.fit(dt,[r.maturity(dt,t) for t in r.old.TENS],DF,nn,spreads=qs,R=R);S=lambda t:r.surv(t,ends,haz)
        for x in panel[panel.date==date].itertuples():
            c,p,acc,cs,st=r.terms(x.issue,date);grid=np.unique(np.r_[st,p,np.linspace(st,p[-1],int(np.ceil((p[-1]-st)*365))+1)]);mid=(grid[:-1]+grid[1:])/2;dp=S(grid[:-1])-S(grid[1:]);pv=(c*np.sum(DF(p)*S(p))+100*DF(p[-1])*S(p[-1])+100*R*np.sum(DF(mid)*dp))/(DF(st)*S(st))-acc;rec.append([date,x.issue,R,pv,x.market])
rr=pd.DataFrame(rec,columns=['date','issue','recovery','model','market']);rr.to_csv(O/'recovery_sensitivity.csv',index=False);summary['recovery_rmse']={str(k):rm(s.model-s.market) for k,s in rr.groupby('recovery')};(O/'bond_audit.json').write_text(json.dumps(summary,indent=2));test.to_csv(O/'dated_holdout.csv',index=False)
# Observed coupons versus modeled par-equivalent; flat/controlled vs actual balances explicitly distinguished.
a=pd.read_csv(P/'refined_analysis/results/operating_pq.csv');a=a[(a.theta==.35)&(a.structure=='Combined')]; q=pd.read_csv(P/'results/enhanced/pricing_results.csv');q=q[q.structure=='Combined'];snap=pd.read_csv(P/'market_calibration/data/sofr_curve.csv');nn=np.array([r.yr(pd.Timestamp('2026-12-08'),x) for x in snap.date]);zz=snap.discount_factor.to_numpy();DF=lambda t:r.discount(t,nn,zz); t=np.arange(1,37)/12; B=1-np.arange(36)/36;rf=(1-np.sum(DF(t)/36))/np.sum(DF(t)*B/12)
rows=[]
for x in a.itertuples():
    coupon=g.LOANS[x.chip]['rate']; rows.append(dict(chip=x.chip,stated_pct=coupon*100,riskfree_par_pct=rf*100,observed_excess_bp=(coupon-rf)*1e4,model_combined_bp=x.par_spread_bp,unexplained_gap_bp=(coupon-rf)*1e4-x.par_spread_bp,model_price_at_stated=x.price_at_reference_coupon))
pd.DataFrame(rows).to_csv(O/'coupon_gap.csv',index=False)
quotes=pd.read_csv(P/'results/extension/peer_quote_statistics.csv'); vals=[]
for x in quotes.itertuples():
    if x.chip not in g.LOANS:continue
    sig=x.annualized_quote_vol; vals.append([x.chip,sig,sig*np.sqrt(10/chi2.ppf(.975,10)),sig*np.sqrt(10/chi2.ppf(.025,10))])
pd.DataFrame(vals,columns=['chip','annualized_quote_vol','iid_normal_95_low','iid_normal_95_high']).to_csv(O/'volatility_intervals.csv',index=False)
# Same synthetic hazard target, dated discount curve, explicit common collateral risk-price tilt.
# No market identification; risk price is conditional scenario. Keep path states fixed across theta and chip.
curves=pd.read_csv(P/'results/extension/normalized_collateral_curves.csv').set_index('month'); out=[]; timing=[]; M=36; dt=1/12; B=1-np.arange(M)/M;tm=t-dt/2; cfg=g.Scenario(paths=40000,seed=431);h0=g.bootstrap();state=g.q_states(cfg,h0);S=np.array([x[0].mean() for x in state['states']]);ann=np.sum(B*dt*DF(t)*S);pvp=np.sum(DF(t)*S/M)
for theta in [0,.35,.7]:
    for chip in ['H100','H200','B200','B300','B100 low','B100 base','B100 high']:
        f=np.exp(np.interp(tm,[0,1,2,3],np.log(curves[chip].to_numpy())));loss=[];recpv=0
        for k,(_,dp,W,U) in enumerate(state['states']):
            c=1/.8*f[k]*np.exp(-cfg.sigma*cfg.rho*theta*tm[k]-.5*cfg.sigma**2*tm[k]+cfg.sigma*(cfg.rho*W+np.sqrt(1-cfg.rho**2)*U));rv=np.minimum(B[k],.8*c);recpv+=DF(tm[k])*np.mean(dp*rv);loss.append(DF(tm[k])*np.mean(dp*(B[k]-rv)))
        spread=((1-pvp-recpv)/ann-rf)*1e4;out.append([chip,theta,spread]);timing.append([chip,theta,*np.array(loss).reshape(3,12).sum(axis=1)*100]);
pd.DataFrame(out,columns=['chip','collateral_risk_price','spread_bp']).to_csv(O/'controlled_ois_risk_premium.csv',index=False);pd.DataFrame(timing,columns=['chip','collateral_risk_price','year1_loss_pct','year2_loss_pct','year3_loss_pct']).to_csv(O/'controlled_loss_timing.csv',index=False)
print(bridge.to_string(index=False));print(json.dumps(summary,indent=2));print(pd.DataFrame(rows).to_string(index=False));print(pd.read_csv(O/'controlled_ois_risk_premium.csv').to_string(index=False));print(pd.read_csv(O/'volatility_intervals.csv').to_string(index=False))
