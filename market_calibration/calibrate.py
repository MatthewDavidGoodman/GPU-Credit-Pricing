"""Corporate credit calibration, 8 Dec 2026. Python 3, numpy/pandas/scipy.
Not an ISDA implementation: midpoint daily integration, unadjusted coupon dates,
clean upfront approximation and no settlement lag. Bond calls ignored; EUR excluded.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import norm
from scipy.integrate import quad
ROOT=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
DATA=ROOT/'data'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
ASOF=pd.Timestamp('2026-12-08'); R=.4
cds=pd.read_csv(DATA/'cds_quotes.csv',parse_dates=['maturity']); sofr=pd.read_csv(DATA/'sofr_curve.csv',parse_dates=['date']); bonds=pd.read_csv(DATA/'bonds.csv',parse_dates=['maturity']); equity=pd.read_csv(DATA/'equity_closes.csv',parse_dates=['date']); shares=pd.read_csv(DATA/'shares_reported.csv'); bs=pd.read_csv(DATA/'quarterly_balance_sheet_usd_millions.csv').iloc[-1]
def years(x): return np.asarray((pd.to_datetime(x)-ASOF)/pd.Timedelta(days=365),float)
ct=np.r_[0,years(sofr.date)]; ld=np.r_[0,np.log(sofr.discount_factor)]
def DF(t): return np.exp(np.interp(np.asarray(t),ct,ld))
ends=years(cds.maturity)
def surv(t,h,ends=ends):
    en=np.asarray(ends[:len(h)]); starts=np.r_[0,en[:-1]]
    return np.exp(-np.sum(np.clip(np.asarray(t)[...,None]-starts,0,en-starts)*h,axis=-1))
def schedule(mat,months):
    d=pd.Timestamp(mat); dates=[]
    while d>ASOF:
        dates.append(d); d=d-pd.DateOffset(months=months)
    return np.array([max(0.,float(years(d))) for d in sorted(dates)]),d
# Cash flow integration on a fine time grid; survival-weighted scheduled coupon plus accrual on default.
def legs(mat,S,recovery=R):
    pay,_=schedule(mat,3); prev=np.r_[0,pay[:-1]]; delta=(pay-prev)*365/360
    grid=np.unique(np.r_[0,pay,np.linspace(0,pay[-1],int(np.ceil(pay[-1]*365))+1)])
    mid=(grid[1:]+grid[:-1])/2; dp=S(grid[:-1])-S(grid[1:]); idx=np.searchsorted(pay,mid)
    a=np.sum(delta*DF(pay)*S(pay))+np.sum((mid-prev[idx])*365/360*DF(mid)*dp)
    prot=(1-recovery)*np.sum(DF(mid)*dp)
    return a,prot
# Fit upfronts at a running coupon of 500 bp, then compute running par equivalent.
def bootstrap(recovery=R, mode='upfront'):
    hs=[]
    for i,row in cds.iterrows():
        def f(h):
            a,p=legs(row.maturity,lambda t:surv(t,np.r_[hs,h]),recovery)
            return p-.05*a-row.upfront_pct/100 if mode=='upfront' else p-row.spread_bp/1e4*a
        hs.append(brentq(f,0,5,xtol=1e-13))
    return np.array(hs)
h=bootstrap(); hpar=bootstrap(mode='spread'); S=lambda t:surv(t,h)
rows=[]
for i,row in cds.iterrows():
    a,p=legs(row.maturity,S); ap,pp=legs(row.maturity,lambda t:surv(t,hpar))
    rows.append(dict(maturity=row.maturity.date(),years=ends[i],quote_spread_bp=row.spread_bp,quote_upfront_pct=row.upfront_pct,hazard_pct=100*h[i],model_upfront_pct=100*(p-.05*a),par_spread_bp=1e4*p/a,model_pd_pct=100*(1-S(ends[i])),bloomberg_pd_pct=100*row.bloomberg_pd,spread_fit_hazard_pct=100*hpar[i],spread_fit_upfront_pct=100*(pp-.05*ap)))
curve=pd.DataFrame(rows);curve.to_csv(OUT/'cds_calibration.csv',index=False)
# Snapshot-based Merton/KMV simultaneous inversion (not a proprietary EDF or daily iterative KMV).
E=equity.close_usd.iloc[-1]*(shares.iloc[0][['class_a','class_b','class_c']].astype(float).sum())/1e9
r=-np.log(DF(1.)); vols={}
for label,n in [('3m',65),('6m',len(equity))]:
    v=equity.tail(n); vols[label]=np.log(v.close_usd).diff().dropna().std(ddof=1)*np.sqrt(252)
def merton(V,D,sig,T,r):
    d1=(np.log(V/D)+(r+.5*sig**2)*T)/(sig*np.sqrt(T)); d2=d1-sig*np.sqrt(T)
    eq=V*norm.cdf(d1)-D*np.exp(-r*T)*norm.cdf(d2)
    return eq,sig*V*norm.cdf(d1)/eq,norm.cdf(-d2),V-eq
struct=[]; comparisons=[]
for window,ev in vols.items():
    for boundary in ['default_point_ex_leases','default_point_incl_leases']:
        D=bs[boundary]/1000
        def fun(x):
            e,s,_,_=merton(*[np.exp(x[0]),D,np.exp(x[1]),1.,r]);return [np.log(e/E),np.log(s/ev)]
        fit=least_squares(fun,np.log([E+D,.5]),xtol=1e-13,ftol=1e-13,gtol=1e-13); V,sig=np.exp(fit.x)
        assert max(abs(np.array(fun(fit.x))))<1e-8
        # Q-distance and illustrative physical drift scenarios. No estimated P drift claim.
        struct.append(dict(window=window,boundary=boundary,equity_bn=E,equity_vol_pct=100*ev,default_point_bn=D,asset_value_bn=V,asset_vol_pct=100*sig,Q_PD_1Y_pct=100*merton(V,D,sig,1,r)[2],P_PD_1Y_mu0_pct=100*norm.cdf(-(np.log(V/D)-.5*sig**2)/sig),P_PD_1Y_mu10_pct=100*norm.cdf(-(np.log(V/D)+.10-.5*sig**2)/sig)))
        for T in [1.,2.,3.,4.,5.]:
            rt=-np.log(DF(T))/T; H=.8*D; mu=rt-.5*sig**2; x=np.log(V/H)
            pdhit=norm.cdf((-x-mu*T)/(sig*np.sqrt(T)))+np.exp(-2*mu*x/sig**2)*norm.cdf((-x+mu*T)/(sig*np.sqrt(T)))
            e,_,pdq,debt=merton(V,D,sig,T,rt)
            # Continuous barrier, debt recovery H at passage and min(V_T,D) at maturity.
            # Down-and-out call with H<D. Asset value minus equity under martingale assumptions.
            mirror=merton(H*H/V,D,sig,T,rt)[0]
            bc_debt=V-e+(H/V)**(2*rt/sig**2-1)*mirror
            # Terminal default can occur even without barrier passage; compute surviving terminal shortfall.
            y=np.log(D/H); sd=sig*np.sqrt(T)
            killed_shortfall=(norm.cdf((y-x-mu*T)/sd)-norm.cdf((-x-mu*T)/sd))-np.exp(-2*mu*x/sig**2)*(norm.cdf((y+x-mu*T)/sd)-norm.cdf((x-mu*T)/sd))
            comparisons.append(dict(window=window,boundary=boundary,years=T,Merton_PD_pct=100*pdq,BC_barrier_PD_pct=100*pdhit,BC_total_PD_pct=100*(pdhit+killed_shortfall),Merton_zc_spread_bp=1e4*(np.log(D/debt)/T-rt),BC_zc_spread_bp=1e4*(np.log(D/bc_debt)/T-rt),CDS_curve_PD_pct=100*(1-S(T))))
struct=pd.DataFrame(struct); structural=pd.DataFrame(comparisons);struct.to_csv(OUT/'merton_calibration.csv',index=False);structural.to_csv(OUT/'structural_comparison.csv',index=False)
# Coupon bond valuation (senior unsecured USD only), approximate recovery of face at default.
def bond_price(row,S,recovery=R,liquidity=0.):
    pay,prior=schedule(row.maturity,6); first=ASOF+pd.Timedelta(days=round(pay[0]*365));
    # Actual days fraction within semiannual coupon period, no settlement lag.
    accrued=row.coupon_pct/2*(ASOF-prior).days/(first-prior).days
    grid=np.unique(np.r_[0,pay,np.linspace(0,pay[-1],int(np.ceil(pay[-1]*365))+1)])
    mid=(grid[1:]+grid[:-1])/2; dp=S(grid[:-1])-S(grid[1:]); d=lambda t:DF(t)*np.exp(-liquidity*t)
    dirty=np.sum(row.coupon_pct/2*d(pay)*S(pay))+100*d(pay[-1])*S(pay[-1])+100*recovery*np.sum(d(mid)*dp)
    return dirty-accrued
usd=bonds[bonds.currency=='USD'].copy(); fitrows=[]
for _,b in usd.iterrows():
    model=bond_price(b,S); mkt=b.clean_price_assumed; T=float(years(b.maturity))
    bh=brentq(lambda z:bond_price(b,lambda t:np.exp(-z*np.asarray(t)))-mkt,0,5)
    z=brentq(lambda z:bond_price(b,lambda t:np.ones_like(np.asarray(t)),0,z)-mkt,-.1,1)
    adj=brentq(lambda z:bond_price(b,S,R,z)-mkt,-.5,.5)
    fitrows.append(dict(security=b.security,coupon_pct=b.coupon_pct,maturity=b.maturity.date(),market_price=mkt,CDS_implied_clean_price=model,model_minus_market=model-mkt,flat_bond_implied_hazard_pct=100*bh,bond_Z_spread_bp=1e4*z,CDS_equivalent_par_bp=1e4*legs(b.maturity,S)[1]/legs(b.maturity,S)[0],CDS_price_adjustment_bp=1e4*adj))
fitb=pd.DataFrame(fitrows);fitb.to_csv(OUT/'bond_validation.csv',index=False)
# A parsimonious corporate bond-only fit; leave-one-out validation.
def fitflat(frame):
    return least_squares(lambda x:[bond_price(b,lambda t:np.exp(-x[0]*np.asarray(t)))-b.clean_price_assumed for _,b in frame.iterrows()],[.15],bounds=(0,5)).x[0]
flat=fitflat(usd); loo=[]
for i,b in usd.iterrows():
    hh=fitflat(usd.drop(index=i));loo.append(dict(security=b.security,fit_hazard_pct=100*hh,predicted_price=bond_price(b,lambda t:np.exp(-hh*np.asarray(t))),observed=b.clean_price_assumed))
pd.DataFrame(loo).to_csv(OUT/'bond_leave_one_out.csv',index=False)
# Recovery sensitivity: rebootstrap at each recovery assumption; check bond prediction.
recrows=[]
for recovery in [.2,.3,.4,.5]:
    try:
        hh=bootstrap(recovery);ss=lambda t:surv(t,hh);res=np.array([bond_price(b,ss,recovery)-b.clean_price_assumed for _,b in usd.iterrows()]);recrows.append(dict(recovery=recovery,PD3=1-ss(3.),PD5=1-ss(5.),bond_rmse=np.sqrt(np.mean(res**2))))
    except ValueError:recrows.append(dict(recovery=recovery,PD3=np.nan,PD5=np.nan,bond_rmse=np.nan))
pd.DataFrame(recrows).to_csv(OUT/'recovery_sensitivity.csv',index=False)
print('Equity close count:',len(equity),'volatility:',vols,'equity BN:',E)
print(curve.round(4).to_string(index=False));print(struct.round(4).to_string(index=False));print(structural.round(3).to_string(index=False));print(fitb.round(3).to_string(index=False));print('CDS-implied bond RMSE:',np.sqrt(np.mean(fitb.model_minus_market**2)),'Bond-only flat hazard:',flat)
assert np.max(np.abs(curve.model_upfront_pct-curve.quote_upfront_pct))<1e-7
assert np.all(h>=0)
assert np.all(np.diff(S(np.linspace(0,ends[-1],500)))<=1e-10)
assert np.max(np.abs(DF(ct[1:])-sofr.discount_factor))<1e-10
