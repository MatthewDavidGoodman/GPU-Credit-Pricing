"""Historical CRWV credit calibration. Educational conventions; no ISDA or callable OAS claim."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import brentq,least_squares
from scipy.stats import norm
import json
ROOT=Path(__file__).resolve().parent; P=ROOT.parent; OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
D=P/'historical_market_data/clean'; M=P/'market_calibration/data'; ASOF='2026-12-08'; R=.4
rate=pd.read_csv(D/'sofr_swap_history.csv').pivot(index='date',columns='ticker',values='last_rate_pct').sort_index().loc[:ASOF]
cds=pd.read_csv(D/'cds_history.csv').pivot(index='date',columns='tenor_label',values='spread_bp').sort_index().loc[:ASOF]
bonds=pd.read_csv(D/'usd_straight_bond_model_inputs.csv').query('date<=@ASOF'); calls=pd.read_csv(D/'call_schedule_deduplicated.csv'); common=pd.read_csv(D/'common_full_coverage_dates.csv').date.tolist()
assert not bonds.duplicated(['date','economic_group']).any()
TENS=np.array([.5,1,2,3,4,5,7,10]); LABELS=['6Mo','1Year','2Year','3Year','4Year','5Year','7Year','10Year']
RT=np.r_[1/365,np.array([1,2,3,6,9])/12,np.arange(1,11)]; TK=['SOFRRATE Index']+['USOSFR'+x+' Curncy' for x in ['A','B','C','F','I']+list(map(str,range(1,11)))]
def discount(t,nodes,dfs): return np.exp(np.interp(np.asarray(t),np.r_[0,nodes],np.log(np.r_[1,dfs])))
def ois(q):
    # annual fixed ACT/360 approximation; spot lag, business-day and exact calendar omitted
    dfs=[]
    for t,k in zip(RT,q):
        if t<=1: z=1/(1+k*t*365/360)
        else:
            p=np.arange(1,int(t)); z=(1-k*365/360*np.sum(discount(p,RT[:len(dfs)],dfs)))/(1+k*365/360)
        if z<=0: raise ValueError('nonpositive DF')
        dfs.append(z)
    return np.asarray(dfs)
def ois_reprice(d):
    return np.array([(1-d[i])/(t*365/360*d[i]) if t<=1 else (1-d[i])/(365/360*np.sum(discount(np.arange(1,int(t)+1),RT,d))) for i,t in enumerate(RT)])
def survival(t,h):
    en=TENS[:len(h)]; start=np.r_[0,en[:-1]];return np.exp(-np.sum(np.clip(np.asarray(t)[...,None]-start,0,en-start)*h,axis=-1))
def legs(T,S,DF,R=R):
    p=np.arange(1,round(T*4)+1)/4; prev=p-.25
    grid=np.linspace(0,T,round(T*48)+1); a,b=grid[:-1],grid[1:]; mid=(a+b)/2; dp=S(a)-S(b); accr=mid-np.floor(mid*4)/4
    return (np.sum(.25*365/360*DF(p)*S(p))+np.sum(accr*365/360*DF(mid)*dp),(1-R)*np.sum(DF(mid)*dp))
def bootstrap(q,DF,convert=False):
    h=[]; errs=[]
    for T,s in zip(TENS,q):
        if convert:
            # approximate flat-curve conventional spread to fixed 500bp upfront
            def ff(x):
                a,p=legs(T,lambda t:np.exp(-x*np.asarray(t)),DF);return p-s*a
            flat=brentq(ff,0,8);a,p=legs(T,lambda t:np.exp(-flat*np.asarray(t)),DF);target=p-.05*a; coupon=.05
        else: target=0; coupon=s
        def f(x):
            a,p=legs(T,lambda t:survival(t,np.r_[h,x]),DF);return p-coupon*a-target
        h.append(brentq(f,0,8,xtol=1e-12))
        # root calculated before appending; evaluate using full fitted vector
        a,p=legs(T,lambda t:survival(t,np.array(h)),DF);errs.append(abs(p-coupon*a-target))
    return np.array(h),max(errs)
def bond_terms(group,date):
    _,c,mat=group.split('_');coupon=float(c)/2;dt=pd.Timestamp(date); m=pd.Timestamp(mat); dates=[]
    while m>dt:dates.append(m);m=m-pd.DateOffset(months=6)
    dates=sorted(dates);pay=np.array([(x-dt).days/365 for x in dates]); accrued=coupon*(dt-m).days/(dates[0]-m).days
    cs=calls[(calls.economic_group==group)&(calls.call_date>date)]
    return coupon,pay,accrued,[( (pd.Timestamp(x.call_date)-dt).days/365,x.call_price) for x in cs.itertuples()]
def clean_price(c,p,acc,S,DF,shift=0,recovery=R):
    g=np.unique(np.r_[p, np.linspace(0,p[-1],int(np.ceil(p[-1]*52))+1)]); mid=(g[:-1]+g[1:])/2;dp=S(g[:-1])-S(g[1:]);d=lambda t:DF(t)*np.exp(-shift*t)
    return c*np.sum(d(p)*S(p))+100*d(p[-1])*S(p[-1])+100*recovery*np.sum(d(mid)*dp)-acc
def tree(DF,S,c,p,acc,cs,sigma=.01,steps=12):
    # Ho-Lee recombining binomial; state prices fit DF at grid nodes. Independent deterministic hazard.
    n=max(1,int(np.ceil(p[-1]*steps))); dt=p[-1]/n; tt=np.arange(n+1)*dt; disc=DF(tt); sp=np.ones(1); discounts=[]
    for i in range(n):
        x=(2*np.arange(i+1)-i)*sigma*np.sqrt(dt); raw=np.exp(-x*dt); a=np.log(np.dot(sp,raw)/disc[i+1])/dt; d=raw*np.exp(-a*dt); discounts.append(d); w=sp*d/2;sp=np.r_[w,0]+np.r_[0,w]
    coupon=np.zeros(n+1);call={}
    for t in p:coupon[max(1,round(t/dt))]+=c
    for t,k in cs:
        j=max(1,round(t/dt));
        if j<n:call[j]=min(call.get(j,np.inf),k)
    sv=S(tt); surv=sv[1:]/sv[:-1]; v=np.full(n+1,100.); w=v.copy()
    for i in range(n-1,-1,-1):
        # midpoint recovery of face; coupon paid before exercise, on survival only
        d=discounts[i];vn=v+coupon[i+1];wn=w+coupon[i+1];v=d*surv[i]*(vn[:-1]+vn[1:])/2+np.sqrt(d)*(1-surv[i])*100*R;w=d*surv[i]*(wn[:-1]+wn[1:])/2+np.sqrt(d)*(1-surv[i])*100*R
        if i in call:v=np.minimum(v,call[i])
    return float(v[0]-acc),float(w[0]-acc),float(abs(sp.sum()-disc[-1]))

def run():
    curve_rows=[]; ois_rows=[]; pr=[]; bad=[]; state={}; rep=[]
    dates=rate.dropna().index.intersection(cds.dropna().index)
    for date in dates:
        q=rate.loc[date,TK].to_numpy(float)/100; d=ois(q); DF=lambda t:discount(t,RT,d); quotes=cds.loc[date,LABELS].to_numpy(float)/1e4
        try:h,e=bootstrap(quotes,DF); hc,ec=bootstrap(quotes,DF,True)
        except ValueError as ex:bad.append({'date':date,'reason':str(ex)});continue
        state[date]=(d,h,hc); rep.append([date,max(abs(ois_reprice(d)-q))*1e4,e,ec]);
        for t,k,z in zip(RT,q,d):ois_rows.append([date,t,k*100,z,-np.log(z)/t*100])
        for t,s,l,lc in zip(TENS,quotes,h,hc):curve_rows.append([date,t,s*1e4,l,lc,1-survival(t,h),1-survival(t,hc)])
        S=lambda t:survival(t,h); SC=lambda t:survival(t,hc)
        for b in bonds[bonds.date==date].itertuples():
            if not np.isfinite(b.mid_price):continue
            c,p,acc,cs=bond_terms(b.economic_group,date); m=b.mid_price
            plain=clean_price(c,p,acc,S,DF); converted=clean_price(c,p,acc,SC,DF)
            cv,nc,err=tree(DF,S,c,p,acc,cs); option=max(0,nc-cv); assert cv<=nc+1e-8 and err<1e-9
            # apply option value to fine-grid straight price to isolate exercise effect from grid error
            model=plain-option
            f=lambda z:clean_price(c,p,acc,S,DF,z)-m
            try:adj=brentq(f,-.5,1.)*1e4
            except ValueError:adj=np.nan
            try:z=brentq(lambda z:clean_price(c,p,acc,lambda t:np.ones_like(t),DF,z,0)-m,-.5,1)*1e4
            except ValueError:z=np.nan
            a,l=legs(min(10,round(p[-1]*4)/4),S,DF); par=l/a*1e4
            pr.append([date,b.economic_group,b.selected_security_id,m,plain,converted,option,model,plain-m,model-m,adj,z,par,z-par,err])
    cv=pd.DataFrame(curve_rows,columns=['date','tenor','spread_bp','hazard_par_proxy','hazard_converted_proxy','pd_par_proxy','pd_converted_proxy']); cv.to_csv(OUT/'daily_cds_curves.csv',index=False)
    pd.DataFrame(ois_rows,columns=['date','tenor','quote_pct','discount_factor','zero_pct']).to_csv(OUT/'daily_ois_curves.csv',index=False)
    pd.DataFrame(rep,columns=['date','ois_max_error_bp','cds_max_pv_error','converted_max_pv_error']).to_csv(OUT/'curve_repricing_checks.csv',index=False);pd.DataFrame(bad,columns=['date','reason']).to_csv(OUT/'curve_failures.csv',index=False)
    b=pd.DataFrame(pr,columns=['date','economic_group','security','market','straight','converted_straight','call_option','callable','straight_error','callable_error','cds_discount_adjustment_bp','bond_z_bp','cds_par_matched_rounded_bp','z_minus_cds_bp','tree_df_error']);b.to_csv(OUT/'historical_bond_pricing.csv',index=False)
    # chronological holdout: fixed per-bond mean residual adjustment from first 60% common dates, no held-out bond prices used in fitting.
    complete=sorted(set(common)&set(state));cut=complete[int(len(complete)*.6)]; bc=b[b.date.isin(complete)].copy(); train=bc[bc.date<cut]; test=bc[bc.date>=cut].copy(); adj=train.groupby('economic_group').cds_discount_adjustment_bp.mean().to_dict();pred=[]
    for x in test.itertuples():
        d,h,_=state[x.date];DF=lambda t:discount(t,RT,d);S=lambda t:survival(t,h); c,p,acc,cs=bond_terms(x.economic_group,x.date);pred.append(clean_price(c,p,acc,S,DF,adj[x.economic_group]/1e4))
    test['train_only_adjusted']=pred;test['adjusted_error']=test.train_only_adjusted-test.market;test.to_csv(OUT/'chronological_holdout.csv',index=False)
    # weekly/monthly call grid sensitivity on valuation date and early common date
    ts=[]
    for x in bc[bc.date.isin([complete[0],complete[-1]])].itertuples():
        d,h,_=state[x.date];DF=lambda t:discount(t,RT,d);S=lambda t:survival(t,h);c,p,acc,cs=bond_terms(x.economic_group,x.date)
        for sig in [0,.01,.02]:
            for n in [12,52]:
                a,z,e=tree(DF,S,c,p,acc,cs,sig,n);ts.append([x.date,x.economic_group,sig,n,z-a,e])
    pd.DataFrame(ts,columns=['date','group','rate_vol','steps_per_year','option_value','df_error']).to_csv(OUT/'call_sensitivity.csv',index=False)
    # rolling 60-return Merton inversion, point-in-time share counts and matching published liabilities
    eq=pd.read_csv(M/'equity_closes.csv').sort_values('date');eq['vol']=np.log(eq.close_usd).diff().rolling(60).std()*np.sqrt(252); sh=pd.read_csv(M/'shares_reported.csv').sort_values('filing_date');bs=pd.read_csv(M/'quarterly_balance_sheet_usd_millions.csv').set_index('period_end'); sr=[]
    for x in eq.dropna().itertuples():
        if x.date not in state:continue
        known=sh[sh.filing_date<=x.date]
        if known.empty:continue
        y=known.iloc[-1]; period='2026-09-30' if y['asof']=='2026-10-30' else '2026-06-30'; E=x.close_usd*(y.class_a+y.class_b+y.class_c)/1e9; d,h,_=state[x.date];r=-np.log(discount(1,RT,d));
        for bound in ['default_point_ex_leases','default_point_incl_leases']:
            debt=bs.loc[period,bound]/1000
            def f(z):
                V,s=np.exp(z);d1=(np.log(V/debt)+r+.5*s*s)/s;d2=d1-s;e=V*norm.cdf(d1)-debt*np.exp(-r)*norm.cdf(d2);return [np.log(e/E),np.log(s*V*norm.cdf(d1)/e/x.vol)]
            fit=least_squares(f,np.log([E+debt,.5]),xtol=1e-11,gtol=1e-11,ftol=1e-11);V,s=np.exp(fit.x);assert max(abs(np.array(f(fit.x))))<1e-7;H=.8*debt; mu=r-.5*s*s;log=np.log(V/H);hit=norm.cdf((-log-mu)/s)+np.exp(-2*mu*log/s**2)*norm.cdf((-log+mu)/s);u=np.log(debt/H);term=norm.cdf((u-log-mu)/s)-norm.cdf((-log-mu)/s)-np.exp(-2*mu*log/s**2)*(norm.cdf((u+log-mu)/s)-norm.cdf((log-mu)/s));sr.append([x.date,bound,period,y.filing_date,E,x.vol,V,s,norm.cdf(-(np.log(V/debt)+mu)/s),hit+term,1-survival(1,h)])
    s=pd.DataFrame(sr,columns=['date','boundary','balance_sheet_period','filing_date','equity_bn','equity_vol','asset_bn','asset_vol','merton_pd1','black_cox_pd1','cds_pd1']);s.to_csv(OUT/'rolling_structural.csv',index=False)
    rm=lambda x:float(np.sqrt(np.mean(np.asarray(x)**2)))
    summary=dict(curve_dates=len(state),failed_dates=len(bad),bond_observations=len(b),common_dates=len(complete),common_observations=len(bc),first=complete[0],last=complete[-1],straight_rmse=rm(b.straight_error),callable_rmse=rm(b.callable_error),converted_rmse=rm(b.converted_straight-b.market),common_straight_rmse=rm(bc.straight_error),common_callable_rmse=rm(bc.callable_error),mean_call_option=float(b.call_option.mean()),max_call_option=float(b.call_option.max()),basis_median_bp=float(b.z_minus_cds_bp.median()),basis_adj_median_bp=float(b.cds_discount_adjustment_bp.median()),holdout_start=cut,holdout_n=len(test),holdout_raw_rmse=rm(test.straight_error),holdout_adjusted_rmse=rm(test.adjusted_error),rolling_dates=s.date.nunique(),rolling_start=s.date.min(),rolling_end=s.date.max(),max_ois_error_bp=max(x[1] for x in rep),max_cds_pv_error=max(x[2] for x in rep),max_converted_pv_error=max(x[3] for x in rep),max_tree_df_error=float(b.tree_df_error.max()))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));return state
if __name__=='__main__':run()
