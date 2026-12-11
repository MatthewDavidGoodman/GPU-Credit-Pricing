"""Distinguish rent/collateral innovation correlation from systematic loading.
Common paths, endogenous coupon, identical survival in the paired Cox model.
Run after round 5. All private parameters remain scenarios.
"""
from referee_round5 import Limited, op, P, O, M, dt, t, DF, B, rf
import numpy as np
import pandas as pd
from scipy.optimize import brentq
N=40000

def matched(default, rec, beta=.4):
    n=len(default); dp=(default[:,None]==np.arange(M)); target=((default[:,None]<0)|(default[:,None]>np.arange(M))).mean(0)
    ann=np.sum(DF(t)*B*dt*target); pr=np.sum(DF(t)*target/M)
    def value(weights):
        loss=np.sum(DF(t)*np.mean(weights*(B-rec),axis=0)); exposure=np.sum(DF(t)*B*weights.mean(0)); recovery=np.sum(DF(t)*np.mean(weights*rec,axis=0))
        return ((1-pr-recovery)/ann-rf)*1e4,loss/exposure
    S=np.ones(n); weights=[]
    for k in range(M):
        wq=op.W[:n,k-1] if k else 0.; mult=np.exp(-beta*wq-.5*beta**2*k*dt)
        if abs(S.mean()-target[k])<1e-13: after=S.copy()
        else:
            a=brentq(lambda z:np.mean(S*np.exp(-z*mult*dt))-target[k],0,1000,xtol=1e-13);after=S*np.exp(-a*mult*dt)
        weights.append(S-after); S=after
        assert abs(S.mean()-target[k])<1e-10
    co=np.array(weights).T; a,b=value(dp); c,d=value(co)
    return a,b,c,d

def main():
    # Original rent and collateral innovations are identical. Hold their common
    # systematic loadings fixed while varying total correlation by rotating
    # collateral idiosyncratic shocks; retain marginal Q drift and variance.
    original=op.rho; theta=.35; v=np.cumsum(np.random.default_rng(611).standard_normal((N,M))*np.sqrt(dt),axis=1)
    f=op.loans.loc['B200']; ltv=float(f.principal_usd/f.original_collateral_usd)
    mean=np.exp(np.interp(t,[0,1,2,3],np.log(op.curves['B200'].to_numpy())))
    rows=[]
    for experiment,levels in [('joint_systematic_loading',[.3,.65,.9]),('rent_collateral_correlation',[.3,.65,.9,1.])]:
        for level in levels:
            rho=level if experiment=='joint_systematic_loading' else original
            q=1. if experiment=='joint_systematic_loading' else level
            k=(q-rho*rho)/(1-rho*rho); assert -1-1e-12<=k<=1+1e-12;k=np.clip(k,-1,1)
            try:
                op.rho=rho; x=Limited('B200',theta=theta,n=N)
            finally:op.rho=original
            w=op.W[:N]-theta*t; u=op.U[:N]
            shock=rho*w+np.sqrt(1-rho**2)*(k*u+np.sqrt(1-k*k)*v)
            C=mean/ltv*np.exp(-.5*op.sigc**2*t+op.sigc*shock); rec=np.minimum(B,.8*C)
            x.rec=rec.T.copy()
            for resize in [False,True]:
                a=x.solve(resize); assert a['status']=='root' and a['n_roots']==1
                err,pd_,cap,default=x.evaluate(a['coupon'],resize)
                so,lo,sc,lc=matched(default,rec)
                assert abs(so-a['spread_bp'])<.3
                rows.append(dict(experiment=experiment,level=level,rho_W=rho,rent_collateral_corr=q,reserve_rule='trial_coupon' if resize else 'stated_coupon',operating_bp=so,cox_bp=sc,gap_bp=so-sc,operating_LGD=lo,cox_LGD=lc,PD3=pd_,root_spread_bp=a['spread_bp'],residual_points=a['residual_points']))
    out=pd.DataFrame(rows);out.to_csv(O/'round6_loading_sensitivity.csv',index=False)
    ref=out.query("experiment=='rent_collateral_correlation' and level==1")
    old=pd.read_csv(O/'round5_reserve_sensitivity.csv').query("chip=='B200'")
    np.testing.assert_allclose(ref.root_spread_bp,old.spread_bp,atol=1e-6,rtol=0)
    print(out.to_string(index=False),flush=True)
    j=pd.read_csv(O/'round5_joint_coupon_scenarios.csv').query("chip=='B200' and experiment=='spot_only'")
    par=['util','decay','haircut','theta','rental_sigma','lag']; med=j[par].median();print('B200 joint draw medians:',med.to_dict(),flush=True)
    params=med.to_dict();params['lag']=int(round(params['lag'])); params['n']=N
    rr=[]
    for label,over in [('componentwise_medians',{}),('reference_util',{'util':.8}),('reference_vol',{'rental_sigma':float(op.quotes.loc['B200','annualized_quote_vol'])}),('zero_lag',{'lag':0}),('all_three_reference',{'util':.8,'rental_sigma':float(op.quotes.loc['B200','annualized_quote_vol']),'lag':0})]:
        kw=params|over;ans=Limited('B200',**kw).solve(True);rr.append(dict(case=label,**kw,**ans))
    pd.DataFrame(rr).to_csv(O/'round6_ensemble_diagnostic.csv',index=False);print(pd.DataFrame(rr).to_string(index=False),flush=True)
if __name__=='__main__':main()
