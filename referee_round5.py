"""Coupon-consistent joint scenario ensemble and reserve sensitivity, limited recourse.
Uniform draws are scenarios, not a posterior or confidence interval. Inputs are local.
"""
from referee_round4 import op, P, O, M, dt, t, DF, B, rf, chips
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import chi2
from concurrent.futures import ProcessPoolExecutor
import argparse

class Limited:
    def __init__(self, chip, theta=.35, util=.8, decay=.2, haircut=.2, lag=0,
                 rental_sigma=None, contract_share=0., offtake_hazard=.10, contract_months=24, n=5000):
        f=op.loans.loc[chip]; p=float(f.principal_usd); v=float(f.original_collateral_usd); count=int(f.gpu_count)
        self.stated=float(f.stated_rate); self.n=n; self.d=DF(t); self.a=self.d*B*dt
        rent=float(op.quotes.loc[chip,'latest_quote']); sig=float(op.quotes.loc[chip,'annualized_quote_vol']) if rental_sigma is None else rental_sigma
        w=op.W[:n]-theta*t; u=op.U[:n]; z=op.Z[:n]; factor=op.rho*w+np.sqrt(1-op.rho**2)*u
        prices=rent*op.receipt*np.exp(np.log(1-decay)*t-.5*sig**2*t+sig*factor)
        utilization=expit(logit(util)+op.uvol*(.6*w+.8*z))
        trigger=np.random.default_rng(511).exponential(size=n)
        intensity=offtake_hazard*np.exp(-.6*np.c_[np.zeros(n),op.W[:n,:-1]]-.5*.6**2*np.r_[0,t[:-1]])
        active=(np.cumsum(intensity*dt,axis=1)<trigger[:,None])&(np.arange(M)[None,:]<contract_months)
        share=contract_share*active; delivered=share*util+(1-share)*utilization
        energy=count*730*op.pue*op.eprice*(op.aux+op.kw[chip]*(op.idle+(1-op.idle)*delivered))
        self.cf=((count*730*(share*util*rent*op.receipt+(1-share)*utilization*prices)-energy-count*op.fixed)/p).T.copy()
        k=np.minimum(np.arange(M)+lag,M-1); rt=t[k]
        mean=np.exp(np.interp(rt,[0,1,2,3],np.log(op.curves[chip].to_numpy())))
        coll=v/p*mean*np.exp(-.5*op.sigc**2*rt+op.sigc*(op.rho*w[:,k]+np.sqrt(1-op.rho**2)*u[:,k]))
        self.rec=np.minimum(B,(1-haircut)*coll*DF(rt)/self.d).T.copy()
    def evaluate(self,coupon,resize=True):
        ds=1/M+coupon*B*dt; cap=(1/M+(coupon if resize else self.stated)*B*dt)[:3].sum()
        reserve=np.full(self.n,cap); alive=np.ones(self.n,bool); default=np.full(self.n,-1); recovery=0.; s=[]
        for k in range(M):
            bad=alive&(self.cf[k]+reserve<ds[k]);default[bad]=k;alive[bad]=False
            recovery+=self.d[k]*self.rec[k,bad].sum()/self.n
            reserve=np.minimum(cap,np.maximum(0,reserve+self.cf[k]-ds[k]));s.append(alive.mean())
        ann=np.dot(self.a,s);pv=np.dot(self.d/M,s)+coupon*ann+recovery
        return pv-1,1-s[-1],cap,default
    def solve(self,resize=True):
        # Discrete MC prices can jump at default thresholds: check residuals and report failures.
        grid=np.linspace(0,.30,16); y=[self.evaluate(c,resize)[0] for c in grid]
        roots=[brentq(lambda c:self.evaluate(c,resize)[0],a,b,xtol=2e-9) for a,b,x,z in zip(grid[:-1],grid[1:],y[:-1],y[1:]) if x*z<0]
        roots += [float(c) for c,v in zip(grid,y) if abs(v)<1e-10];roots=sorted(set(roots))
        if not roots:return dict(status='no_root',n_roots=0,spread_bp=np.nan,PD=np.nan,residual_points=np.nan)
        c=roots[0];err,pd_,cap,_=self.evaluate(c,resize)
        return dict(status='root' if abs(err)<.0003 else 'residual_failure',n_roots=len(roots),coupon=c,spread_bp=(c-rf)*1e4,PD=pd_,reserve_fraction=cap,residual_points=100*err)

def draw_task(args):
    chip,j,experiment,params=args
    x=Limited(chip,**params);return dict(chip=chip,draw=j,experiment=experiment,**params,**x.solve())

def main(workers=4):
    reserves=[]
    for chip in chips:
        x=Limited(chip,n=40000)
        for resize in [False,True]:
            r=x.solve(resize);reserves.append(dict(chip=chip,reserve_rule='trial_coupon' if resize else 'stated_coupon',**r))
            c=r['coupon']; a,d=op.calc(chip,.35,n=40000,coupon=c,reserve_coupon=None if resize else x.stated)
            q=x.evaluate(c,resize); assert np.array_equal(d,q[3]);assert abs(a[0]['price_at_reference_coupon']-100*(1+q[0]))<1e-8
    pd.DataFrame(reserves).to_csv(O/'round5_reserve_sensitivity.csv',index=False);print(pd.DataFrame(reserves).to_string(index=False),flush=True)
    jobs=[]
    for chip in chips:
        rng=np.random.default_rng(20261210);sig=float(op.quotes.loc[chip,'annualized_quote_vol']);lo=sig*np.sqrt(10/chi2.ppf(.975,10));hi=sig*np.sqrt(10/chi2.ppf(.025,10))
        for j in range(150):
            util=rng.uniform(.65,.9);decay=rng.uniform(.10,.30);haircut=rng.uniform(.10,.35);theta=rng.uniform(0,.7);rs=rng.uniform(lo,hi);lag=int(rng.integers(0,5));cs=rng.uniform(0,.9)
            for exp,share in [('spot_only',0.),('mixed_contract',cs)]:
                jobs.append((chip,j,exp,dict(util=util,decay=decay,haircut=haircut,theta=theta,rental_sigma=rs,lag=lag,contract_share=share,n=5000)))
    with ProcessPoolExecutor(max_workers=workers) as pool: rows=list(pool.map(draw_task,jobs,chunksize=3))
    out=pd.DataFrame(rows);out.to_csv(O/'round5_joint_coupon_scenarios.csv',index=False)
    ok=out[out.status=='root']; summary=ok.groupby(['chip','experiment']).spread_bp.quantile([.05,.5,.95]).unstack();summary.columns=['p05','median','p95'];summary['valid']=ok.groupby(['chip','experiment']).size();summary['multiple_roots']=ok.groupby(['chip','experiment']).n_roots.apply(lambda x:(x>1).sum());summary.to_csv(O/'round5_joint_summary.csv')
    print(summary.to_string(),flush=True);print(out.status.value_counts(),flush=True);assert len(out)==900;assert (ok.residual_points.abs()<.03).all()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);main(p.parse_args().workers)
