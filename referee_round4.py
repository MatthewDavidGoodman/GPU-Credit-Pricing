"""Coupon-consistent operating scenarios and matched-survival/recovery comparison.
All parameters are conditional; no private market calibration. Run after round 3.
Common random numbers and month-end settlement for both matched models.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq
P=Path(__file__).resolve().parent; O=P/'referee_results';O.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'refined_analysis'));import operating_scenarios as op
M=op.M; dt=op.DT; t=op.t; DF=op.DF; B=1-np.arange(M)/M; rf=(1-np.sum(DF(t)/M))/np.sum(DF(t)*B*dt)
chips=['H200','B200','B300']; structures=['Limited','Guarantee','Warranty','Combined']
def solve(chip, structure='Limited', theta=.35, n=40000, **kwargs):
    # Hold reserve funding at the original contractual amount; debt service changes with coupon.
    stated=float(op.loans.loc[chip,'stated_rate']); cache={}
    def ev(c):
        if c not in cache:
            rows,default=op.calc(chip,theta,n=n,coupon=c,reserve_coupon=stated,**kwargs)
            cache[c]=(next(r for r in rows if r['structure']==structure),default)
        return cache[c]
    def residual(c):return ev(c)[0]['price_at_reference_coupon']/100-1
    grid=np.linspace(0,.30,16); y=[residual(c) for c in grid]
    roots=[brentq(residual,a,b,xtol=2e-9) for a,b,x,z in zip(grid[:-1],grid[1:],y[:-1],y[1:]) if x*z<0]
    roots+= [c for c,v in zip(grid,y) if abs(v)<1e-10];roots=sorted(set(roots))
    if not roots: return {'chip':chip,'structure':structure,'theta':theta,'status':'no root on [0,30%]','n_roots':0},None
    c=roots[0]; row,default=ev(c); old,_=ev(stated); trial=rf+old['par_spread_bp']/1e4; trialrow,_=ev(trial)
    ans=dict(chip=chip,structure=structure,theta=theta,n=n,status='root',n_roots=len(roots),all_roots=';'.join(str(x) for x in roots),stated_coupon=stated,old_fixed_path_bp=old['par_spread_bp'],old_PD=old['PD'],PD_at_old_par_coupon=trialrow['PD'],root_coupon=c,root_spread_bp=(c-rf)*1e4,root_PD=row['PD'],root_PD_SE=row['PD_SE'],root_LGD=row['loss_given_default'],root_price_residual_points=100*residual(c),price_at_stated=old['price_at_reference_coupon'],stated_coupon_wedge_bp=(stated-c)*1e4,**kwargs)
    return ans,default

def matched(chip, default,theta=.35,beta=.4):
    # Same dates, collateral paths, LTV, principal, discount and recovery waterfall.
    n=len(default); f=op.loans.loc[chip]; ltv=f.principal_usd/f.original_collateral_usd
    w=op.W[:n]-theta*t; u=op.U[:n]; mean=np.exp(np.interp(t,[0,1,2,3],np.log(op.curves[chip].to_numpy())))
    C=mean/ltv*np.exp(-.5*op.sigc**2*t+op.sigc*(op.rho*w+np.sqrt(1-op.rho**2)*u)); rec=np.minimum(B,.8*C)
    dp_oper=default[:,None]==np.arange(M); target=((default[:,None]<0)|(default[:,None]>np.arange(M))).mean(0)
    rows=[]
    def pv(s,dp,rr,label):
        pr=np.sum(DF(t)*s/M); ann=np.sum(DF(t)*B*dt*s); recovery=np.sum(DF(t)*np.mean(dp*rr,axis=0)); loss=np.sum(DF(t)*np.mean(dp*(B-rr),axis=0)); c=(1-pr-recovery)/ann
        rows.append(dict(chip=chip,model=label,PD3=1-s[-1],spread_bp=(c-rf)*1e4,LGD=loss/np.sum(DF(t)*B*np.mean(dp,axis=0)),loss_PV=loss,par_residual=pr+recovery+c*ann-1))
    pv(target,dp_oper,rec,'operating_selection')
    dp_mean=dp_oper.mean(0); rec_mean=np.divide((dp_oper*rec).mean(0),dp_mean,out=np.zeros(M),where=dp_mean>0)
    for b in [0.,beta,.8]:
        S=np.ones(n); weights=[]
        for k in range(M):
            wq=op.W[:n,k-1] if k else 0.; mult=np.exp(-b*wq-.5*b*b*k*dt)
            if abs(S.mean()-target[k])<1e-13:after=S.copy()
            else:
                ell=brentq(lambda z:np.mean(S*np.exp(-z*mult*dt))-target[k],0,1000,xtol=1e-13);after=S*np.exp(-ell*mult*dt)
            weights.append(S-after);S=after
            assert abs(S.mean()-target[k])<1e-10
        dp=np.array(weights).T
        pv(target,dp,rec,f'cox_same_survival_beta_{b:g}')
        if b==beta:pv(target,dp,np.broadcast_to(rec_mean,rec.shape),'cox_same_survival_and_recovery')
    assert abs(rows[0]['spread_bp']-rows[-2]['spread_bp'])<1e-6
    return rows

def main():
    rootrows=[]; match=[]
    for chip in chips:
        for structure in (structures if chip!='B300' else ['Limited']):
            a,d=solve(chip,structure);rootrows.append(a);print(a,flush=True)
            if structure=='Limited' and d is not None:match+=matched(chip,d)
    pd.DataFrame(rootrows).to_csv(O/'round4_coupon_fixed_points.csv',index=False);pd.DataFrame(match).to_csv(O/'round4_matched_survival.csv',index=False)
    stress=[]
    for chip in chips:
        for label,kwargs in [('common_vol',{'rental_sigma':.25}),('contract_50',{'contract_share':.5,'offtake_hazard':.10}),('high_haircut',{'haircut':.35}),('low_util',{'util':.65})]:
            a,_=solve(chip,n=12000,**kwargs);a['case']=label;stress.append(a);print(label,chip,a.get('root_spread_bp'),flush=True)
        for th in [0.,.7]:
            a,_=solve(chip,theta=th,n=12000);a['case']='theta_sensitivity';stress.append(a)
    pd.DataFrame(stress).to_csv(O/'round4_coupon_stresses.csv',index=False)
    assert all(abs(x['root_price_residual_points'])<.03 for x in rootrows+stress if x['status']=='root')
    print('PASS: root residual and matched survival/recovery checks',flush=True)
if __name__=='__main__':main()
