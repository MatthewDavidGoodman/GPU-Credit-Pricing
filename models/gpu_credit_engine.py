"""GPU credit research engine. USD millions; conditional Q scenarios, not market marks.
Run: python gpu_credit_engine.py --out results --paths 40000 --seed 431
"""
from pathlib import Path
import argparse, json
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Verified Dec 2, 2026 against TNF July 15 AUP, Appendices 1-3.
LOANS = {
 "H200": dict(loan="010", principal=16.39561434, collateral=20.49451792, rate=.12,
              cap=12.47614, snapshot_cap=9.92510, servers=75, gpus=600, standard=True),
 "B200": dict(loan="012", principal=34.055508, collateral=42.73414972, rate=.12,
              cap=25.46681818, snapshot_cap=21.85509120, servers=96, gpus=768, standard=True),
 "B300": dict(loan="009", principal=26.82164382, collateral=38.31663402, rate=.10,
              cap=24.735943, snapshot_cap=24.398438, servers=72, gpus=576, standard=False)}
# American Compute June 2026 conservative bands, fraction of list price.
# Normalize each midpoint by its own 2026 midpoint. Not an appraisal of these loans.
BANDS = {
 "H200": [[.45,.59],[.34,.46],[.24,.35],[.07,.15]],
 "B200": [[.59,.67],[.40,.54],[.30,.42],[.16,.26]],
 "B300": [[.78,.81],[.52,.64],[.37,.50],[.28,.39]]}
ENDS=np.array([1.,2.,3.,5.])
QUOTES=np.array([250.,325.,400.,500.])  # Synthetic benchmark; NOT market data.

def merton(v=100., d=70., r=.04, sigma=.5, t=3., mu=.10):
    d1=(np.log(v/d)+(r+.5*sigma*sigma)*t)/(sigma*np.sqrt(t))
    d2=d1-sigma*np.sqrt(t)
    equity=v*norm.cdf(d1)-d*np.exp(-r*t)*norm.cdf(d2)
    debt=v-equity
    dd=(np.log(v/d)+(mu-.5*sigma*sigma)*t)/(sigma*np.sqrt(t))
    return dict(equity=equity,debt=debt,PD_P=norm.cdf(-dd),PD_Q=norm.cdf(-d2),
                spread_bps=1e4*(np.log(d/debt)/t-r),
                equity_vol=sigma*v*norm.cdf(d1)/equity)

def kmv_equations(equity, equity_vol, default_point, r=.04, t=1., mu=.10):
    """Two-equation Merton inversion; no proprietary KMV EDF mapping."""
    def residual(logx):
        v,sig=np.exp(logx)
        x=merton(v,default_point,r,sig,t,mu)
        return [np.log(x["equity"]/equity),np.log(x["equity_vol"]/equity_vol)]
    sol=least_squares(residual,np.log([equity+default_point,.3]),
                      bounds=(np.log([equity, .005]),np.log([1e6,5.])),
                      xtol=1e-12,ftol=1e-12,gtol=1e-12)
    if not sol.success or max(abs(np.array(residual(sol.x))))>1e-7:
        raise ValueError("Asset inversion failed")
    v,sig=np.exp(sol.x)
    return dict(V=v,sigma_V=sig,DD=(np.log(v/default_point)+(mu-.5*sig**2)*t)/(sig*np.sqrt(t)),
                residual_max=float(max(abs(np.array(residual(sol.x))))))

def black_cox(v=100.,d=70.,r=.04,sigma=.5,t=3.,h=56.):
    def call(x):
        return merton(x,d,r,sigma,t)["equity"]
    # h<d and v>h; recovery is h on first passage, debt min(V_T,d) otherwise.
    if not 0<h<min(v,d): raise ValueError("Require 0<h<min(v,d)")
    return v-call(v)+(h/v)**(2*r/sigma**2-1)*call(h*h/v)

def bc_bridge(n=40000, steps_year=48, seed=431, t=3., v=100.,d=70.,h=56.,r=.04,sigma=.5):
    """Conditional bridge equity payoff; debt = V0 - surviving equity.
    Continuous crossing probabilities are exact for flat log-barrier/GBM.
    No approximate first-hit payment time is required.
    """
    rng=np.random.default_rng(seed)
    steps=round(t*steps_year); dt=t/steps
    x=np.full(n,np.log(v)); b=np.log(h); stay=np.ones(n)
    for _ in range(steps):
        y=x+(r-.5*sigma**2)*dt+sigma*np.sqrt(dt)*rng.standard_normal(n)
        cross=np.exp(-2*np.maximum(x-b,0)*np.maximum(y-b,0)/(sigma**2*dt))
        cross[(x<=b)|(y<=b)]=1.
        stay*=1-cross; x=y
    equity=np.maximum(np.exp(x)-d,0)*stay*np.exp(-r*t)
    return v-equity.mean(),equity.std(ddof=1)/np.sqrt(n)

def survival(t, ends, hazards):
    t=np.asarray(t,float)
    if np.any(t<0) or np.any(t>ends[-1]+1e-10): raise ValueError("Outside curve support")
    starts=np.r_[0.,ends[:-1]]
    return np.exp(-np.sum(np.clip(t[...,None]-starts,0,ends-starts)*hazards,axis=-1))

def cds_legs(T, ends, hazards, r=.04, recovery=.4, frequency=4):
    times=np.arange(round(T*frequency)+1)/frequency
    a,b=times[:-1],times[1:]; mid=(a+b)/2; dt=b-a
    s0,s1=survival(a,ends,hazards),survival(b,ends,hazards)
    dp=s0-s1
    return np.sum(dt*np.exp(-r*b)*s1+.5*dt*np.exp(-r*mid)*dp),np.sum((1-recovery)*np.exp(-r*mid)*dp)

def bootstrap(ends=ENDS,quotes=QUOTES,r=.04,recovery=.4):
    hazards=[]
    for j,(t,quote) in enumerate(zip(ends,quotes)):
        def objective(h):
            a,p=cds_legs(t,ends[:j+1],np.array(hazards+[h]),r,recovery)
            return p-quote/1e4*a
        if objective(0)>0 or objective(10)<0: raise ValueError("Quotes inconsistent with nonnegative hazards")
        hazards.append(brentq(objective,0,10,xtol=1e-13))
    return np.array(hazards)

@dataclass(frozen=True)
class Scenario:
    paths: int=40000
    seed: int=431
    months: int=36
    r: float=.04
    sigma: float=.3743  # shared old-GPU basket proxy for ALL chips
    rho: float=.65     # assumed collateral/systemic factor loading
    beta: float=.8     # assumed intensity exposure; negative W => higher hazard
    hazard_scale: float=1.
    haircut: float=.20
    depreciation_scale: float=1.  # Q mean curve stress, not estimated risk premium
    guarantee_normal: float=.90
    guarantee_stress: float=.25
    warranty_eligible_stress: bool=False

def q_states(cfg, hazards=None):
    """Euler left-endpoint stochastic Cox intensity; conditional default weighting.
    Deterministic monthly scales fit a TARGET marginal survival curve in-sample.
    Both target and dependence are scenario choices, not empirically identified Q.
    """
    hazards=bootstrap() if hazards is None else hazards
    rng=np.random.default_rng(cfg.seed)
    W=np.zeros(cfg.paths); U=np.zeros(cfg.paths); S=np.ones(cfg.paths)
    dt=1/12; states=[]; scales=[]; errors=[]
    for k in range(cfg.months):
        # Predictable intensity uses factor known at interval start.
        multiplier=np.exp(np.clip(-cfg.beta*W-.5*cfg.beta**2*k*dt,-25,25))
        target=float(survival((k+1)*dt,ENDS,hazards*cfg.hazard_scale))
        baseline=brentq(lambda a:np.mean(S*np.exp(-a*multiplier*dt))-target,0,100,xtol=1e-12)
        after=S*np.exp(-baseline*multiplier*dt)
        dp=S-after
        z=rng.standard_normal(cfg.paths); zi=rng.standard_normal(cfg.paths)
        Wmid=W+np.sqrt(dt/2)*z
        Umid=U+np.sqrt(dt/2)*zi
        # independent second half increments: valid midpoint/end joint Brownian law
        W=Wmid+np.sqrt(dt/2)*rng.standard_normal(cfg.paths)
        U=Umid+np.sqrt(dt/2)*rng.standard_normal(cfg.paths)
        states.append((after.copy(),dp.copy(),Wmid.copy(),Umid.copy()))
        scales.append(baseline); errors.append(abs(after.mean()-target)); S=after
    return dict(states=states,W=W,U=U,scales=np.array(scales),survival_error=max(errors))

def normalized_curve(chip, t, scale=1.):
    midpoint=np.mean(np.array(BANDS[chip]),axis=1)
    curve=midpoint/midpoint[0]
    return np.exp(scale*np.interp(t,[0,1,2,3],np.log(curve)))

def price_chip(chip, cfg, state=None, controlled=False, constant_recovery=None):
    """Monthly equal principal, coupon only on survival; default at midpoint.
    Lender default recovery covers principal only; accrued coupon forfeited.
    CDS monthly premium on opening principal, half-period accrual on default.
    Warranty stylized cap*runoff, .75 V0 floor*runoff and .8 coverage.
    Terminal residual put references an independently maintained GPU basket,
    pays regardless of borrower default; it is separate from lender indemnity.
    """
    st=q_states(cfg) if state is None else state
    fact=LOANS[chip]; P=1. if controlled else fact["principal"]
    V=P/.8 if controlled else fact["collateral"]
    cap=P*.75 if controlled else fact["cap"]
    n=cfg.paths; M=cfg.months; dt=1/12; T=M*dt
    principal_pv=np.zeros(n); ann=np.zeros(n); cds_ann=np.zeros(n)
    rec={k:np.zeros(n) for k in ["Limited","Guarantee","Warranty","Combined"]}
    loss={k:np.zeros(n) for k in rec}
    warranty=np.zeros(n); ead_default=np.zeros(n)
    for k,(S,dp,W,U) in enumerate(st["states"]):
        t=(k+1)*dt; mid=t-dt/2; B=P*(1-k/M)
        coll=V*normalized_curve(chip,mid,cfg.depreciation_scale)*np.exp(
            -.5*cfg.sigma**2*mid+cfg.sigma*(cfg.rho*W+np.sqrt(1-cfg.rho**2)*U))
        sale=np.maximum(0,(1-cfg.haircut)*coll)
        limited=np.minimum(B,sale)
        if constant_recovery is not None: limited=np.full(n,B*constant_recovery)
        deficiency=B-limited
        stress=W<-.75  # explicit assumed regime, no observed probability claim
        g=np.where(stress,cfg.guarantee_stress,cfg.guarantee_normal)
        runoff=max(0,1-mid/T); floor=.75*V*runoff
        eligible=(~stress) | cfg.warranty_eligible_stress
        w=np.minimum(deficiency,np.minimum(cap*runoff,.8*np.maximum(floor-sale,0)))*eligible
        total={"Limited":limited,"Guarantee":limited+g*deficiency,
               "Warranty":limited+w,"Combined":limited+w+g*(deficiency-w)}
        principal_pv+=P/M*np.exp(-cfg.r*t)*S
        ann+=B*dt*np.exp(-cfg.r*t)*S
        cds_ann+=B*dt*(np.exp(-cfg.r*t)*S+.5*np.exp(-cfg.r*mid)*dp)
        ead_default+=B*dp
        for name,R in total.items():
            rec[name]+=np.exp(-cfg.r*mid)*dp*R
            loss[name]+=np.exp(-cfg.r*mid)*dp*(B-R)
        warranty+=np.exp(-cfg.r*mid)*dp*w
    # exact risk-free discrete par coupon (continuous discount, monthly payments)
    times=np.arange(1,M+1)*dt; balances=P*(1-np.arange(M)/M)
    riskfree_ann=np.sum(balances*dt*np.exp(-cfg.r*times))
    c0=(P-np.sum(P/M*np.exp(-cfg.r*times)))/riskfree_ann
    ct=fact["rate"] # illustration only: treats stated rate as nominal annual.
    rows=[]
    for name in rec:
        a=ann.mean(); base=principal_pv+rec[name]
        par=brentq(lambda c:np.mean(base+c*ann)/P-1.,-1,5,xtol=1e-13)
        cds=loss[name].mean()/cds_ann.mean()
        # Ratio SE conditional on fitted monthly baseline (does not include calibration error).
        influence=-(base+par*ann-P)/a
        cds_influence=(loss[name]-cds*cds_ann)/cds_ann.mean()
        rows.append(dict(chip=chip,structure=name,experiment="controlled" if controlled else "observed_balances_common_tenor",
            PD_Q=1-float(np.mean(st["states"][-1][0])),LGD_EAD=loss[name].mean()/max(1e-30,np.mean(
                sum(P*(1-k/M)*s[1]*np.exp(-cfg.r*((k+.5)*dt)) for k,s in enumerate(st["states"])))),
            par_coupon=par,loan_spread_bps=(par-c0)*1e4,CDS_bps=cds*1e4,
            loan_SE_bps=np.std(influence,ddof=1)/np.sqrt(n)*1e4,
            CDS_SE_bps=np.std(cds_influence,ddof=1)/np.sqrt(n)*1e4,
            price_at_stated_per100=np.mean(base+ct*ann)/P*100,
            par_repricing_error=float(abs(np.mean(base+par*ann)/P-1)),
            loss_PV_pct=loss[name].mean()/P*100,
            protection_PV_m=(rec[name]-rec["Limited"]).mean(),
            c0=c0))
    terminal=V*normalized_curve(chip,T,cfg.depreciation_scale)*np.exp(
        -.5*cfg.sigma**2*T+cfg.sigma*(cfg.rho*st["W"]+np.sqrt(1-cfg.rho**2)*st["U"]))
    put=np.exp(-cfg.r*T)*np.maximum(.35*V-terminal,0)
    # standalone basket put, zero haircut; exact lognormal formula cross-check.
    F=V*float(normalized_curve(chip,T,cfg.depreciation_scale)); K=.35*V
    vol=cfg.sigma*np.sqrt(T)
    d1=(np.log(F/K)+.5*vol**2)/vol; d2=d1-vol
    exact=np.exp(-cfg.r*T)*(K*norm.cdf(-d2)-F*norm.cdf(-d1))
    return pd.DataFrame(rows),dict(chip=chip,put_PV_pct_collateral=put.mean()/V*100,
        put_SE_pct_collateral=put.std(ddof=1)/np.sqrt(n)/V*100,put_exact_pct_collateral=exact/V*100,
        warranty_PV_m=warranty.mean())

def main(out, paths=40000, seed=431):
    out=Path(out); out.mkdir(exist_ok=True,parents=True)
    cfg=Scenario(paths=paths,seed=seed); st=q_states(cfg)
    actual=[]; controlled=[]; puts=[]
    for chip in LOANS:
        tab,put=price_chip(chip,cfg,st); actual.append(tab); puts.append(put)
        tab,_=price_chip(chip,cfg,st,True); controlled.append(tab)
    actual=pd.concat(actual,ignore_index=True); controlled=pd.concat(controlled,ignore_index=True)
    actual.to_csv(out/"pricing_results.csv",index=False)
    controlled.to_csv(out/"controlled_comparison.csv",index=False)
    pd.DataFrame(puts).to_csv(out/"residual_protection.csv",index=False)
    sens=[]
    for label,field,values in [
        ("Q hazard multiplier","hazard_scale",[.5,1,1.5,2]),
        ("Collateral decay multiplier","depreciation_scale",[.75,1,1.25,1.5]),
        ("Wrong-way loading","beta",[0,.4,.8,1.2])]:
        for value in values:
            c=replace(cfg,**{field:value}); ss=q_states(c)
            tab,_=price_chip("B200",c,ss)
            for row in tab.to_dict("records"):
                sens.append(dict(sensitivity=label,input=value,**row))
    pd.DataFrame(sens).to_csv(out/"sensitivities.csv",index=False)
    curves=[]
    for j,(t,q) in enumerate(zip(ENDS,QUOTES)):
        a,p=cds_legs(t,ENDS,bootstrap())
        curves.append(dict(year=t,synthetic_quote=q,hazard=bootstrap()[j],repriced=p/a*1e4))
    pd.DataFrame(curves).to_csv(out/"hazard_bootstrap.csv",index=False)
    benchmarks=[]
    for t in [1,2,3,4,5]:
        m=merton(t=t); b=black_cox(t=t)
        benchmarks.append(dict(year=t,**m,BC_debt=b,BC_spread_bps=1e4*(np.log(70/b)/t-.04)))
    pd.DataFrame(benchmarks).to_csv(out/"structural_benchmarks.csv",index=False)
    convergence=[]
    for steps in [12,48,120]:
        b,se=bc_bridge(n=paths,steps_year=steps,seed=seed)
        convergence.append(dict(steps_per_year=steps,bridge_price=b,SE=se,analytic=black_cox()))
    pd.DataFrame(convergence).to_csv(out/"bridge_validation.csv",index=False)
    x=merton(v=100,d=70,sigma=.35,t=1)
    inv=kmv_equations(x["equity"],x["equity_vol"],70)
    assert abs(inv["V"]-100)<1e-5 and abs(inv["sigma_V"]-.35)<1e-6
    assert max(abs(pd.DataFrame(curves).repriced-QUOTES))<1e-6
    assert actual.par_repricing_error.max()<1e-10
    assert st["survival_error"]<1e-10
    for tab in [actual,controlled]:
        pivot=tab.pivot(index="chip",columns="structure",values="loan_spread_bps")
        assert (pivot.Combined<=pivot.Guarantee+1e-8).all()
        assert (pivot.Combined<=pivot.Warranty+1e-8).all()
        assert (pivot.Limited>=pivot.Guarantee-1e-8).all()
        assert tab.LGD_EAD.between(0,1).all()
    # Boundary: no default => exact risk-free price/coupon and zero CDS.
    ss=dict(st); ss["states"]=[(np.ones(paths),np.zeros(paths),a[2],a[3]) for a in st["states"]]
    nod,_=price_chip("B200",cfg,ss,constant_recovery=1)
    assert max(abs(nod.loan_spread_bps))<1e-7 and max(abs(nod.CDS_bps))<1e-7
    # Zero recovery => positive spread; unit principal recovery => no principal CDS loss.
    full,_=price_chip("B200",cfg,st,constant_recovery=1)
    assert abs(full.loc[0,"CDS_bps"])<1e-10
    for p in puts:
        assert abs(p["put_PV_pct_collateral"]-p["put_exact_pct_collateral"])<5*p["put_SE_pct_collateral"]
    # Cross-seed validation reports uncertainty from re-fitting Q baseline on a fresh sample.
    check=[]
    for sd in [432,433]:
        cc=replace(cfg,seed=sd); tt,_=price_chip("B200",cc)
        check.extend(dict(seed=sd,**r) for r in tt.to_dict("records"))
    pd.DataFrame(check).to_csv(out/"independent_seed_check.csv",index=False)
    pd.DataFrame([dict(chip=k,**v,ltv=v["principal"]/v["collateral"]) for k,v in LOANS.items()]).to_csv(out/"verified_contracts.csv",index=False)
    report=dict(paths=paths,seed=seed,config=cfg.__dict__,KMV_synthetic_recovery=inv,
                survival_fit_max_error=st["survival_error"],validation="All assertions passed",
                caveat="Conditional Q scenarios; synthetic curve; shared volatility; no market fair-value claim")
    (out/"validation.json").write_text(json.dumps(report,indent=2))
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(8,4))
    p=controlled.pivot(index="chip",columns="structure",values="loan_spread_bps").reindex(["H200","B200","B300"])
    p.plot.bar(ax=ax,rot=0,color=["#2d6a6a","#d49539","#17344c","#8097aa"])
    ax.set_ylabel("Par loan spread (bp over risk-free par coupon)")
    ax.set_title("Controlled Q scenario: common 80% LTV and survival")
    ax.legend(ncol=2,fontsize=8); fig.tight_layout(); fig.savefig(out/"cross_generation.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for chip in LOANS:
        t=np.linspace(0,3,100); ax.plot(t,normalized_curve(chip,t),label=chip,lw=2)
    ax.set(xlabel="Years",ylabel="Fraction of normalized initial collateral",title="Vendor forecast midpoint curves (normalized)")
    ax.legend(); fig.tight_layout(); fig.savefig(out/"collateral_curves.png",dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    sdf=pd.DataFrame(sens)
    for ax,label in zip(axes,sdf.sensitivity.unique()):
        p=sdf[(sdf.sensitivity==label)&(sdf.structure=="Limited")]
        ax.plot(p.input,p.loan_spread_bps,marker="o",color="#17344c")
        ax.set(xlabel=label,ylabel="B200 limited-recourse spread (bp)")
    fig.tight_layout(); fig.savefig(out/"sensitivities.png",dpi=180); plt.close(fig)
    print(actual[["chip","structure","PD_Q","loan_spread_bps","CDS_bps"]].to_string(index=False))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",default="results"); p.add_argument("--paths",type=int,default=40000); p.add_argument("--seed",type=int,default=431); a=p.parse_args(); main(a.out,a.paths,a.seed)
