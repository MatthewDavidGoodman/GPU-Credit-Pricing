"""Controlled recovery experiment; synthetic demo, no licensed market data.
Use authorized input curves to reproduce research scenarios.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

@dataclass(frozen=True)
class Scenario:
    paths: int = 40000
    seed: int = 431
    months: int = 36
    sigma: float = .3743
    rho: float = .65
    beta: float = .8
    ltv: float = .8
    haircut: float = .2
    theta_c: float = 0.
    guarantee_normal: float = .9
    guarantee_stress: float = .25

def survival(t, ends, hazards):
    t=np.asarray(t,float); ends=np.asarray(ends); hazards=np.asarray(hazards)
    if np.any(t<0) or np.any(t>ends[-1]+1e-10):
        raise ValueError("Outside curve support")
    starts=np.r_[0.,ends[:-1]]
    return np.exp(-np.sum(np.clip(t[...,None]-starts,0,ends-starts)*hazards,axis=-1))

def cds_legs(T, ends, hazards, discount, recovery=.4, frequency=4):
    t=np.arange(round(T*frequency)+1)/frequency
    a,b=t[:-1],t[1:]; mid=(a+b)/2; dt=b-a
    s0,s1=survival(a,ends,hazards),survival(b,ends,hazards)
    dp=s0-s1
    return np.sum(dt*discount(b)*s1+.5*dt*discount(mid)*dp),np.sum((1-recovery)*discount(mid)*dp)

def bootstrap(ends,quotes_bp,discount,recovery=.4):
    """Synthetic par-spread benchmark; not a certified ISDA implementation."""
    ends=np.asarray(ends,float); hazards=[]
    for j,(t,quote) in enumerate(zip(ends,quotes_bp)):
        def objective(h):
            a,p=cds_legs(t,ends[:j+1],np.array(hazards+[h]),discount,recovery)
            return p-quote/1e4*a
        hazards.append(brentq(objective,0,10,xtol=1e-13))
    return np.array(hazards)

def q_states(cfg,target_survival):
    """Match marginal Q survival at each month by scaling a predictable Cox intensity."""
    rng=np.random.default_rng(cfg.seed)
    W=np.zeros(cfg.paths); U=np.zeros(cfg.paths); S=np.ones(cfg.paths)
    dt=1/12; states=[]; scales=[]
    for k in range(cfg.months):
        multiplier=np.exp(np.clip(-cfg.beta*W-.5*cfg.beta**2*k*dt,-25,25))
        target=float(target_survival((k+1)*dt))
        baseline=brentq(lambda a:np.mean(S*np.exp(-a*multiplier*dt))-target,0,100,xtol=1e-12)
        after=S*np.exp(-baseline*multiplier*dt)
        dp=S-after
        Wmid=W+np.sqrt(dt/2)*rng.standard_normal(cfg.paths)
        Umid=U+np.sqrt(dt/2)*rng.standard_normal(cfg.paths)
        W=Wmid+np.sqrt(dt/2)*rng.standard_normal(cfg.paths)
        U=Umid+np.sqrt(dt/2)*rng.standard_normal(cfg.paths)
        states.append((after.copy(),dp.copy(),Wmid,Umid)); scales.append(baseline); S=after
        assert abs(S.mean()-target)<1e-9
    return states,W,U,np.array(scales)

def price(cfg,state,curve_times,curve_values,discount):
    """Unit initial principal; monthly equal principal. All amounts normalized.
    f is a scenario physical mean; Q mean is f(t) exp(-sigma*rho*theta_c*t).
    Private project survival is an independently specified Q scenario.
    Warranty and guarantee rules are counterfactual, not executed contract terms.
    """
    states,Wterminal,Uterminal,_=state
    M=cfg.months; dt=1/12; T=M*dt; t=np.arange(1,M+1)*dt
    B=1-np.arange(M)/M
    f=lambda u:np.exp(np.interp(u,curve_times,np.log(curve_values)))
    pv_principal=0.; ann=0.; cds_ann=0.; rec=np.zeros(4); loss=np.zeros(4)
    annual_loss=np.zeros(M)
    for k,(S,dp,W,U) in enumerate(states):
        mid=t[k]-dt/2
        C=f(mid)/cfg.ltv*np.exp(-cfg.sigma*cfg.rho*cfg.theta_c*mid
           -.5*cfg.sigma**2*mid+cfg.sigma*(cfg.rho*W+np.sqrt(1-cfg.rho**2)*U))
        sale=(1-cfg.haircut)*C
        limited=np.minimum(B[k],sale); deficiency=B[k]-limited
        stress=W<-.75
        g=np.where(stress,cfg.guarantee_stress,cfg.guarantee_normal)
        runoff=1-mid/T
        warranty=np.minimum.reduce([deficiency,np.full(cfg.paths,.75*runoff),
                      .8*np.maximum(.75/cfg.ltv*runoff-sale,0)])*(~stress)
        total=np.array([limited,limited+g*deficiency,limited+warranty,
                        limited+warranty+g*(deficiency-warranty)])
        rec+=discount(mid)*np.mean(total*dp,axis=1)
        loss+=discount(mid)*np.mean((B[k]-total)*dp,axis=1)
        annual_loss[k]=discount(mid)*np.mean(dp*deficiency)
        pv_principal+=discount(t[k])*S.mean()/M
        ann+=B[k]*dt*discount(t[k])*S.mean()
        cds_ann+=B[k]*dt*(discount(t[k])*S.mean()+.5*discount(mid)*dp.mean())
    riskfree_par=(1-np.sum(discount(t)/M))/np.sum(discount(t)*B*dt)
    par=(1-pv_principal-rec)/ann
    assert np.max(np.abs(pv_principal+rec+par*ann-1))<1e-10
    F=f(T)/cfg.ltv*np.exp(-cfg.sigma*cfg.rho*cfg.theta_c*T)
    K=.35/cfg.ltv; vol=cfg.sigma*np.sqrt(T)
    d1=(np.log(F/K)+.5*vol**2)/vol; d2=d1-vol
    put=discount(T)*(K*norm.cdf(-d2)-F*norm.cdf(-d1))*cfg.ltv
    return {"structures":["limited","guarantee","warranty","combined"],
            "par_spread_bp":(par-riskfree_par)*1e4,"loan_cds_bp":loss/cds_ann*1e4,
            "loss_pv":loss,"monthly_unprotected_loss":annual_loss,
            "terminal_put_fraction_of_collateral":put,"riskfree_par":riskfree_par,
            "marginal_PD_Q":1-states[-1][0].mean()}

if __name__=="__main__":
    discount=lambda t:np.exp(-.04*np.asarray(t))
    ends=np.array([1.,2.,3.,5.])
    hazards=bootstrap(ends,[250.,325.,400.,500.],discount)
    for theta in [0.,.35,.7]:
        cfg=Scenario(theta_c=theta)
        st=q_states(cfg,lambda t:survival(t,ends,hazards))
        result=price(cfg,st,[0.,1.,2.,3.],[1.,.8,.55,.3],discount)
        print(theta,result["marginal_PD_Q"],result["par_spread_bp"])
