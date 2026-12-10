"""Structural credit benchmarks. Synthetic inputs; no licensed data."""
import numpy as np
from scipy.stats import norm
from scipy.optimize import least_squares
from scipy.integrate import quad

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
                      bounds=(np.log([equity,.005]),np.log([1e6,5.])),
                      xtol=1e-12,ftol=1e-12,gtol=1e-12)
    if not sol.success or max(abs(np.array(residual(sol.x))))>1e-7:
        raise ValueError("Asset inversion failed")
    v,sig=np.exp(sol.x)
    return dict(V=v,sigma_V=sig,DD=(np.log(v/default_point)+(mu-.5*sig**2)*t)/(sig*np.sqrt(t)),
                residual_max=float(max(abs(np.array(residual(sol.x))))))

def black_cox(v=100.,d=70.,r=.04,sigma=.5,t=3.,h=56.):
    """Constant barrier, no payouts, early recovery h and terminal min(V,d)."""
    if not 0<h<min(v,d): raise ValueError("Require 0<h<min(v,d)")
    def call(x):
        return merton(x,d,r,sigma,t)["equity"]
    return v-call(v)+(h/v)**(2*r/sigma**2-1)*call(h*h/v)

def terminal_bridge_check(v=100.,d=70.,h=56.,sigma=.5,r=.04,T=3.,n=1000000,seed=431):
    """Conditional terminal bridge, integrated by quadrature and antithetic MC."""
    def payoff(z):
        x=np.log(v)+(r-.5*sigma**2)*T+sigma*np.sqrt(T)*z
        stay=-np.expm1(-2*np.log(v/h)*np.maximum(x-np.log(h),0)/(sigma**2*T))
        return np.exp(-r*T)*np.maximum(np.exp(x)-d,0)*stay
    z0=(np.log(d/v)-(r-.5*sigma**2)*T)/(sigma*np.sqrt(T))
    analytic=black_cox(v,d,r,sigma,T,h)
    numerical=v-quad(lambda z:payoff(z)*norm.pdf(z),z0,14,epsabs=1e-11)[0]
    assert abs(analytic-numerical)<1e-9
    z=np.random.default_rng(seed).standard_normal(n)
    paired=.5*(payoff(z)+payoff(-z))
    mc=v-paired.mean()
    se=paired.std(ddof=1)/np.sqrt(n)
    return dict(analytic=analytic,quadrature=numerical,MC=mc,SE=se,pairs=n)

if __name__=="__main__":
    print(terminal_bridge_check())
