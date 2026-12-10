"""Calendar-aware pricing refinement; not certified ISDA or calibrated OAS."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.optimize import brentq
from pandas.tseries.holiday import USFederalHolidayCalendar,GoodFriday
from functools import lru_cache
ROOT=Path(__file__).resolve().parent; P=ROOT.parent; OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'historical_analysis')); import historical as old
hols=set(USFederalHolidayCalendar().holidays('2024','2040'));hols.update(GoodFriday.dates('2024','2040'))
@lru_cache(None)
def follow(d):
 while d.weekday()>=5 or d in hols:d+=pd.Timedelta(days=1)
 return d
@lru_cache(None)
def bd(d,n):
 for _ in range(n):d=follow(d+pd.Timedelta(days=1))
 return d
@lru_cache(None)
def mf(d):
 x=follow(d)
 if x.month!=d.month:
  x=d
  while x.weekday()>=5 or x in hols:x-=pd.Timedelta(days=1)
 return x

def yr(d,x):return (pd.Timestamp(x)-d).days/365.
def discount(t,n,z):
 t=np.asarray(t);x=np.r_[0.,n];y=np.log(np.r_[1.,z]);return np.exp(np.interp(t,x,y)+np.maximum(t-x[-1],0)*(y[-1]-y[-2])/(x[-1]-x[-2]))
def ois(d,q):
 spot=bd(d,2);on=yr(d,bd(d,1));nn=[on];zz=[1/(1+q[0]*on*365/360)];schedules=[]
 for months,k in zip([1,2,3,6,9]+list(range(12,121,12)),q[1:]):
  es=[mf(spot+pd.DateOffset(months=m)) for m in list(range(12,months,12))+[months]];ss=[spot]+es[:-1];ps=[bd(e,2) for e in es];a=np.array([yr(d,x) for x in ss]);b=np.array([yr(d,x) for x in es]);p=np.array([yr(d,x) for x in ps]);delta=(b-a)*365/360;node=p[-1]
  def obj(z):
   df=lambda t:discount(t,np.r_[nn,node],np.r_[zz,z]);return np.sum(df(p)*(df(a)/df(b)-1-k*delta))
  zz.append(brentq(obj,.01,1.3,xtol=1e-13));nn.append(node);schedules.append((a,b,p,delta,k))
 nn=np.array(nn);zz=np.array(zz);df=lambda t:discount(t,nn,zz);errs=[abs(np.sum(df(p)*(df(a)/df(b)-1))/np.sum(df(p)*delta)-k)*1e4 for a,b,p,delta,k in schedules];return nn,zz,max(errs)
def maturity(d,tenor):
 roll=pd.Timestamp(d.year,3,20) if d>=pd.Timestamp(d.year,3,20) else pd.Timestamp(d.year-1,9,20)
 if d>=pd.Timestamp(d.year,9,20):roll=pd.Timestamp(d.year,9,20)
 return roll+pd.DateOffset(months=3+round(tenor*12))
def surv(t,ends,h):
 t=np.asarray(t);h=np.asarray(h);starts=np.r_[0.,ends[:-1]];return np.exp(-np.sum(np.clip(t[...,None]-starts,0,ends-starts)*h,axis=-1)-np.maximum(t-ends[-1],0)*h[-1])
def contract(d,mat,DF,nn):
 step=d+pd.Timedelta(days=1);dates=[mat];x=mat-pd.DateOffset(months=3)
 while follow(x)>step:dates.append(x);x-=pd.DateOffset(months=3)
 start=follow(x);raw=list(reversed(dates));end=[follow(t) if t!=mat else t+pd.Timedelta(days=1) for t in raw];a=np.array([yr(d,t) for t in [start]+end[:-1]]);b=np.array([yr(d,t) for t in end]);p=np.array([yr(d,follow(t)) for t in raw]);T=yr(d,mat)+1/365;g=np.unique(np.r_[0.,T,nn[(nn>0)&(nn<T)],b[(b>0)&(b<T)]]);return a,b,p,T,g,(step-start).days/360,float(DF(yr(d,bd(d,3))))
X,W=np.polynomial.legendre.leggauss(8)
def legs(c,ends,h,DF,R=.4):
 a,b,p,T,g,rebate,settle=c;g=np.unique(np.r_[g,ends[(ends>0)&(ends<T)]]);lo,hi=g[:-1],g[1:];t=((lo+hi)/2)[:,None]+((hi-lo)/2)[:,None]*X;w=((hi-lo)/2)[:,None]*W;idx=np.searchsorted(ends,t,side='right').clip(0,len(h)-1);density=surv(t,ends,h)*np.asarray(h)[idx];D=DF(t);j=np.searchsorted(b,t,side='right').clip(0,len(b)-1);accr=np.maximum(0,(t-a[j])*365/360);A=np.sum((b-a)*365/360*DF(p)*surv(np.minimum(b,T),ends,h))+np.sum(w*D*density*accr);L=(1-R)*np.sum(w*D*density);return A,L

def fit(d,mats,DF,nn,spreads=None,upfronts=None,R=.4):
 cs=[contract(d,m,DF,nn) for m in mats];ends=np.array([c[3] for c in cs]);h=[];rows=[]
 for j,c in enumerate(cs):
  reb,settle=c[-2:];cp=.05
  if upfronts is None:
   s=spreads[j]
   def f(z):
    a,l=legs(c,ends[j:j+1],[z],DF,R);return l-s*a+s*reb*settle
   z=brentq(f,0,8);a,l=legs(c,ends[j:j+1],[z],DF,R);u=(l-cp*a)/settle+cp*reb
  else:u=upfronts[j]
  def f(z):
   a,l=legs(c,ends[:j+1],np.r_[h,z],DF,R);return l-cp*a-(u-cp*reb)*settle
  z=brentq(f,0,8,xtol=1e-12);err=f(z);h.append(z);a,l=legs(c,ends[:j+1],np.array(h),DF,R);rows.append([str(mats[j].date()),ends[j],u,z,1-surv(ends[j],ends[:j+1],h),err,l/(a-reb*settle)*1e4])
 return ends,np.array(h),rows

def thirty(a,b):
 d1=min(a.day,30);d2=min(b.day,30) if d1==30 else b.day;return (360*(b.year-a.year)+30*(b.month-a.month)+d2-d1)/360
@lru_cache(None)
def terms(issue,date):
 _,c,mat=issue.split('_');d=pd.Timestamp(date);st=bd(d,1);m=pd.Timestamp(mat);ds=[]
 while m>st:ds.append(m);m-=pd.DateOffset(months=6)
 ds=list(reversed(ds));c=float(c)/2;acc=2*c*thirty(m,st);p=np.array([yr(d,follow(x)) for x in ds]);cs=old.calls[old.calls.economic_group==issue];call=[(yr(d,pd.Timestamp(x.call_date)),float(x.call_price)) for x in cs.itertuples()];return c,p,acc,call,yr(d,st)
def price(c,p,acc,st,S,DF):
 g=np.unique(np.r_[st,p,np.linspace(st,p[-1],int(np.ceil((p[-1]-st)*365))+1)]);mid=(g[:-1]+g[1:])/2;dp=S(g[:-1])-S(g[1:]);return (c*np.sum(DF(p)*S(p))+100*DF(p[-1])*S(p[-1])+40*np.sum(DF(mid)*dp))/(DF(st)*S(st))-acc

def tree(c,p,acc,cs,st,S,DF,sig=.01,steps=26,window=True):
 T=p[-1]-st;n=int(np.ceil(T*steps));dt=T/n;tt=st+np.arange(n+1)*dt;D=DF(tt)/DF(st);sp=np.ones(1);dis=[]
 for i in range(n):
  x=(2*np.arange(i+1)-i)*sig*np.sqrt(dt);raw=np.exp(-x*dt);a=np.log(np.dot(sp,raw)/D[i+1])/dt;d=raw*np.exp(-a*dt);dis.append(d);w=sp*d/2;sp=np.r_[w,0]+np.r_[0,w]
 coupon=np.zeros(n+1);calls={};idx=[max(1,round((x-st)/dt)) for x in p]
 for j in idx:coupon[j]+=c
 if window:
  for j in range(n):
   elig=[k for a,k in cs if tt[j]>=a]
   if elig:
    prev=max([0]+[i for i in idx if i<=j]);nxt=min([n]+[i for i in idx if i>j]);accr=c*(j-prev)/max(1,nxt-prev);calls[j]=elig[-1]+accr
 else:
  for t,k in cs:
   j=max(1,int(np.ceil((t-st)/dt)))
   if t>st and j<n:
    prev=max([0]+[i for i in idx if i<=j]);nxt=min([n]+[i for i in idx if i>j]);accr=c*(j-prev)/max(1,nxt-prev);calls[j]=k+accr
 ss=S(tt);cond=ss[1:]/ss[:-1];v=np.full(n+1,100.);w=v.copy()
 for i in range(n-1,-1,-1):
  d=dis[i];vn=v+coupon[i+1];wn=w+coupon[i+1];v=d*cond[i]*(vn[:-1]+vn[1:])/2+np.sqrt(d)*(1-cond[i])*40;w=d*cond[i]*(wn[:-1]+wn[1:])/2+np.sqrt(d)*(1-cond[i])*40
  if i in calls:v=np.minimum(v,calls[i])
 return float(w[0]-v[0]),float(abs(sp.sum()-D[-1]))

def run():
 d=pd.Timestamp('2026-12-08');q=pd.read_csv(P/'market_calibration/data/cds_quotes.csv');df=pd.read_csv(P/'market_calibration/data/sofr_curve.csv');nn=np.array([yr(d,t) for t in df.date]);zz=df.discount_factor.to_numpy();DF=lambda t:discount(t,nn,zz);ends,h,rr=fit(d,list(pd.to_datetime(q.maturity)),DF,nn,upfronts=q.upfront_pct.to_numpy()/100);cols=['maturity','T','upfront_fraction','hazard','pd','pv_error','clean_par_bp'];snap=pd.DataFrame(rr,columns=cols);snap['bbg_pd']=q.bloomberg_pd;snap.to_csv(OUT/'dated_snapshot_cds.csv',index=False)
 oo=[];cc=[];bb=[];fail=[];checks=[];state={}
 for date in old.rate.dropna().index.intersection(old.cds.dropna().index):
  d=pd.Timestamp(date)
  try:
   nn,zz,oe=ois(d,old.rate.loc[date,old.TK].to_numpy(float)/100);DF=lambda t:discount(t,nn,zz);ends,h,rr=fit(d,[maturity(d,t) for t in old.TENS],DF,nn,spreads=old.cds.loc[date,old.LABELS].to_numpy(float)/1e4)
  except Exception as e:fail.append([date,str(e)]);continue
  state[date]=(nn,zz,ends,h);checks.append([date,oe,max(abs(x[5]) for x in rr)]);oo.extend([[date,x,z] for x,z in zip(nn,zz)]);cc.extend([[date,*r] for r in rr]);S=lambda t:surv(t,ends,h)
  for b in old.bonds[old.bonds.date==date].itertuples():
   if not np.isfinite(b.mid_price):continue
   c,p,acc,cs,st=terms(b.economic_group,date);straight=price(c,p,acc,st,S,DF);op,err=tree(c,p,acc,cs,st,S,DF);bb.append([date,b.economic_group,b.mid_price,straight,op,straight-op,err])
 pd.DataFrame(oo,columns=['date','T','DF']).to_csv(OUT/'dated_ois.csv',index=False);pd.DataFrame(cc,columns=['date']+cols).to_csv(OUT/'dated_cds.csv',index=False);pd.DataFrame(fail,columns=['date','reason']).to_csv(OUT/'date_failures.csv',index=False);pd.DataFrame(checks,columns=['date','ois_error_bp','cds_pv_error']).to_csv(OUT/'dated_checks.csv',index=False);b=pd.DataFrame(bb,columns=['date','issue','market','straight','call_option','callable','tree_error']);b.to_csv(OUT/'dated_bonds.csv',index=False)
 sens=[]
 for date in ['2026-06-18','2026-12-08']:
  if date not in state:continue
  nn,zz,ends,h=state[date];DF=lambda t:discount(t,nn,zz);S=lambda t:surv(t,ends,h)
  for issue in b[b.date==date].issue:
   c,p,acc,cs,st=terms(issue,date)
   for vol in [0.,.01,.02]:
    for n in [26,52,104]:
     a,e=tree(c,p,acc,cs,st,S,DF,vol,n,True);z,_=tree(c,p,acc,cs,st,S,DF,vol,n,False);assert a+1e-9>=z; sens.append([date,issue,vol,n,a,z,e])
 pd.DataFrame(sens,columns=['date','issue','rate_vol','steps_year','window_option','discrete_option','tree_error']).to_csv(OUT/'call_windows_sensitivity.csv',index=False)
 rm=lambda x:float(np.sqrt(np.mean(x*x)));common=b[b.date.isin(old.common)];out=dict(curves=len(state),failed=len(fail),bonds=len(b),straight_rmse=rm(b.straight-b.market),callable_rmse=rm(b.callable-b.market),common_rmse=rm(common.straight-common.market),mean_call_option=float(b.call_option.mean()),max_call_option=float(b.call_option.max()),max_ois_error_bp=max(x[1] for x in checks),max_cds_pv_error=max(x[2] for x in checks),snapshot_max_pv_error=float(abs(snap.pv_error).max()),snapshot_pd_3Y=float(snap.pd.iloc[3]),snapshot_pd_5Y=float(snap.pd.iloc[5]),max_tree_error=float(b.tree_error.max()));(OUT/'refined_market_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':run()
