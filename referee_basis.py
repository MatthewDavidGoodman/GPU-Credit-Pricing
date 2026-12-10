"""Maturity-matched indicative CDS–bond basis on the dated curve vintage."""
from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy.optimize import brentq
P=Path(__file__).resolve().parent;O=P/'referee_results';sys.path.insert(0,str(P/'refined_analysis'));import refine as r
b=pd.read_csv(P/'refined_analysis/results/dated_bonds.csv');cd=pd.read_csv(P/'refined_analysis/results/dated_cds.csv');oi=pd.read_csv(P/'refined_analysis/results/dated_ois.csv');out=[]
for x in b.itertuples():
 d=pd.Timestamp(x.date);o=oi[oi.date==x.date];co=cd[cd.date==x.date];nn=o['T'].to_numpy();zz=o.DF.to_numpy();ends=co['T'].to_numpy();haz=co.hazard.to_numpy();DF=lambda t:r.discount(t,nn,zz);S=lambda t:r.surv(t,ends,haz);c,p,acc,_,st=r.terms(x.issue,x.date); mat=pd.Timestamp(x.issue.split('_')[-1]);con=r.contract(d,mat,DF,nn);a,l=r.legs(con,ends,haz,DF,.4);reb,settle=con[-2:];cds=l/(a-reb*settle)*1e4
 def promised(z):
  f=lambda t:DF(t)*np.exp(-z*np.asarray(t));return (c*np.sum(f(p))+100*f(p[-1]))/f(st)-acc
 z=brentq(lambda z:promised(z)-x.market,-.5,1)*1e4
 adj=brentq(lambda z:r.price(c,p,acc,st,S,lambda t:DF(t)*np.exp(-z*np.asarray(t)))-x.market,-.5,1)*1e4
 out.append([x.date,x.issue,cds,z,cds-z,adj])
a=pd.DataFrame(out,columns=['date','issue','cds_matched_bp','bond_z_bp','basis_bp','discount_adjustment_bp']);a.to_csv(O/'dated_basis.csv',index=False);print(a[['basis_bp','discount_adjustment_bp']].describe().to_string())
