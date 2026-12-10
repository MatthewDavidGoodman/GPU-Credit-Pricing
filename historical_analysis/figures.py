from pathlib import Path
import json
import numpy as np,pandas as pd,matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent; O=ROOT/'results';F=O/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':155,'axes.labelsize':10,'axes.titlesize':11,'legend.frameon':False,'grid.alpha':.2,'axes.prop_cycle':plt.cycler(color=['#244765','#ad5c45','#678a80','#8371a3'])})
def save(fig,name):fig.tight_layout();fig.savefig(F/(name+'.png'),bbox_inches='tight',facecolor='white');plt.close(fig)
def run():
 c=pd.read_csv(O/'daily_cds_curves.csv',parse_dates=['date']); o=pd.read_csv(O/'daily_ois_curves.csv',parse_dates=['date']); b=pd.read_csv(O/'historical_bond_pricing.csv',parse_dates=['date']); s=pd.read_csv(O/'rolling_structural.csv',parse_dates=['date']); g=pd.read_csv(O/'gpu_historical_scenarios.csv',parse_dates=['date']);h=pd.read_csv(O/'chronological_holdout.csv');
 fig,ax=plt.subplots(figsize=(7.4,3.2));
 for t in [1,3,5]:
  x=c[c.tenor==t];ax.plot(x.date,x.pd_converted_proxy*100,label=f'{t}Y')
 ax.set_ylabel('Risk-neutral cumulative PD (%)');ax.legend(ncol=3,loc='upper left');ax.grid();save(fig,'daily_pd')
 fig,ax=plt.subplots(figsize=(7.4,3.2));
 for t in [1,3,5,10]:
  x=o[o.tenor==t];ax.plot(x.date,x.zero_pct,label=f'{t}Y')
 ax.set_ylabel('Continuous zero rate (%)');ax.legend(ncol=4,loc='best');ax.grid();save(fig,'ois')
 fig,ax=plt.subplots(figsize=(7.4,3.2));x=s[s.boundary=='default_point_ex_leases'];
 for col,l in [('merton_pd1','Merton'),('black_cox_pd1','Black–Cox'),('cds_pd1','CDS (par proxy)')]:ax.plot(x.date,x[col]*100,label=l)
 ax.set_ylabel('1Y Q default probability (%)');ax.legend(ncol=3,loc='best');ax.grid();save(fig,'rolling_structural')
 fig,ax=plt.subplots(figsize=(7.4,3.2));
 for name,x in b.groupby('economic_group'):
  label=name.split('_')[1]+'% '+name.split('_')[-1][:7];ax.plot(x.date,x.straight_error,label=label,linewidth=1.2)
 ax.axhline(0,c='.5',lw=.7);ax.set_ylabel('Model − observed price');ax.legend(ncol=2,fontsize=8);ax.grid();save(fig,'bond_errors')
 fig,ax=plt.subplots(figsize=(7.4,3.2));
 for name,x in b.groupby('economic_group'):
  label=name.split('_')[1]+'% '+name.split('_')[-1][:7];ax.plot(x.date,-x.z_minus_cds_bp,label=label,linewidth=1.2)
 ax.axhline(0,c='.5',lw=.7);ax.set_ylabel('CDS par proxy − bond Z (bp)');ax.legend(ncol=2,fontsize=8);ax.grid();save(fig,'basis')
 fig,ax=plt.subplots(figsize=(7.4,3.2));x=g[g.chip=='B200'];
 for case,structure,label in [('private_project_reference','Limited','Private project reference'),('CRWV_like_guarantor','Guarantee','CRWV-like guarantee'),('corporate_hazard_project_stress','Limited','Corporate hazard stress')]:
  z=x[(x.case==case)&(x.structure==structure)];ax.plot(z.date,z.loan_spread_bps,'o-',label=label)
 ax.set_ylabel('Model loan spread (bp)');ax.legend(fontsize=9);ax.grid();save(fig,'gpu_history')
 fig,ax=plt.subplots(figsize=(7.4,3.2));x=b[b.economic_group=='USD_9.25_2030-06-01'];ax.plot(x.date,x.market,label='Bloomberg mid');ax.plot(x.date,x.straight,label='CDS-implied straight');ax.plot(x.date,x.converted_straight,label='Conventional-spread conversion proxy',alpha=.8);ax.set_ylabel('Price per 100 face');ax.legend(fontsize=8);ax.grid();save(fig,'bond_example')
 fig,ax=plt.subplots(figsize=(7.4,3.2));z=pd.read_csv(O/'call_sensitivity.csv');x=z[z.date==z.date.min()];
 for name,v in x[x.steps_per_year==52].groupby('group'):ax.plot(v.rate_vol*100,v.option_value,'o-',label=name.split('_')[1]+'% '+name.split('_')[-1][:7]);
 ax.set_xlabel('Assumed annual short-rate volatility (percentage points)');ax.set_ylabel('Call option value / 100');ax.legend(fontsize=8,ncol=2);ax.grid();save(fig,'call_sensitivity')
if __name__=='__main__':run()
