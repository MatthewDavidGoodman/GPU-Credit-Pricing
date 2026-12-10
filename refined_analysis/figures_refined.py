from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent/'results';F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':180,'axes.labelsize':10,'legend.fontsize':9})
# Plot prior/updated error summary and snapshot fit.
b=pd.read_csv(R/'dated_bonds.csv');s=pd.read_csv(R/'dated_snapshot_cds.csv')
f,ax=plt.subplots(figsize=(7.0,2.6));ax.plot(s['T'],100*s.bbg_pd,'o-',label='Bloomberg displayed PD');ax.plot(s['T'],100*s.pd,'s--',label='Dated upfront bootstrap');ax.set(xlabel='Time to standard maturity (years)',ylabel='Risk-neutral PD (%)');ax.legend(frameon=False);ax.grid(alpha=.2);f.tight_layout();f.savefig(F/'snapshot_fit.png');plt.close(f)
f,ax=plt.subplots(figsize=(7.0,2.65));a=b.assign(error=b.straight-b.market);a.date=pd.to_datetime(a.date)
for k,g in a.groupby('issue'):ax.plot(g.date,g.error,label=k.replace('USD_','').replace('_',' / '),lw=1)
ax.axhline(0,color='black',lw=.6);ax.set(ylabel='Model minus market (price points)',xlabel='Valuation date');ax.legend(ncol=2,frameon=False);ax.grid(alpha=.2);f.autofmt_xdate(rotation=0);f.tight_layout();f.savefig(F/'refined_errors.png');plt.close(f)
p=pd.read_csv(R/'operating_pq.csv');p=p[p.structure=='Limited'];f,ax=plt.subplots(figsize=(7.0,2.7))
for chip,g in p.groupby('chip'):ax.plot(g.theta,100*g.PD,'o-',label=chip)
ax.set(xlabel='Assumed systematic risk-price θ (year⁻½)',ylabel='Three-year project PD (%)');ax.legend(frameon=False);ax.grid(alpha=.2);f.tight_layout();f.savefig(F/'pq_pd.png');plt.close(f)
f,ax=plt.subplots(figsize=(7.0,2.7))
for chip,g in p.groupby('chip'):ax.plot(g.theta,g.par_spread_bp,'o-',label=chip)
ax.set(xlabel='Assumed systematic risk-price θ (year⁻½)',ylabel='Loan spread (bp)');ax.legend(frameon=False);ax.grid(alpha=.2);f.tight_layout();f.savefig(F/'pq_spread.png');plt.close(f)
s=pd.read_csv(R/'operating_sensitivities.csv');s=s[(s.chip=='B200')&(s.structure=='Limited')];base=272.076813
vals=[('Utilization 65–90%',s[(s.decay==.2)&(s.haircut==.2)&(s.lag_months==0)].groupby('util').first().par_spread_bp),('Annual decay 10–30%',s[(s.util==.8)&(s.haircut==.2)&(s.lag_months==0)].groupby('decay').first().par_spread_bp),('Haircut 10–35%',s[(s.util==.8)&(s.decay==.2)&(s.lag_months==0)].groupby('haircut').first().par_spread_bp),('Liquidation lag 0–4m',s[(s.util==.8)&(s.decay==.2)&(s.haircut==.2)].groupby('lag_months').first().par_spread_bp)]
f,ax=plt.subplots(figsize=(7.0,2.4));
for j,(label,v) in enumerate(vals):ax.plot([v.min(),v.max()],[j,j],lw=7,solid_capstyle='butt',alpha=.8);ax.scatter([v.min(),v.max()],[j,j],s=15,c='black',zorder=3)
ax.axvline(base,ls='--',c='black',label='Base');ax.set_yticks(range(len(vals)),[x[0] for x in vals]);ax.invert_yaxis();ax.set_xlabel('B200 unprotected spread (bp)');ax.legend(frameon=False);ax.grid(axis='x',alpha=.2);f.tight_layout();f.savefig(F/'operating_sensitivity.png');plt.close(f)
