"""Figures for coupon-consistent scenarios; run after round4 and round4_extra."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'referee_results'
chips=['H200','B200','B300']; base=pd.read_csv(R/'round4_coupon_fixed_points.csv').query("structure=='Limited'").set_index('chip');s=pd.read_csv(R/'round4_coupon_stresses.csv');c=pd.read_csv(R/'round4_collateral_stresses.csv');m=pd.read_csv(R/'round4_matched_survival.csv')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15})
def save(fig,name):fig.tight_layout(pad=.9);fig.savefig(R/name,dpi=220,bbox_inches='tight');plt.close(fig)
x=s.query("chip=='B200'").set_index('case');y=c.query("chip=='B200' and case=='collateral_shape'").set_index('collateral_shape');z=c.query("chip=='B200' and case=='collateral_vol'").sort_values('collateral_sigma');vals=[y.loc['log_linear','root_spread_bp'],x.loc['contract_50','root_spread_bp'],x.loc['common_vol','root_spread_bp'],y.loc['constant_decay','root_spread_bp'],x.loc['high_haircut','root_spread_bp'],x.loc['low_util','root_spread_bp'],z.iloc[-1].root_spread_bp];labels=['Reference','50% contracted','Common 25% rent vol','Constant collateral decay','35% haircut','65% utilization','63.55% collateral vol'];fig,ax=plt.subplots(figsize=(6.5,2.6));ax.barh(labels,vals,color=['#315774']+['#8b9eac']*6);ax.invert_yaxis();ax.set(xlabel='Coupon-consistent spread (bp)',xlim=(0,max(vals)*1.18));[ax.text(v+5,i,f'{v:.0f}',va='center') for i,v in enumerate(vals)];save(fig,'round4_b200_stresses.png')
fig,ax=plt.subplots(figsize=(6.5,2.5));a=np.arange(3);w=.23;models=['operating_selection','cox_same_survival_beta_0.4','cox_same_survival_and_recovery'];labels=['Operating selection','Cox: same survival','Cox: same survival + recovery'];colors=['#315774','#b28a58','#8b9eac'];
for j,(model,label,color) in enumerate(zip(models,labels,colors)):
    v=m.query('model==@model').set_index('chip').loc[chips,'spread_bp'];ax.bar(a+(j-1)*w,v,w,label=label,color=color)
ax.set_xticks(a,chips);ax.set_ylabel('Conditional spread (bp)');ax.legend(frameon=False,fontsize=8);save(fig,'round4_matched.png')
fig,ax=plt.subplots(figsize=(6.5,2.2));all_s=pd.concat([s,c]);
for i,chip in enumerate(chips):
    v=all_s.query('chip==@chip').root_spread_bp.dropna(); ax.hlines(i,v.min(),v.max(),lw=5,color='#8b9eac');ax.plot(base.loc[chip,'root_spread_bp'],i,'o',color='#315774');ax.text(v.max()+5,i,f'{v.min():.0f}–{v.max():.0f}',va='center')
ax.set_yticks(range(3),chips);ax.invert_yaxis();ax.set(xlabel='Coupon-consistent limited-recourse spread (bp)',xlim=(0,510));save(fig,'round4_ranges.png')
