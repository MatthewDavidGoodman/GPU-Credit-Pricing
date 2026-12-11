"""Reproduce the main paper's updated Figure 13 and diagnostics from local results."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'referee_results'
def main():
 d=pd.read_csv(R/'followup_dependence.csv');j=pd.read_csv(R/'round3_jump_scenarios.csv').query("chip=='B200' and interpolation=='log_linear'")
 def get(nu,k,loss,comp):return j[(j.jump_intensity==nu)&(j.jump_hazard_loading==k)&(j.jump_loss==loss)&(j.mean_compensated==comp)].loan_bp.item()
 vals=[get(0,0,0,True),get(.25,0,.4,True),get(.25,.7,.4,True),get(.25,.7,.4,False)]
 fig,axs=plt.subplots(1,2,figsize=(6.4,2.75),gridspec_kw={'width_ratios':[1,1.28]});a,b=axs;a.plot(d.beta,d.B200_bp,'o-',color='#315774');a.set(xlabel='Intensity loading β',ylabel='Conditional spread (bp)',title='Diffusion dependence');a.set_xticks([0,.4,.8,1.2]);a.grid(alpha=.18)
 labels=['Diffusion only','Jump, κ=0','Jump, κ=0.7','Uncompensated'];b.barh(range(4),vals,color=['#71889c','#71889c','#315774','#b28a58']);b.set_yticks(range(4),labels);b.invert_yaxis();b.set_xlabel('Conditional spread (bp)');b.set_title('40% shocks, ν=0.25/year');b.set_xlim(0,max(vals)*1.14)
 for i,v in enumerate(vals):b.text(v+2,i,f'{v:.1f}',va='center',fontsize=8)
 for ax in axs:ax.tick_params(labelsize=8);ax.title.set_fontsize(10);ax.xaxis.label.set_fontsize(9);ax.yaxis.label.set_fontsize(9);ax.spines[['top','right']].set_visible(False)
 fig.tight_layout(pad=.9);fig.savefig(R/'round3_dependence_jump.png',dpi=220,bbox_inches='tight');plt.close(fig)
 x=pd.read_csv(R/'round3_proxy_dependence.csv');w=pd.read_csv(R/'round3_week_end_alignment.csv');v=x.merge(w,on='asset',suffixes=('_start','_end'));fig,ax=plt.subplots(figsize=(6,2.7));yy=np.arange(len(v));ax.scatter(v.pearson,yy-.12,label='Week start');ax.scatter(v.pearson_week_end,yy+.12,label='Week end');ax.set_yticks(yy,v.asset);ax.axvline(0,color='.5',lw=.7);ax.set(xlabel='Pearson correlation with log 5Y CDS changes',xlim=(-1,1));ax.legend(frameon=False);fig.tight_layout();fig.savefig(R/'round3_proxy_alignment.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
