"""Render joint scenario quantiles (not confidence intervals)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'referee_results'
def main():
    x=pd.read_csv(R/'round5_joint_summary.csv').set_index(['chip','experiment']); fig,ax=plt.subplots(figsize=(6.3,2.45));
    for i,chip in enumerate(['H200','B200','B300']):
        for exp,off,col,label in [('spot_only',-.16,'#315774','Spot only'),('mixed_contract',.16,'#9d7850','Mixed receipts')]:
            r=x.loc[chip,exp];y=i+off;ax.hlines(y,r.p05,r.p95,color=col,lw=3);ax.plot(r['median'],y,'o',color=col,ms=5,label=label if i==0 else None)
    ax.set(yticks=range(3),yticklabels=['H200','B200','B300'],xlabel='Conditional credit spread (bp)',xlim=(0,1050));ax.invert_yaxis();ax.grid(axis='x',alpha=.22);ax.legend(loc='lower right',frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False);fig.tight_layout(pad=.7);fig.savefig(R/'round5_joint_ranges.png',dpi=220,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
