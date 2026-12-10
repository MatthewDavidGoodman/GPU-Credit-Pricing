"""Historical market anchors; no private project market curve is identified."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from historical import OUT,P,RT,TENS,discount,survival
sys.path.insert(0,str(P/'market_calibration'))
import gpu_credit_curve_adapter as e

def run():
    cv=pd.read_csv(OUT/'daily_cds_curves.csv'); o=pd.read_csv(OUT/'daily_ois_curves.csv'); common=pd.read_csv(P/'historical_market_data/clean/common_full_coverage_dates.csv').date.tolist(); v=cv[(cv.tenor==3)&cv.date.isin(common)].set_index('date').pd_converted_proxy
    # descriptive extremes and two fixed endpoints; not a trading strategy or a backtest of actual GPU loans.
    dates=sorted(set([common[0],v.idxmin(),common[len(common)//2],v.idxmax(),common[-1]]));cfg=e.Scenario(paths=40000,seed=431);project=e.q_states(cfg);rows=[];puts=[]
    for date in dates:
        h=cv[cv.date==date].sort_values('tenor').hazard_converted_proxy.to_numpy();d=o[o.date==date].sort_values('tenor').discount_factor.to_numpy();DF=lambda t:discount(t,RT,d);parent=e.q_states(cfg,hazards=h,curve_ends=TENS)
        for chip in e.LOANS:
            for label,st,pa in [('private_project_reference',project,None),('CRWV_like_guarantor',project,parent),('corporate_hazard_project_stress',parent,None)]:
                table,put=e.price_chip(chip,cfg,st,controlled=True,discount=DF,parent_state=pa);table['date']=date;table['case']=label;table['parent_PD_3Y']=1-survival(3,h);rows.append(table);put.update(date=date,case=label);puts.append(put)
    a=pd.concat(rows,ignore_index=True);a.to_csv(OUT/'gpu_historical_scenarios.csv',index=False);pd.DataFrame(puts).to_csv(OUT/'gpu_historical_puts.csv',index=False);assert a.par_repricing_error.max()<1e-9
    print(a[(a.chip=='B200') & (((a.case=='CRWV_like_guarantor')&(a.structure=='Guarantee'))|((a.case=='corporate_hazard_project_stress')&(a.structure=='Limited')))][['date','case','PD_Q','parent_PD_3Y','loan_spread_bps','CDS_bps']].to_string(index=False))
if __name__=='__main__':run()
