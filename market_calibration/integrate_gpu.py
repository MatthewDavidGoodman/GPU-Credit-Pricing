"""Market discount curve and a CRWV-like guarantor scenario; not actual USD.AI borrower/guarantor prices."""
import pandas as pd, numpy as np
from dataclasses import replace
from calibrate import DF, h, ends, S, OUT
import gpu_credit_curve_adapter as engine
cfg=engine.Scenario(paths=40000,seed=431)
# Keep original private project scenario PD curve; corporate curve is not private project credit.
project=engine.q_states(cfg)
parent=engine.q_states(cfg,hazards=h,curve_ends=ends)
assert np.array_equal(project['states'][12][2],parent['states'][12][2])
assert parent['survival_error']<1e-9
rows=[]; puts=[]
for chip in engine.LOANS:
    for case,disc,parstate in [('original_synthetic',None,None),('market_OIS_only',DF,None),('market_OIS_CRWV_like_guarantor',DF,parent)]:
        table,put=engine.price_chip(chip,cfg,project,controlled=True,discount=disc,parent_state=parstate)
        table['case']=case;rows.append(table);put['case']=case;puts.append(put)
    # Stress only: IF private project had corporate-implied marginal survival; not a calibration.
    table,put=engine.price_chip(chip,cfg,parent,controlled=True,discount=DF)
    table['case']='corporate_hazard_project_stress';rows.append(table);put['case']='corporate_hazard_project_stress';puts.append(put)
all=pd.concat(rows,ignore_index=True);all.to_csv(OUT/'gpu_market_anchored_scenarios.csv',index=False);pd.DataFrame(puts).to_csv(OUT/'gpu_market_anchored_puts.csv',index=False)
assert all.par_repricing_error.max()<1e-9
print(all[(all.chip=='B200')][['case','structure','PD_Q','loan_spread_bps','CDS_bps']].round(4).to_string(index=False))
print('All GPU scenarios repricing errors',all.par_repricing_error.max())
