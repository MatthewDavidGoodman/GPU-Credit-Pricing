"""Output-level regression checks for the third referee analysis (no raw data published)."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent/'referee_results'
def main():
 x=pd.read_csv(R/'round3_jump_scenarios.csv');assert len(x)==117;assert x.PD3.max()-x.PD3.min()<1e-12;assert x.max_survival_error.max()<1e-9
 base=x.query("jump_intensity==0 and interpolation=='log_linear'").set_index('chip');old=pd.read_csv(R/'followup_controlled.csv').query("experiment=='common' and theta_c==0.35 and structure=='Limited'").set_index('chip');np.testing.assert_allclose(base.loan_bp,old.loc[base.index].loan_bp,atol=1e-6,rtol=0)
 # Terminal payoffs use the same terminal means across all three curve shapes.
 assert x.groupby(['jump_intensity','jump_hazard_loading','jump_loss','mean_compensated','chip']).put_pct.agg(lambda v:v.max()-v.min()).max()<1e-10
 cv=pd.read_csv(R/'round3_intensity_cv.csv');np.testing.assert_allclose(cv.instantaneous_CV_T3,np.sqrt(np.expm1(3*cv.beta**2)));assert np.all(cv.integrated_hazard_CV_fitted_scales<=cv.instantaneous_CV_T3+1e-12)
 p=pd.read_csv(R/'round3_proxy_dependence.csv');assert p.set_index('asset').loc['mixed_resale','n_returns']==8;assert (p.loc[p.asset!='mixed_resale','n_returns']==11).all()
 w=pd.read_csv(R/'round3_week_end_alignment.csv');assert (w.n_returns==11).all();q=pd.read_csv(R/'round3_exact_horizons.csv');assert len(q)==8;assert (q.exact_horizon_PD<=q.contractual_PD).all()
 e=pd.read_csv(R/'round3_equity_windows.csv');assert len(e)==8;assert (e.structural_3Y_RFV_par_bp>e.market_3Y_RFV_par_bp).all();print('PASS: 117 regime/interpolation rows; fixed survival; baseline repricing; terminal invariance; CV, alignment and spread checks.')
if __name__=='__main__':main()
