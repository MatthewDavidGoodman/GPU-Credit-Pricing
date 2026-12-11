"""Regression checks for the new conditional coupon-consistency experiments."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent/'referee_results'
f=pd.read_csv(R/'round4_coupon_fixed_points.csv');s=pd.concat([pd.read_csv(R/'round4_coupon_stresses.csv'),pd.read_csv(R/'round4_collateral_stresses.csv')])
assert len(f)==9 and len(s)==33
assert (f.status=='root').all() and (s.status=='root').all()
assert max(f.root_price_residual_points.abs().max(),s.root_price_residual_points.abs().max())<.03
assert (f.root_PD<=f.old_PD).all() and (f.root_spread_bp<=f.old_fixed_path_bp).all()
m=pd.read_csv(R/'round4_matched_survival.csv');p=m.pivot(index='chip',columns='model',values='spread_bp')
np.testing.assert_allclose(p.operating_selection,p.cox_same_survival_and_recovery,atol=1e-6,rtol=0)
assert (m.groupby('chip').PD3.agg(lambda x:x.max()-x.min())<1e-10).all()
d=pd.read_csv(R/'round4_coupon_diagnostics.csv');assert (d.price_zero_recovery>100).all();assert d.util_price_residual.abs().max()<.03
assert d.implied_haircut.isna().all()
print('PASS: 9 reference and 33 stress roots; matched survival/recovery identity; zero-recovery and utilization diagnostics.')
