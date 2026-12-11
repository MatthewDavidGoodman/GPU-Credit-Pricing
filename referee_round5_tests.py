"""Verify complete scenario coverage, price residuals, and matched parameter draws."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parent/'referee_results'
x=pd.read_csv(R/'round5_joint_coupon_scenarios.csv'); r=pd.read_csv(R/'round5_reserve_sensitivity.csv'); q=pd.read_csv(R/'round5_joint_summary.csv')
assert len(x)==900 and len(r)==6 and len(q)==6
assert x.groupby(['chip','experiment']).size().eq(150).all()
assert x.status.eq('root').all() and r.status.eq('root').all()
assert x.residual_points.abs().max()<.03 and r.residual_points.abs().max()<.03
for name in ['util','decay','haircut','theta','rental_sigma','lag']:
    p=x.pivot(index=['chip','draw'],columns='experiment',values=name);np.testing.assert_array_equal(p.spot_only,p.mixed_contract)
for (chip,exp),g in x.groupby(['chip','experiment']):
    z=q.query('chip==@chip and experiment==@exp').iloc[0];np.testing.assert_allclose(g.spread_bp.quantile([.05,.5,.95]),[z.p05,z['median'],z.p95])
print('PASS: 900 coupon-consistent valuations, six reserve roots, complete paired draws, checked scenario quantiles.')
