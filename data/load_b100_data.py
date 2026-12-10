"""Load data and calculate B100 proxy inputs; no network or observed B100 loan."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
quotes = pd.read_csv(ROOT / '01_peer_rental_weekly.csv', parse_dates=['week_start'])
proxy = pd.read_csv(ROOT / '02_b100_rental_scenarios.csv', parse_dates=['week_start'])
resid = pd.read_csv(ROOT / '05_b100_residual_scenarios.csv')
assert quotes.groupby('gpu').size().eq(12).all()
assert quotes.groupby('gpu')['week_start'].nunique().eq(12).all()
assert np.allclose(proxy['b100_base_proxy_usd_per_gpu_hour'], proxy['b200_observed_median'] * 14/18, atol=1e-6)
assert np.allclose(resid.iloc[0,1:4].astype(float), 1)

def ann_vol(series):
    return np.std(np.diff(np.log(np.asarray(series, dtype=float))), ddof=1) * np.sqrt(52)

if __name__ == '__main__':
    print(quotes.sort_values('week_start').groupby('gpu')['median_usd_per_gpu_hour'].apply(ann_vol))
    print(resid[['month','low_normalized_collateral','base_normalized_collateral','high_normalized_collateral']])

# Notebook integration example (counterfactual; never observed B100 loan):
# hypothetical = case_inputs('B200').copy()
# hypothetical.update(pv=ann_vol(proxy['b100_base_proxy_usd_per_gpu_hour']),
#                     knots=resid['month'].to_numpy(),
#                     curve=resid['base_normalized_collateral'].to_numpy())
# simulate(2.63, inputs=hypothetical, decay=.245)
