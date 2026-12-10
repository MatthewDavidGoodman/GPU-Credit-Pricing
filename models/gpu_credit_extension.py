from pathlib import Path
import numpy as np
import pandas as pd
from gpu_credit_engine import Scenario, q_states, price_chip, LOANS, BANDS

def run_extension(data_dir, out, paths=40000, seed=431):
    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    peer = pd.read_csv(data_dir/'01_peer_rental_weekly.csv').sort_values(['gpu','week_start'])
    rows=[]
    for chip,g in peer.groupby('gpu'):
        returns=np.diff(np.log(g.median_usd_per_gpu_hour.to_numpy()))
        rows.append(dict(chip=chip,quotes=len(g),latest_quote=g.median_usd_per_gpu_hour.iloc[-1],annualized_quote_vol=np.std(returns,ddof=1)*np.sqrt(52),data_class='listed quotes, not CFADS'))
    summary=pd.DataFrame(rows)
    b=summary.loc[summary.chip.eq('B200')].iloc[0].to_dict(); b.update(chip='B100',latest_quote=b['latest_quote']*14/18,data_class='scaled B200 proxy; no independent returns')
    summary=pd.concat([summary,pd.DataFrame([b])],ignore_index=True)
    summary.to_csv(out/'peer_quote_statistics.csv',index=False)
    forecasts=pd.read_csv(data_dir/'04_peer_residual_forecasts.csv')
    proxy=pd.read_csv(data_dir/'05_b100_residual_scenarios.csv')
    curves={chip:g.sort_values('calendar_year').normalized_mid_vs_2026.to_numpy()[:4] for chip,g in forecasts.groupby('gpu')}
    curves.update({f'B100 {k}':proxy[f'{k}_normalized_collateral'].to_numpy() for k in ['low','base','high']})
    cfg=Scenario(paths=paths,seed=seed); st=q_states(cfg); tables=[]; puts=[]
    for chip in ['H100','H200','B100 low','B100 base','B100 high','B200','B300']:
        # Synthetic record only for controlled experiment, removed immediately.
        key='__controlled_proxy__'
        LOANS[key]=dict(rate=.12,principal=1.,collateral=1.25,cap=.75)
        BANDS[key]=np.repeat(np.asarray(curves[chip])[:,None],2,axis=1)
        try: tab,put=price_chip(key,cfg,st,controlled=True)
        finally: LOANS.pop(key); BANDS.pop(key)
        tab['chip']=chip; tab['evidence']='derived B100 proxy' if chip.startswith('B100') else 'vendor forecast; common hypothetical terms'
        tab['price_at_stated_per100']=np.nan
        put['chip']=chip; tables.append(tab); puts.append(put)
    table=pd.concat(tables,ignore_index=True); puts=pd.DataFrame(puts)
    table.to_csv(out/'extended_controlled_pricing.csv',index=False); puts.to_csv(out/'extended_residual_puts.csv',index=False)
    pd.DataFrame(curves,index=[0,12,24,36]).rename_axis('month').to_csv(out/'normalized_collateral_curves.csv')
    assert table.groupby('chip').PD_Q.first().max()-table.groupby('chip').PD_Q.first().min()<1e-12
    assert table.par_repricing_error.max()<1e-10
    assert table.LGD_EAD.between(0,1).all()
    assert np.all(abs(puts.put_PV_pct_collateral-puts.put_exact_pct_collateral)<5*puts.put_SE_pct_collateral)
    return table,puts,summary

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    table,puts,summary=run_extension(root/'data',root/'results'/'extension')
    print(table.loc[table.structure.eq('Limited'),['chip','loan_spread_bps','CDS_bps']].to_string(index=False))
