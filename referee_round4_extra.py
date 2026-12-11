"""Identical operating scenarios: coupon-consistent path stresses, gross coupon diagnostic.
Credit-only diagnostic uses limited recourse and stipulated cashflow model, not observed net yields.
"""
from referee_round4 import *
def main():
    rows=[];diag=[]
    for chip in chips:
        # Match the same 12,000 paths as the other round-4 stress cases.
        for shape in ['log_linear','smooth_knots','constant_decay']:
            a,_=solve(chip,n=12000,collateral_shape=shape);a['case']='collateral_shape';rows.append(a)
        for sigma in [.2652,.6355]:
            a,_=solve(chip,n=12000,collateral_sigma=sigma);a['case']='collateral_vol';rows.append(a)
        cp=float(op.loans.loc[chip,'stated_rate'])
        def value(haircut,util=.8):
            a,_=op.calc(chip,.35,coupon=cp,reserve_coupon=cp,haircut=haircut,util=util,n=40000);return a[0]
        base=value(.2);zero=value(1.);low=value(.2,.1);hi=value(.2,.99)
        # Root in utilization only if sign changes; not a calibrated estimate.
        implied=np.nan;resid=np.nan;pdq=np.nan
        if (low['price_at_reference_coupon']-100)*(hi['price_at_reference_coupon']-100)<0:
            implied=brentq(lambda u:value(.2,u)['price_at_reference_coupon']-100,.1,.99,xtol=1e-8);v=value(.2,implied);resid=v['price_at_reference_coupon']-100;pdq=v['PD']
        h=np.nan
        if (base['price_at_reference_coupon']-100)*(zero['price_at_reference_coupon']-100)<0:
            h=brentq(lambda z:value(z)['price_at_reference_coupon']-100,.2,1.)
        diag.append(dict(chip=chip,stated_coupon=cp,PD_at_stated=base['PD'],price_at_stated=base['price_at_reference_coupon'],price_zero_recovery=zero['price_at_reference_coupon'],implied_haircut=h,implied_utilization=implied,implied_util_PD=pdq,util_price_residual=resid))
    pd.DataFrame(rows).to_csv(O/'round4_collateral_stresses.csv',index=False);pd.DataFrame(diag).to_csv(O/'round4_coupon_diagnostics.csv',index=False)
    print(pd.DataFrame(rows)[['chip','case','collateral_shape','collateral_sigma','root_spread_bp']].to_string(index=False));print(pd.DataFrame(diag).to_string(index=False))
if __name__=='__main__':main()
