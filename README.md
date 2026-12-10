# Pricing GPU-Backed Credit and Credit Derivatives

Research code companion, December 2026. **Working research repository; not an investment model or an executable market quotation.**

The main research question is how stochastic collateral recovery and its dependence on default change the prices of amortizing GPU-backed credit and loan-specific credit protection, holding marginal risk-neutral survival fixed.

This initial public repository contains a standalone structural benchmark and controlled-recovery simulation with synthetic demonstration inputs. The full replication package (historical CDS/OIS and bond calibration, operating cash-flow model, executed notebooks and validation) is maintained separately by the project authors and requires authorized data. Additional modules are pending transfer from the local research archive.

## Run

```sh
python -m pip install -r requirements.txt
python models/structural.py
python models/controlled_recovery.py
```

The structural benchmark uses the flat-barrier Black–Cox reflection formula and terminal Brownian-bridge quadrature. The controlled-recovery code uses a Cox intensity scaled to a specified marginal survival curve, common-factor collateral risk, explicit collateral risk-price scenarios and monthly amortization. Replace demonstration inputs with authorized, documented inputs before comparing with paper results.

## Data and limitations

No Bloomberg data, proprietary course materials, source screenshots, notebook outputs or private research files are redistributed here. Publicly documented contractual inputs and vendor forecasts must be sourced and checked independently. Private project hazard, collateral risk premium and contractual recovery are not uniquely identified by corporate CDS data. The code is a research prototype, not a certified ISDA implementation. No open-source license has been asserted pending the authors' agreement.

## Citation

*Pricing GPU-Backed Credit and Credit Derivatives* (2026), research code companion. Repository: https://github.com/MatthewDavidGoodman/GPU-Credit-Pricing. Cite a verified commit hash when submitting the paper.
