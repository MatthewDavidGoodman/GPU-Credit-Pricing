# Recovery and Default Dependence in GPU-Backed Credit

Research code companion to the December 2026 UCLA Anderson Credit Markets paper by Matthew Goodman, Nikolay Poklonskii, Nicholas Schechter and Congran (Frank) Wang. This repository contains the full code-only replication pipeline, including the referee-response analyses, and eight cleared-output Jupyter notebooks.

## Setup (authorized project archive required)

1. Clone this repository and enter its root.
2. Create a Python virtual environment and install the requirements.
3. Obtain the authors' authorized `Credit_Authorized_Inputs.zip` or `Credit_Project_Research_Framework.zip` replication archive separately, subject to applicable data licenses.
4. Restore the inputs locally. The script copies only paths listed in `INPUT_SCHEMAS.csv`; it does not download, upload or commit any data.

```sh
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python restore_inputs.py /path/to/Credit_Authorized_Inputs.zip
python run_all.py
```

To review the steps without executing them, use `python run_all.py --dry-run`. Execute the notebooks in their own folders or as specified in the accompanying READMEs. The notebook outputs are intentionally stripped. The earlier benchmark files `models/structural.py` and `models/controlled_recovery.py` are standalone synthetic examples, not substitutes for the actual paper's empirical pipeline.

## Repository contents

- `models/`: structural and reduced-form pricing, GPU instrument models and comparison notebooks.
- `market_calibration/`: corporate credit calibration on December 8.
- `historical_analysis/`: daily OIS/CDS curves, deduplicated bond repricing, callable approximation and holdout validation.
- `refined_analysis/`: dated conventions, generation-specific operating cash flows and the P-to-Q bridge.
- `referee_*.py`: validation, coupon gaps, risk-premium scenarios, structural bond benchmarks, basis and dependence diagnostics.
- `referee_followup.py` and `followup_extra.py`: fixed-survival sensitivity, coupon inversion, structural fits and guarantee dependence.
- `referee_round3.py`, `referee_round3_figures.py`, `referee_round3_tests.py`: matched-date empirical proxy diagnostics, jump/regime obsolescence, interpolation sensitivity, integrated hazard dispersion, common-recovery structural spreads, coupon decomposition, figures and regression checks.
- `Round3_Referee_Analysis.ipynb`: earlier referee analysis; run from the project root after the preceding stages.
- `referee_round4*.py`, `Round4_Coupon_Consistency.ipynb`: coupon-consistent operating model, matched-survival/recovery checks and sensitivity tests.
- `referee_round5*.py`, `Round5_Joint_Uncertainty.ipynb`: reserve resizing at trial coupons, joint parameter scenarios, figures and regression tests. Joint scenario ranges are illustrative parameter sensitivity, not statistical confidence intervals.
- `referee_round6.py`: separates common-factor loadings from rent–collateral innovation correlation, checks both reserve conventions, and diagnoses the joint ensemble median. Reproduces the prior reference cases at perfect innovation correlation.
- `data/`: input loader and provenance notes; no licensed data exports.
- `INPUT_SCHEMAS.csv`: expected filenames and columns.
- `docs/REPLICATION_NOTES.md`: original detailed reproduction notes.

## Data availability and limitations

Bloomberg exports, raw screenshots, private inputs, course materials and market-data-derived outputs are not redistributed in this public repository. Authorized readers must obtain the input archive separately; access to a university terminal does not necessarily permit republication. Do not force-add the ignored data files. The numerical results are conditional research scenarios, not executable quotes, and the models are not a certified ISDA engine or calibrated callable-bond OAS system. No open-source license is asserted pending agreement among the authors.

## Citation

Goodman, M., Poklonskii, N., Schechter, N., and Wang, C. (2026). *Recovery and Default Dependence in GPU-Backed Credit*. Research code companion: https://github.com/MatthewDavidGoodman/GPU-Credit-Pricing. Subtitle: *An illustrative valuation framework for amortizing loans and credit protection*. Cite the commit corresponding to the submitted paper. The latest private-loan results are conditional scenario values; the short matched GPU quote series does not identify default–recovery dependence.
