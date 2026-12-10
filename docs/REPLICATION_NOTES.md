# Pricing GPU-backed credit and credit derivatives

Research companion to the UCLA Anderson Credit Markets final paper, December 2026. Authors: Matthew Goodman, Nikolay Poklonskii, Nicholas Schechter and Congran (Frank) Wang.

This code-only starter preserves the original Python and notebook structure. Notebook execution outputs have been removed. No raw market exports, source screenshots, course materials, paper, or result files are included. Some published/proxy GPU parameters are embedded in code and notebooks; check source permissions and obtain all authors’ consent before making the repository public. A private repository is recommended initially.

## Structure

- `models/`: Merton/KMV, Black–Cox, stochastic intensity, GPU collateral, loan/CDS/protection pricing and controlled comparisons.
- `market_calibration/`: single-date December 8, 2026 corporate market calibration.
- `historical_analysis/`: historical OIS/CDS bootstrapping, bond validation, callability and holdout analysis.
- `refined_analysis/`: date-aware conventions, generation-specific operating cash flows and physical-to-risk-neutral measure change.
- `data/`: data loader and provenance notes. `INPUT_SCHEMAS.csv` specifies the required local input file paths and columns.

## Reproduction

Use Python 3 and install `pip install -r requirements.txt`. Restore the input CSVs from the authorized master project at the relative paths in `INPUT_SCHEMAS.csv`; do not commit those files without permission. The original full project archive contains the executed notebooks and results. From the repository root, run:

```sh
python models/gpu_credit_engine.py --out results/enhanced --paths 40000 --seed 431
python models/gpu_credit_extension.py
python market_calibration/calibrate.py
python market_calibration/integrate_gpu.py
python historical_analysis/historical.py
python historical_analysis/gpu_history.py
python historical_analysis/figures.py
python refined_analysis/refine.py
python refined_analysis/operating.py
python refined_analysis/figures_refined.py
```

The notebooks are companion entrypoints; see section READMEs for working directories, assumptions and limitations. The historical basis plot uses CDS minus bond Z-spread, consistent with the paper (the original stored `z_minus_cds_bp` field is unchanged). This starter is not a full data-inclusive replication archive. Synthetic/conditional GPU valuations are not executable market prices; the CDS model is not a certified ISDA implementation.

## Citation

Goodman, M., Poklonskii, N., Schechter, N., and Wang, C. (2026). *Pricing GPU-Backed Credit and Credit Derivatives*. Research code and replication notebooks. Cite the verified repository URL and commit or release tag in the paper after creating and uploading this repository.

## Data availability

Bloomberg and other licensed inputs are not redistributed. Authorized users must obtain them separately under applicable terms. See the paper and section READMEs for sources. No open-source license is asserted pending agreement among the authors.

## Referee revision

The public repository has been initialized with standalone structural and controlled-recovery benchmarks. This package supplements that repository with the complete local code-only starter and six executed referee-analysis scripts. They require authorized input data and the results produced by the earlier calibration pipeline; no Bloomberg data, course notes or execution outputs are bundled. Run the preceding historical and refined pipeline first, then `python referee_audit.py`, `python referee_extra.py`, `python refined_analysis/operating_scenarios.py`, `python referee_controlled.py`, `python referee_dependence.py`, `python referee_basis.py`. The complete authorized replication archive remains separate. Review embedded published/proxy inputs and author permissions before public redistribution.
