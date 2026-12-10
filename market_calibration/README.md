# CoreWeave market calibration | December 8, 2026

Open `CRWV_Market_Calibration.ipynb` from this directory and run all cells. The notebook was executed successfully (six code cells). The scripts regenerate the CSV results. Python dependencies: numpy, pandas, scipy, matplotlib, jupyter, IPython. Original GPU engine adapted from the team's December 6 archive; no prior files overwritten.

## Inputs / provenance
- `equity_closes.csv`: 128 daily closes June 8–December 8, 2026, manually transcribed from https://chartexchange.com/symbol/nasdaq-crwv/historical/ ; date coverage checked against NYSE trading sessions. Dec 8 close cross-checked with https://finance.yahoo.com/quote/CRWV/history/ . Not the full IPO-to-date history.
- `shares_reported.csv`: last public Class A and Class B counts as of Oct 30 and Jul 31, SEC 10-Q filings linked in CSV. The Oct 30 count is held fixed for the valuation-date equity estimate, not claimed as an exact December 8 count. Equity volatility calculated from prices, not reconstructed daily market cap.
- `quarterly_balance_sheet_usd_millions.csv`: supplied Bloomberg FA screenshots, standardized data. Default points are proxies, not contractual maturities; September 30 data used for December 8 snapshot.
- `cds_quotes.csv`: Bloomberg CDSD screenshot `unnamed (12).webp`, CoreWeave reference entity, CMAN source, USD mid, 40% assumed recovery, 500 bp running coupon, December 8. Eight maturities; spreads are displayed conventional spreads, and the bootstrap fits the upfront quotes. Not exact ISDA pricing, no claim of executability.
- `sofr_curve.csv`: Bloomberg ICVS screenshot `unnamed (13).webp`, curve 490 USD SOFR, December 8 settle date. 32 discount factor nodes, log-linear interpolation, anchored at DF(0)=1.
- `bonds.csv`: December 8 IBVL historical mid observations from screenshots for securities Y0678533, YM578924, DI194651, DL798763, DL796793. USD bond analysis excludes EUR; no convertible securities or duplicate Reg S/144A issues. Clean-price interpretation, semiannual coupon schedules, no call exercise or settlement lag assumed. Partial prior history supplied separately; source images retained. December 9–10 rows not used.

## Key results
- Merton two-equation inversion: six-month volatility 108.88%; implied assets $50.75bn and volatility 58.84% excluding leases, 1Y Q PD 22.60%. Including leases: $59.79bn, 51.55%, 25.24%.
- CDS upfront fit: all eight exact to numerical tolerance under our approximate conventions; 3Y quoted maturity Q PD 43.68%, 5Y 65.15%. Bloomberg shows 42.61% and 63.19%; differences reflect conventions/model. Actual 3.0Y and 5.0Y model PDs are 43.21% and 64.82%.
- Independent USD bond price RMSE 1.47 points; flat bond-only hazard 18.61%. Single-date cross-instrument check, not historical out-of-sample validation.
- GPU integration: market OIS and hypothetical CRWV-like guarantor survival scenarios, plus corporate hazard stress. Project hazard remains synthetic in baseline. Shared systematic factor, independent conditional Cox triggers, 90%/25% collectibility assumptions; this is not an actual USD.AI guarantor model. Controlled H200/B200/B300, 40,000 common paths. Original H100/B100 experiments retained in the main project, not rerun in this supplement.

## Results directory
`cds_calibration.csv`, `merton_calibration.csv`, `structural_comparison.csv`, `bond_validation.csv`, `bond_leave_one_out.csv`, `recovery_sensitivity.csv`, `gpu_market_anchored_scenarios.csv`, `gpu_market_anchored_puts.csv`. All repricing and monotonicity assertions passed. Recovery and hazard are not jointly identified; corporate hazard cannot identify a private-loan hazard. Bond calls, actual ISDA terms, historical validation and GPU cash-flow/contract calibration remain open.

## Next data collection
For a single-date calibration there is no essential Bloomberg data blocker. If collecting further: historical CDS upfront/spread curves, historical SOFR/OIS discount curves, full bond histories and call schedules, matching dates; exact share counts and longer equity history may be sourced publicly. Keep data usage subject to Bloomberg/university licensing. No presentation changes were made in this calibration supplement.
