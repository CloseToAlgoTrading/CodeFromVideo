# CTA-004 · How Much Does Your Worst Drawdown Depend on the Time Window?

The supplied implementation resolves the review’s evidence gaps. The approved brief matches the installed drawdown_selection study, including the ECB history and switching-risk experiments. The manifest identifies the configuration, calculation modules and frozen index. The recorded parameters and switching_design agree with the approved defaults. No additional study instruction or update is present. The frozen calculation and metric pointers remain unchanged.

A small historical drawdown provides limited reassurance when future shocks are independent and every strategy has identical risk. Persistent volatility differences can make selection informative under the synthetic assumptions. When volatility changes, the comparison depends on the persistence scenario and the lookback rule. Longer histories can incorporate earlier risk regimes that have become less relevant.

The four distribution models target the same unconditional daily log-return mean and variance. Their realized annualized estimates differ slightly. The persistence comparisons use paired contest-level Monte Carlo errors. The three-year ranking under quarter-year spells produces a selected-minus-random estimate close to zero relative to its error. The longest-minus-shortest contrasts are nonmonotone and establish no universal persistence threshold.

The worker verified the archived ECB input, rebuilt the complete normalized index and replayed the historical calculations. The supplied boundary and extreme observations agree with the transformation and reported example. The observed currency history remains separate from the synthetic experiments. No substantive discrepancy requiring a calculation change was identified.

## Claims

- The European Central Bank publishes the US dollar reference rate as US dollars per euro for informational use. CTA used the archived Date and USD fields, rebased the first fixing to 100, rounded index levels to eight decimal places and calculated drawdowns from that transformed series. (ecb-eurusd)

- The paper defines absolute drawdown as the largest decline from a prior high in a continuous process. Here the high and trough are observed on a discrete grid of log equity and the drop is converted to a percentage loss. The paper supplies context only. CTA calculated all results. (method-source)

- The ECB normally updates reference rates on working days except TARGET closing days. The historical sampling intervals therefore count published observations, and the ECB discourages using these reference rates for transactions. (ecb-eurusd)

## Frozen experiment results

Equal risk. The selected group averaged 14.74% in the backtest and 31.28% afterward. Random picks averaged 31.35% and 31.20%. Future gap +0.079 pp (MC error 0.130 pp). 99.38% of the selected strategies exceeded their historical loss. Selected mean underlying volatility was 20.00%.

Mixed risk. The selected group averaged 7.20% in the backtest and 13.59% afterward. Random picks averaged 30.29% and 30.19%. Future gap -16.597 pp (MC error 0.166 pp). 98.48% of the selected strategies exceeded their historical loss. Selected mean underlying volatility was 10.00%.

Among 911 histories with 14–16% drawdown, 455 exceeded 25% in the next three years (49.95%, MC error 1.66 pp). Across all histories the rate was 50.60%. This band around 15% is an illustration under the model, not an individual forecast.

The models target the same unconditional daily log return mean and variance. Realized sample moments differ. Five-year 95th percentile losses were Gaussian 49.38%, Student t 48.94%, GARCH 50.83%, Switching 50.11%. Differences are descriptive, with no ranking test.

In year one, median loss was 19.33% with daily observations and 15.58% every 20 sessions. Retaining earlier observations when adding dates prevents the measured maximum loss from falling.

At zero log drift, median daily-grid losses over one, three and five years were 19.33%, 31.66%, 39.16%. The daily table compares four log drifts using shared shocks.

These exploratory comparisons apply only to the tested selection rules and simulated regimes. Mean future drawdown after a 5-year backtest minus that after a 1-year backtest. Positive means longer history did worse. 10-year average regime, +0.361 pp (SE 0.162) · 5-year average regime, +0.290 pp (SE 0.179) · 2-year average regime, +0.276 pp (SE 0.177) · 1-year average regime, +0.543 pp (SE 0.163) · 0.25-year average regime, +0.117 pp (SE 0.146). These are paired Monte Carlo estimates. Small gaps may be noise. The grid cannot identify a universal threshold for how long risk must persist. Selected minus random mean future drawdown, in percentage points with paired Monte Carlo SEs. 10y mean regime duration. 1y history -11.473 (SE 0.191), 3y history -11.300 (SE 0.193), 5y history -11.111 (SE 0.188). 5y mean regime duration. 1y history -7.703 (SE 0.198), 3y history -7.577 (SE 0.199), 5y history -7.413 (SE 0.196). 2y mean regime duration. 1y history -3.186 (SE 0.180), 3y history -3.122 (SE 0.183), 5y history -2.910 (SE 0.183). 1y mean regime duration. 1y history -1.249 (SE 0.168), 3y history -1.116 (SE 0.167), 5y history -0.705 (SE 0.169). 0.25y mean regime duration. 1y history -0.368 (SE 0.149), 3y history -0.043 (SE 0.149), 5y history -0.251 (SE 0.150).

Across 6,913 ECB EUR/USD fixings from 1999 through 2025, sampling every twentieth observation missed a median 1.57 percentage points across nine three-year blocks. Daily maximum drawdown increased in 4 of 8 adjacent comparisons, exceeded 1.5 times the previous drawdown in 3 and at least doubled in 0. Only one comparison started in the 14–16% band. 2005–2007 had a 14.35% drawdown, followed by 25.32% in 2008–2010. This is one currency history with shared comparison blocks. It cannot establish a conditional probability, validate the simulated odds or test selection across strategies.

## Limitations

- I inspected the supplied revision-bound source text and compared the approved brief, configuration, manifest and recorded metrics. I did not execute the Python or independently reproduce the artifact hashes. The installed study uses drawdown_selection.py, simulations.py, persistence.py and ecb_history.py. Its implementation evidence does not depend on a generated experiment.json.

- The continuous-time Brownian-motion definition provides mathematical context. CTA measures discrete observations and converts the largest log decline into a percentage loss. The paper does not validate the simulated estimates. ([home.work.caltech.edu](https://home.work.caltech.edu/pub/Magdon-Ismail2004drawdown.pdf))

- The sampling implementation includes day zero and retains earlier reporting endpoints on nested grids. Adding observations cannot remove an eligible peak–trough pair. This ordering need not hold for shifted windows or non-nested grids. Mean paired missed drawdown is calculated path by path and differs from subtracting two medians. Drift comparisons share Gaussian shocks, with annual log drift divided by 252 and annual volatility divided by the square root of 252.

- The independent Gaussian history experiment resets the running peak at each window boundary. The historical band includes both 14% and 16%, and the future threshold requires a loss strictly above 25%. Conditional and unconditional rates share paths. The years 4–10 comparison overlaps both shorter future windows. These model frequencies provide no individual forecast.

- The Student t model scales five-degree-of-freedom shocks by the square root of 3/5. GARCH starts at target variance and discards 1,000 steps. The two-state switching model starts in stationary proportions. The implementation measures realized moments across retained daily increments. Common population targets allow finite-sample differences. No quantile standard errors or model-ranking tests are available.

- Selection uses historical losses alone. Each contest freezes ten selected IDs and ten uniformly sampled controls without replacement. Groups can overlap, and each distinct ID receives one shared holdout shock path. Fixed mixed-risk strategies retain their assigned volatility across windows. The independent unit for paired uncertainty is the contest. Group averages describe individual drawdowns, with no portfolio construction, trading costs or real-world profitability inference.

- The switching experiment continues each strategy’s volatility chain across the five-year boundary. All rankings end at year five and share the same future outcome per ID and the same random controls within each duration scenario. Selected minus random below zero favors selection. Five-year minus one-year future drawdown above zero means the longer ranking rule performed worse in that scenario. Both differences are formed within contests before estimating their Monte Carlo errors. Separate duration streams and exploratory comparisons limit cross-scenario inference.

- The live ECB series identifies the daily quote and publication convention. Hosted search verified its metadata and the ECB download locator, but could not retrieve the ZIP directly. The worker’s index_checks records verification of the archived ZIP digest, byte-identical index reconstruction and historical replay. My direct inspection was limited to the supplied paired observations and counts. ([ecb.europa.eu](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html))

- The nine historical blocks contain 6,921 observations counting eight shared boundary fixings, reconciling to 6,913 unique dates. Each later block opens at the previous year-end fixing, including December 31, 2004 for the 2005–2007 example. Sampling retains the opening and final fixing without interpolation. Adjacent comparisons share blocks, and the sole qualifying historical example cannot establish conditional odds or validate strategy selection. The reference rates exclude intraday moves, execution, spreads and carry.

- Credit the European Central Bank and identify the rebasing, rounding and drawdown calculations as CTA modifications. The original rates are freely available from the ECB. For sold documents, buyers must receive that notice before payment and each time they access the information. ([ecb.europa.eu](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html))
