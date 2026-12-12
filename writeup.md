# Six-step gasoline price analysis

This guide explains the analysis flow, the mathematics, and what each figure shows. The renamed modules are arranged in the order the six-step methodology builds its argument. Each module includes explanatory comments beside its code and can be launched directly with the project interpreter.

## Run order

Run one module at a time from the repository directory. Each module takes the .env path required by main.py, makes its figure, saves it as window.png, and leaves an interactive Python prompt open because of the -i shebang.

~~~sh
./prices.py .env
./domestic_supply.py .env
./inventories.py .env
./production_shares.py .env
./crude_trade.py .env
./refining.py .env
~~~

Every run overwrites window.png. Copy or rename that image before running the next module if you want to retain all six outputs. In the interactive prompt for a running module, its function remains available for another call; for example, plot_crude_and_gasoline_prices() runs Step 1 again and returns a Matplotlib figure.

## Figure order and module workflow

### 1. prices.plot_crude_and_gasoline_prices()

**Question:** Do WTI and Brent input-price changes move with gasoline prices, and do crude changes lead gasoline changes?

1. fetch() requests each EIA monthly series: regular gasoline retail price, WTI spot, and Brent spot.
2. The function removes missing readings and intersects the three period sets. This ensures each comparison uses the same month.
3. It computes the monthly percent change, \(100(x_t-x_{t-1})/x_{t-1}\), using EIA's [percent-change definition](https://www.eia.gov/electricity/annual/pdf/tech_notes.pdf#page=2).
4. Panel 1 plots price levels. Gasoline and crude use separate y-axes because dollars per gallon and dollars per barrel are different units.
5. Panel 2 plots monthly percent changes over time. This shows the timing of increases and decreases on a comparable relative scale.
6. Panel 3 plots gasoline monthly changes against WTI and Brent monthly changes. It draws an ordinary least-squares line and prints same-month Pearson r, Spearman rho, R-squared, plus the Pearson association between prior-month crude changes and current gasoline changes.
7. Pearson measures linear association; Spearman measures association between ranked values. The fitted line minimizes \(\sum_t(y_t-\hat y_t)^2\). These are the methods practiced in [the Pearson/Spearman example](example/CS3510_class_11182026_Spearman_Rho.py) and [the line-fitting example](example/CS3510_class_09282026_line_fitting.py).

**What to look for:** a positive cloud and positive slope indicate co-movement. A positive one-month lead statistic is consistent with crude costs preceding some gasoline price changes, but it does not prove the timing is causal.

### 2. domestic_supply.plot_domestic_petroleum_balance()

**Question:** Do U.S. crude production and gasoline supplied move together?

1. fetch() requests the monthly crude field-production series MCRFPUS2 and finished motor gasoline product-supplied series MGFUPUS2.
2. It intersects their month keys and uses matched observations. Both are reported in thousand barrels per day.
3. It computes monthly percent changes for each series with EIA's [percent-change formula](https://www.eia.gov/electricity/annual/pdf/tech_notes.pdf#page=2).
4. Panel 1 plots both time series. Crude production is upstream; motor gasoline supplied is downstream.
5. Panel 2 plots their monthly changes, adds an OLS reference line, and displays Pearson r, Spearman rho, R-squared, and the nominal Pearson p-value.
6. EIA uses product supplied as an approximation of petroleum consumption because it measures product leaving the primary supply chain; see [EIA's explanation](https://www.eia.gov/tools/faqs/faq.php?id=1394&t=10).

**What to look for:** a tight scatter would indicate close movement in these two series. They are different products at different stages, so their difference is not a direct measure of a gasoline shortage or the supply-demand equilibrium.

### 3. inventories.plot_inventory_and_gasoline_price()

**Question:** Do falling crude or gasoline stocks coincide with higher gasoline prices?

1. fetch() requests weekly crude stocks WCESTUS1, weekly gasoline stocks WGTSTUS1, and monthly gasoline prices.
2. month_end_values() maps each weekly series to its last reported week in each calendar month, so the weekly stocks can be aligned with monthly prices.
3. The function intersects all available months and calculates monthly percentage changes for gasoline price and gasoline stocks using EIA's [percent-change formula](https://www.eia.gov/electricity/annual/pdf/tech_notes.pdf#page=2).
4. Panels 1 and 2 show inventory levels and gasoline prices separately so their unlike scales are not mixed.
5. Panel 3 plots gasoline-stock percent changes against gasoline-price percent changes and overlays an OLS line.
6. The scatter panel prints Pearson r, Spearman rho, R-squared, and a nominal p-value. A negative relationship means months with falling stocks tend to coincide with rising prices.
7. The stock-flow identity is \(S_t-S_{t-1}=\text{inflows}_t-\text{outflows}_t\). A stock draw is consistent with a tighter buffer, but this graph cannot determine why stocks changed or prove that a draw caused a price increase.

### 4. production_shares.plot_global_crude_production_shares()

**Question:** Which countries produce the most crude oil, and how concentrated is production?

1. The function requests annual international crude production with product ID 57, production activity 1, and unit TBPD (thousand barrels per day).
2. It selects the latest returned year, keeps rows marked as countries, and excludes regional aggregates.
3. Country share is \(s_i=100q_i/Q_{world}\). The code uses EIA's world total where available.
4. The left panel ranks the largest producers and labels the top-five combined share.
5. It calculates the Herfindahl-Hirschman Index as \(HHI=\sum_i s_i^2\), and labels that value on the figure. The [U.S. Department of Justice defines this HHI formula](https://www.justice.gov/atr/herfindahl-hirschman-index).
6. The right panel plots cumulative production share against cumulative producer count, alongside an equal-share reference. A faster rise indicates that a smaller group accounts for more production.

**What to look for:** a large top-five share and a bowed cumulative curve indicate production is concentrated among a subset of countries. HHI is descriptive here; U.S. merger-screen thresholds apply to firms in defined markets, not directly to countries.

### 5. crude_trade.plot_us_crude_trade_dependence()

**Question:** How much U.S. crude supply comes from net imports?

1. fetch() requests U.S. crude production, imports, and exports from the EIA International API, using product 57 and the same TBPD unit.
2. The function intersects the annual periods so all series in a comparison refer to the same year.
3. Net imports are imports minus exports, following [EIA's petroleum definition](https://www.eia.gov/dnav/pet/TblDefs/pet_move_neti_tbldef2.asp).
4. The top panel plots domestic production, gross imports, gross exports, and net imports. It also shows the latest common-year net-import share:
   \[
   100\frac{imports-exports}{production+imports-exports}.
   \]
   This is a project-defined indicative ratio, not an official EIA dependence statistic; it omits stock changes, refinery inputs, and petroleum-product trade.
5. The bottom panel plots net imports against domestic production and displays Pearson r, Spearman rho, and R-squared. Because these annual level series trend over time, this correlation is descriptive rather than causal.
6. This EIA series contains national totals, not bilateral supplier records, so the figure cannot identify which countries supply the United States.

### 6. refining.plot_refining_constraints()

**Question:** Do refinery-utilization changes explain gasoline-price changes after accounting for crude prices and gasoline inventories?

1. fetch() requests weekly refinery utilization WPULEUS3, monthly gasoline prices, monthly WTI prices, and weekly gasoline stocks.
2. month_end_values() converts weekly utilization and gasoline-stock observations to the last reported week in each month. The function then intersects all four series.
3. It calculates monthly percent changes in gasoline prices, WTI prices, and gasoline stocks, plus utilization change in percentage points.
4. The top panel compares refinery utilization and gasoline prices on separate y-axes.
5. The bottom panel plots the raw utilization-change/gasoline-price-change relationship, shows Pearson and Spearman correlations, and draws an unadjusted OLS line.
6. For the conditional estimate, it fits:
   \[
   g^{gas}_t=\beta_0+\beta_1g^{WTI}_t+\beta_2g^{stock}_t+\beta_3\Delta utilization_t+\epsilon_t.
   \]
   Here g is a monthly percent change and delta utilization is a percentage-point change. The module calculates a Newey-West HAC covariance estimate with 12 monthly lags and prints the utilization coefficient, 95% interval, and p-value on the chart. This adjusts regression uncertainty for heteroskedasticity and serial correlation; the estimator follows [Newey and West (1987)](https://doi.org/10.2307/1913610).
7. EIA's refinery glossary describes utilization in terms of use of atmospheric crude-distillation capacity; see [EIA refinery terms](https://www.eia.gov/tools/glossary/index.php?id=R).

**What to look for:** the raw scatter may show an association, while the adjusted coefficient asks whether utilization adds evidence after crude and stock changes are included. A wide interval containing zero means this monthly national analysis has not isolated a clear utilization effect. It does not rule out regional bottlenecks, outages, or lagged effects.

## Statistical checks and current EIA results

The example folder supplies the statistical techniques; it is not the source of petroleum observations. These figures use current EIA data queried on December 4, 2026. The simple Pearson/Spearman p-values shown on scatter panels are nominal because monthly observations are serially dependent. The Step 6 Newey-West interval is the time-series-adjusted inference in this analysis.

| Step | Check | Result |
| --- | --- | --- |
| 1. Prices | 432 paired monthly changes, 1990-10 through 2026-11. Gasoline versus WTI: Pearson r=0.631, Spearman rho=0.601; gasoline versus Brent: r=0.650, rho=0.611. Prior-month crude change versus gasoline change: r=0.496 for WTI and 0.510 for Brent. | Co-movement is strong in this sample, including a positive one-month lead association. It supports an input-cost pathway, not causal attribution. |
| 2. Domestic series | 441 matched levels, 1990-01 through 2026-09: r=0.170, rho=-0.020. For 440 matched monthly changes: r=0.167, rho=0.138, R-squared=0.028. | Crude production alone has weak association with gasoline supplied. A small ordinary p-value does not make the relationship economically strong or turn this comparison into a shortage measure. |
| 3. Inventories | For 432 monthly changes, gasoline price changes versus gasoline-stock changes: r=-0.233, rho=-0.196. Versus crude-stock changes: r=-0.019, rho=0.045. | Gasoline-stock draws are more closely associated with rising gasoline prices than crude-stock changes in these pairwise checks. The conditional regression below still supports an association after controls. |
| 4. Global producers | Latest country-level year: 2025. Top five were United States, Russia, Saudi Arabia, Canada, and Iraq; combined share 50.26%; country-share HHI 722. | Several producers account for a large share, although no single country supplies most world production. |
| 5. Trade | Latest common U.S. crude year: 2020. Production 11,307.6, imports 5,876.5, exports 3,175.3, net imports 2,701.2 thousand barrels per day. Indicative net-import share: 19.3%. | Gross imports and exports coexist; net imports are the more relevant accounting measure for this ratio. The source series ends in 2020 and does not report bilateral suppliers. |
| 6. Refining | 430 complete monthly observations, 1991-02 through 2026-11. The latest rendered 12-lag HAC regression coefficient on utilization change is 0.089 gasoline-price percentage points per utilization percentage point; 95% interval [-0.110, 0.287], p=0.382. | This model does not show a clear same-month utilization effect after controlling for WTI returns and gasoline-stock changes. |

The conditional regression's other estimates from the recorded example run are WTI return coefficient 0.377 (95% HAC interval 0.239 to 0.515, p=1.5e-7) and gasoline-stock return coefficient -0.208 (95% HAC interval -0.337 to -0.078, p=0.0018); R-squared=0.420. These estimates describe conditional associations in the selected model and do not prove that crude costs or inventory draws caused a price move. The script recomputes the statistics from live EIA data whenever it runs, so revised source data can move the displayed values slightly.

## How the example analyses guided validation

- [Plotting](example/CS3510_class_09162026_plotting.py) shows time-series, scatter, and multi-series plots; the new figures use those forms to make comparisons and fitted patterns visible.
- [Line fitting](example/CS3510_class_09282026_line_fitting.py) develops residuals and least-squares fits. The new scatter panels draw the fit line and print R-squared, rather than relying on visual slope alone.
- [Pearson and Spearman](example/CS3510_class_11182026_Spearman_Rho.py) motivates checking both linear and rank-based association. The figures annotate both statistics where a pairwise relationship is tested.
- [T-tests and ANOVA](example/CS3510_class_11062026_ttest_anova.py) and [p-values](example/CS3510_class_11022026_p-value.py) demonstrate hypothesis testing. I did not split the time series into hand-picked high- and low-price periods; a regime comparison would need a rule selected before looking at the result.
- [Smoothing](example/CS3510_class_10192026_smoothing.py) demonstrates Gaussian filtering. Smoothing is useful for trend display but was not used for any reported statistical test.
- [SPOT fake-data analysis](example/CS3510_class_11132026_SPOT_analysis_test_fake.py) illustrates cleaning and repeated testing. Its synthetic education data are not evidence about petroleum; the transferable lesson is to handle missing values and avoid reading many nominal p-values as independent confirmation.

## Overall interpretation

These six figures build from crude input prices, through domestic quantities and inventories, to global production, trade, and refinery capacity. The strongest checks in this data pass are crude/gasoline price-change co-movement and the conditional association between gasoline-stock changes and gasoline-price changes. Domestic crude production alone is a weak predictor of gasoline product supplied, and the national monthly utilization change adds no statistically clear same-month signal in the conditional model. The results support plausible economic mechanisms, not a causal decomposition of gasoline prices.

EIA series are available through the [EIA Open Data documentation](https://www.eia.gov/opendata/documentation.php) and [EIA petroleum data tables](https://www.eia.gov/petroleum/data.php).
