#!.venv/bin/python -i

import main  # Use the project's EIA API client.
import numpy as np  # Calculate returns, controls, and fitted lines.
import matplotlib.pyplot as plt  # Create and save the visual statistical check.
import matplotlib.dates as mdates  # Format monthly dates.
from datetime import datetime  # Parse monthly EIA period strings.
from scipy import stats  # Calculate Pearson, Spearman, and univariate regression summaries.


def plot_refining_constraints(start="1990-01-01", end="2026-12-31"):
	"""Step 6: test how refinery utilization co-moves with gasoline prices."""
	# Fetch a weekly or monthly EIA series and discard nonnumeric values.
	def fetch(route, series_id, frequency):
		# Query one EIA series in chronological order.
		rows = main.fetch_EIA_entries(route, **{
			"frequency": frequency,  # Preserve the source frequency.
			"data[0]": "value",  # Request the numeric value.
			"facets[series][]": series_id,  # Select the EIA series.
			"start": start,  # Apply the requested lower time bound.
			"end": end,  # Apply the requested upper time bound.
			"sort[0][column]": "period",  # Sort observations by period.
			"sort[0][direction]": "asc",  # Keep weekly/monthly readings in time order.
		})
		# Convert valid observations to floats and preserve their period labels.
		return {row["period"]: float(row["value"]) for row in rows if row.get("value") not in (None, "NA", "")}
	# Fetch weekly U.S. refinery utilization.
	utilization_weekly = fetch("petroleum/pnp/wiup/data", "WPULEUS3", "weekly")
	# Fetch monthly U.S. retail gasoline prices.
	gasoline_prices = fetch("petroleum/pri/gnd/data", "EMM_EPMR_PTE_NUS_DPG", "monthly")
	# Fetch monthly crude price inputs used as the control series.
	wti_prices = fetch("petroleum/pri/spt/data", "RWTC", "monthly")
	# Fetch weekly gasoline stocks used as a second control series.
	gasoline_stocks_weekly = fetch("petroleum/stoc/wstk/data", "WGTSTUS1", "weekly")
	# Convert the last reported weekly utilization or stock observation into month-end data.
	def month_end_values(weekly_values):
		# Use sorted dates so later observations in a month replace earlier ones.
		monthly_values = {}
		for week in sorted(weekly_values):
			monthly_values[week[:7]] = weekly_values[week]
		# Return one observation for every month with weekly data.
		return monthly_values
	# Align utilization and stocks using the same month-end rule.
	utilization = month_end_values(utilization_weekly)
	gasoline_stocks = month_end_values(gasoline_stocks_weekly)
	# Restrict analysis to months where all four inputs are available.
	periods = sorted(set(utilization) & set(gasoline_prices) & set(wti_prices) & set(gasoline_stocks))
	# Require multiple months so that changes and associations can be calculated.
	if len(periods) < 3:
		raise ValueError("EIA returned fewer than three overlapping refining observations")
	# Convert common month labels to date objects.
	dates = [datetime.strptime(period, "%Y-%m") for period in periods]
	# Build aligned NumPy vectors from the common period set.
	util_values = np.array([utilization[period] for period in periods])
	price_values = np.array([gasoline_prices[period] for period in periods])
	wti_values = np.array([wti_prices[period] for period in periods])
	stock_values = np.array([gasoline_stocks[period] for period in periods])
	# Calculate relative monthly gasoline, WTI, and gasoline-stock changes.
	price_returns = np.diff(price_values) / price_values[:-1] * 100
	wti_returns = np.diff(wti_values) / wti_values[:-1] * 100
	stock_returns = np.diff(stock_values) / stock_values[:-1] * 100
	# Calculate utilization changes in percentage points, rather than percent of percent.
	util_changes = np.diff(util_values)
	# Test the unadjusted relationship between utilization changes and gasoline-price changes.
	pearson = stats.pearsonr(util_changes, price_returns)
	spearman = stats.spearmanr(util_changes, price_returns)
	fit = stats.linregress(util_changes, price_returns)
	# Fit a multiple linear regression that controls for WTI and gasoline-stock changes.
	design = np.column_stack((np.ones(len(price_returns)), wti_returns, stock_returns, util_changes))
	coefficients, _, _, _ = np.linalg.lstsq(design, price_returns, rcond=None)
	# Estimate heteroskedasticity/autocorrelation-robust uncertainty with a 12-month Bartlett window.
	def hac_inference(matrix, outcome, max_lag=12):
		# Read the observation and parameter counts for small-sample correction.
		number_of_rows, number_of_parameters = matrix.shape
		# Invert the OLS design cross-product to form the regression bread.
		bread = np.linalg.inv(matrix.T @ matrix)
		# Calculate fitted errors and each observation's score contribution.
		residuals = outcome - matrix @ coefficients
		scores = matrix * residuals[:, np.newaxis]
		# Start the HAC meat with the contemporaneous score covariance.
		meat = scores.T @ scores
		# Add Bartlett-weighted covariances through the selected monthly lag.
		for lag in range(1, min(max_lag, number_of_rows - 1) + 1):
			weight = 1 - lag / (max_lag + 1)
			cross_product = scores[lag:].T @ scores[:-lag]
			meat += weight * (cross_product + cross_product.T)
		# Apply the finite-sample correction to the HAC covariance estimate.
		covariance = bread @ meat @ bread * number_of_rows / (number_of_rows - number_of_parameters)
		# Convert the covariance diagonal to coefficient standard errors.
		standard_errors = np.sqrt(np.diag(covariance))
		# Use a t reference distribution with the regression residual degrees of freedom.
		degrees_freedom = number_of_rows - number_of_parameters
		critical_value = stats.t.ppf(0.975, degrees_freedom)
		p_values = 2 * stats.t.sf(np.abs(coefficients / standard_errors), degrees_freedom)
		# Return confidence limits and p-values for each coefficient.
		return coefficients, coefficients - critical_value * standard_errors, coefficients + critical_value * standard_errors, p_values
	# Newey-West's original HAC covariance estimator motivates this adjustment.
	# Formula reference: https://doi.org/10.2307/1913610
	coefficients, lower_bounds, upper_bounds, hac_p_values = hac_inference(design, price_returns)
	# Use one time panel and one statistical panel to show both trend and test.
	fig, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [1.1, 1]})
	# Plot refinery utilization on the left scale.
	left = axes[0]
	left.plot(dates, util_values, color="tab:blue", label="Refinery utilization")
	left.set_ylabel("Utilization (%)", color="tab:blue")
	# Plot gasoline prices on the right scale because the units differ.
	right = left.twinx()
	right.plot(dates, price_values, color="tab:red", label="Gasoline retail price")
	right.set_ylabel("Dollars per gallon", color="tab:red")
	# Explain the two measures shown in the upper panel.
	left.set_title("U.S. refinery utilization and retail gasoline prices")
	# Plot utilization changes against gasoline-price changes for the raw relationship test.
	axes[1].scatter(util_changes, price_returns, alpha=0.35, s=14, color="tab:purple", label="Monthly observations")
	# Draw the simple least-squares line to visualize the unadjusted association.
	line_x = np.linspace(float(util_changes.min()), float(util_changes.max()), 100)
	axes[1].plot(line_x, fit.intercept + fit.slope * line_x, color="black", label="Unadjusted OLS fit")
	# Display correlation statistics and the conditional utilization coefficient on the graph.
	axes[1].text(0.02, 0.98, f"Raw Pearson r={pearson.statistic:.3f} | Spearman ρ={spearman.statistic:.3f}\nConditional HAC utilization β={coefficients[3]:.3f}, 95% CI [{lower_bounds[3]:.3f}, {upper_bounds[3]:.3f}], p={hac_p_values[3]:.3g}", transform=axes[1].transAxes, va="top")
	# Label monthly changes and the utilization unit.
	axes[1].set_xlabel("Refinery utilization monthly change (percentage points)")
	axes[1].set_ylabel("Gasoline price monthly change (%)")
	axes[1].set_title("Statistical check: raw association and crude/inventory-controlled slope")
	# Format years and grid both panels.
	left.xaxis.set_major_locator(mdates.YearLocator(4))
	left.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	left.grid(True, alpha=0.25)
	axes[1].grid(True, alpha=0.25)
	# Merge line labels from the two price axes into one legend.
	lines = left.get_lines() + right.get_lines()
	left.legend(lines, [line.get_label() for line in lines], loc="upper left")
	axes[1].legend(loc="lower right")
	# Tighten spacing, save the figure, and return it to the interactive caller.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	return fig


if __name__ == "__main__":  # Draw Step 6 when run as an interactive script.
	plot_refining_constraints()  # The -i shebang leaves a REPL after this call.
