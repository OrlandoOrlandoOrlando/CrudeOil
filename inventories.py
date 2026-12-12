#!.venv/bin/python -i

import main  # Use the shared EIA client and response cache.
import numpy as np  # Calculate percentage changes and the fit line.
import matplotlib.pyplot as plt  # Draw and save the figure.
import matplotlib.dates as mdates  # Format the time-series axes.
from datetime import datetime  # Parse EIA monthly period strings.
from scipy import stats  # Calculate the statistical checks.


def plot_inventory_and_gasoline_price(start="1990-01-01", end="2026-12-31"):
	"""Step 3: compare inventory levels and changes with gasoline prices."""
	# Fetch an EIA weekly or monthly series and discard missing values.
	def fetch(route, series_id, frequency):
		# Request sorted numeric observations for a single series.
		rows = main.fetch_EIA_entries(route, **{
			"frequency": frequency,  # Preserve the series' natural cadence.
			"data[0]": "value",  # Select its numeric values.
			"facets[series][]": series_id,  # Select the EIA series.
			"start": start,  # Bound the first requested period.
			"end": end,  # Bound the final requested period.
			"sort[0][column]": "period",  # Sort by observation date.
			"sort[0][direction]": "asc",  # Keep oldest rows first.
		})
		# Index numeric rows by their EIA period.
		return {row["period"]: float(row["value"]) for row in rows if row.get("value") not in (None, "NA", "")}
	# Fetch weekly commercial crude ending stocks.
	crude_weekly = fetch("petroleum/stoc/wstk/data", "WCESTUS1", "weekly")
	# Fetch weekly finished motor gasoline ending stocks.
	gasoline_weekly = fetch("petroleum/stoc/wstk/data", "WGTSTUS1", "weekly")
	# Fetch monthly U.S. regular retail gasoline prices.
	gasoline_prices = fetch("petroleum/pri/gnd/data", "EMM_EPMR_PTE_NUS_DPG", "monthly")
	# Convert weekly stocks to the last reported week in each month.
	def month_end_values(weekly_values):
		# Start with a clean dictionary keyed by YYYY-MM.
		monthly_values = {}
		# Sorted weeks overwrite earlier weeks from the same month.
		for week in sorted(weekly_values):
			monthly_values[week[:7]] = weekly_values[week]
		# Return one month-end stock observation per month.
		return monthly_values
	# Apply the same monthly alignment rule to both inventory series.
	crude_stocks = month_end_values(crude_weekly)
	gasoline_stocks = month_end_values(gasoline_weekly)
	# Restrict analysis to months present in all three datasets.
	periods = sorted(set(crude_stocks) & set(gasoline_stocks) & set(gasoline_prices))
	# Require enough paired observations for monthly changes.
	if len(periods) < 3:
		raise ValueError("EIA returned fewer than three overlapping inventory and price months")
	# Convert periods to dates for plotting.
	dates = [datetime.strptime(period, "%Y-%m") for period in periods]
	# Extract aligned stock and price observations into arrays.
	crude_values = np.array([crude_stocks[period] for period in periods])
	gas_stock_values = np.array([gasoline_stocks[period] for period in periods])
	price_values = np.array([gasoline_prices[period] for period in periods])
	# Calculate the monthly percentage change for gasoline prices and gasoline stocks.
	# Formula reference: https://www.eia.gov/electricity/annual/pdf/tech_notes.pdf#page=2
	price_changes = np.diff(price_values) / price_values[:-1] * 100
	stock_changes = np.diff(gas_stock_values) / gas_stock_values[:-1] * 100
	# Compute linear correlation, rank correlation, and the ordinary least-squares fit.
	pearson = stats.pearsonr(stock_changes, price_changes)
	spearman = stats.spearmanr(stock_changes, price_changes)
	fit = stats.linregress(stock_changes, price_changes)
	# Give levels, prices, and statistical comparison separate panels.
	fig, axes = plt.subplots(3, 1, figsize=(12, 12), gridspec_kw={"height_ratios": [1.1, 0.8, 1.1]})
	# Plot both inventory series in their shared unit.
	axes[0].plot(dates, crude_values, label="Commercial crude stocks")
	axes[0].plot(dates, gas_stock_values, label="Finished gasoline stocks")
	# Explain the stock unit and label the inventory panel.
	axes[0].set_ylabel("Thousand barrels")
	axes[0].set_title("U.S. petroleum inventory levels")
	# Plot retail gasoline price on its own scale.
	axes[1].plot(dates, price_values, color="tab:red", label="Retail gasoline price")
	# Label the price panel's units.
	axes[1].set_ylabel("Dollars per gallon")
	axes[1].set_title("Retail gasoline price")
	# Plot the monthly changes used in the correlation checks.
	axes[2].scatter(stock_changes, price_changes, alpha=0.35, s=14, color="tab:purple")
	# Draw the least-squares line as a visual summary, not a causal estimate.
	line_x = np.linspace(float(stock_changes.min()), float(stock_changes.max()), 100)
	axes[2].plot(line_x, fit.intercept + fit.slope * line_x, color="black", label="Least-squares fit")
	# Put the correlation and fit statistics on the graph; this p-value is nominal.
	axes[2].text(0.02, 0.98, f"Pearson r={pearson.statistic:.3f} | Spearman ρ={spearman.statistic:.3f} | R²={fit.rvalue ** 2:.3f} | nominal p={pearson.pvalue:.3g}", transform=axes[2].transAxes, va="top")
	# Label the month-to-month change axes.
	axes[2].set_xlabel("Gasoline stock monthly change (%)")
	axes[2].set_ylabel("Gasoline price monthly change (%)")
	# State the statistical comparison shown by the scatter.
	axes[2].set_title("Statistical check: gasoline stock changes and price changes")
	# Format time axes and grid the two time-series panels.
	for axis in axes[:2]:
		axis.xaxis.set_major_locator(mdates.YearLocator(4))
		axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
		axis.grid(True, alpha=0.25)
	# Grid the scatter and identify plotted lines.
	axes[2].grid(True, alpha=0.25)
	axes[0].legend(loc="upper left")
	axes[1].legend(loc="upper left")
	axes[2].legend(loc="lower right")
	# Fit the layout and save the figure to the agreed output name.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	# Return the figure for interactive inspection or further editing.
	return fig


if __name__ == "__main__":  # Direct script runs create the figure before the interactive prompt.
	plot_inventory_and_gasoline_price()  # Run Step 3 using the configured EIA credentials.
