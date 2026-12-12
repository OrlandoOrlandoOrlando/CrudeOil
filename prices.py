#!.venv/bin/python -i

import main  # Reuse the project's EIA client, API key, and SQLite response cache.
import numpy as np  # Build regression lines and evenly spaced plotting coordinates.
import matplotlib.pyplot as plt  # Create and save the explanatory figure.
import matplotlib.dates as mdates  # Format monthly dates as readable calendar years.
from datetime import datetime  # Convert EIA period strings into Matplotlib dates.
from scipy import stats  # Calculate Pearson, Spearman, and linear-fit statistics.


def plot_crude_and_gasoline_prices(start="1990-01", end="2026-12"):
	"""Step 1: compare crude input prices with U.S. retail gasoline prices."""
	# Each request asks for one EIA monthly series and sorts it into time order.
	def fetch(route, series_id):
		# Pass the table, frequency, series identifier, and requested date range to EIA.
		rows = main.fetch_EIA_entries(route, **{
			"frequency": "monthly",  # Keep the three price series on a monthly cadence.
			"data[0]": "value",  # Request the numeric price observation.
			"facets[series][]": series_id,  # Select the specific EIA series.
			"start": start,  # Use the caller's inclusive beginning period.
			"end": end,  # Use the caller's inclusive ending period.
			"sort[0][column]": "period",  # Sort rows by their date field.
			"sort[0][direction]": "asc",  # Put the oldest observation first.
		})
		# Drop missing EIA values and index each retained price by month.
		return {row["period"]: float(row["value"]) for row in rows if row.get("value") not in (None, "NA", "")}

	# Fetch retail gasoline, WTI spot, and Brent spot prices from their EIA tables.
	series = {
		"Gasoline": fetch("petroleum/pri/gnd/data", "EMM_EPMR_PTE_NUS_DPG"),  # U.S. regular gasoline, dollars per gallon.
		"WTI": fetch("petroleum/pri/spt/data", "RWTC"),  # Cushing WTI, dollars per barrel.
		"Brent": fetch("petroleum/pri/spt/data", "RBRTE"),  # Europe Brent, dollars per barrel.
	}
	# Keep only months present in all three series to ensure every comparison is paired.
	periods = sorted(set.intersection(*(set(values) for values in series.values())))
	# Require two or more common periods so a change and correlation can be calculated.
	if len(periods) < 2:
		raise ValueError("EIA returned fewer than two overlapping monthly price observations")
	# Convert YYYY-MM strings to date objects for the time-series panels.
	dates = [datetime.strptime(period, "%Y-%m") for period in periods]
	# Calculate monthly percentage changes using EIA's percent-change definition.
	# Formula reference: https://www.eia.gov/electricity/annual/pdf/tech_notes.pdf#page=2
	returns = {
		name: np.array([(values[current] - values[previous]) / values[previous] * 100 for previous, current in zip(periods, periods[1:])])
		for name, values in series.items()
	}
	# Use three panels: price levels, percentage changes, and the statistical scatter check.
	fig, axes = plt.subplots(3, 1, figsize=(12, 13), gridspec_kw={"height_ratios": [1.2, 1, 1.2]})
	# Give gasoline and crude their own axes because dollars per gallon and barrel differ.
	crude_axis = axes[0].twinx()
	# Assign fixed colors so series remain visually identifiable across all panels.
	colors = {"Gasoline": "tab:green", "WTI": "tab:blue", "Brent": "tab:orange"}
	# Plot each price on the axis that matches its unit and date support.
	for name, values in series.items():
		price_axis = axes[0] if name == "Gasoline" else crude_axis
		price_axis.plot(dates, [values[period] for period in periods], color=colors[name], label=name)
	# Label the distinct scales so readers do not compare the raw dollar values directly.
	axes[0].set_ylabel("Gasoline price ($/gallon)")
	crude_axis.set_ylabel("Crude price ($/barrel)")
	# Describe why the first panel contains series on two scales.
	axes[0].set_title("Monthly prices: gasoline and crude use different units")
	# Plot returns against calendar time to compare the size and timing of price changes.
	for name, values in returns.items():
		axes[1].plot(dates[1:], values, color=colors[name], label=name, alpha=0.85)
	# Label the relative-change unit and explain the causal limit of a visual comparison.
	axes[1].set_ylabel("Month-to-month change (%)")
	axes[1].set_title("Price changes move together in time; this panel does not establish causation")
	# Use gasoline returns as the outcome and WTI/Brent returns as the input-price checks.
	gas_returns = returns["Gasoline"]
	change_periods = periods[1:]
	# Plot each crude-return relationship and its ordinary least-squares reference line.
	for name in ("WTI", "Brent"):
		crude_returns = returns[name]
		fit = stats.linregress(crude_returns, gas_returns)
		# Compare crude's prior-month return with the current gasoline return to test lead timing.
		lagged_pearson = stats.pearsonr(crude_returns[:-1], gas_returns[1:])
		axes[2].scatter(crude_returns, gas_returns, s=12, alpha=0.35, color=colors[name], label=f"{name} monthly returns")
		line_x = np.linspace(float(crude_returns.min()), float(crude_returns.max()), 100)
		axes[2].plot(line_x, fit.intercept + fit.slope * line_x, color=colors[name], linewidth=2, label=f"{name} OLS fit")
		pearson = stats.pearsonr(crude_returns, gas_returns)
		spearman = stats.spearmanr(crude_returns, gas_returns)
		axes[2].text(0.02, 0.98 if name == "WTI" else 0.77, f"{name}: same-month r={pearson.statistic:.3f}, ρ={spearman.statistic:.3f}, R²={fit.rvalue ** 2:.3f}; prior-month r={lagged_pearson.statistic:.3f}", transform=axes[2].transAxes, va="top", color=colors[name])
	# Name the scatter axes so a positive slope has an interpretable direction.
	axes[2].set_xlabel("Crude oil monthly price change (%)")
	axes[2].set_ylabel("Gasoline monthly price change (%)")
	axes[2].set_title("Statistical check: crude and gasoline monthly changes")
	# Add light grids and year ticks to make each panel easier to read.
	for axis in axes:
		axis.grid(True, alpha=0.25)
		axis.xaxis.set_major_locator(mdates.YearLocator(4))
		axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	# Combine the two price axes' line labels into a single price-panel legend.
	price_lines = axes[0].get_lines() + crude_axis.get_lines()
	axes[0].legend(price_lines, [line.get_label() for line in price_lines], loc="upper left")
	# Add legends to returns and scatter panels so color encodes the same series throughout.
	axes[1].legend(loc="upper left")
	axes[2].legend(loc="lower right", fontsize="small")
	# Leave room for axis labels and save the latest graph using the agreed filename.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	# Return the figure so an interactive user can inspect or further customize it.
	return fig


if __name__ == "__main__":  # Allow `./prices.py .env` to draw the figure before opening the REPL.
	plot_crude_and_gasoline_prices()  # Run this module's Step 1 analysis when launched directly.
