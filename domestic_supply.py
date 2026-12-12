#!.venv/bin/python -i

import main  # Use the project EIA client, which reads its key from the .env argument.
import numpy as np  # Build a least-squares reference line for the scatter check.
import matplotlib.pyplot as plt  # Draw the time series and the statistical panel.
import matplotlib.dates as mdates  # Label monthly periods on the time axis.
from datetime import datetime  # Convert YYYY-MM observations to plotting dates.
from scipy import stats  # Compute Pearson, Spearman, and linear-fit statistics.


def plot_domestic_petroleum_balance(start="1990-01-01", end="2026-12-31"):
	"""Step 2: compare crude production with gasoline product supplied."""
	# Fetch a monthly EIA series and return only numeric observations by month.
	def fetch(route, series_id):
		# Query the requested monthly table, series, and date range in ascending order.
		rows = main.fetch_EIA_entries(route, **{
			"frequency": "monthly",  # Request a cadence that can be compared across these inputs.
			"data[0]": "value",  # Return the measured series values.
			"facets[series][]": series_id,  # Select the series to fetch from the EIA table.
			"start": start,  # Respect the caller's start date.
			"end": end,  # Respect the caller's end date.
			"sort[0][column]": "period",  # Order observations chronologically.
			"sort[0][direction]": "asc",  # Make month-to-month comparisons well-defined.
		})
		# Exclude missing EIA values and convert the rest to floating-point numbers.
		return {row["period"]: float(row["value"]) for row in rows if row.get("value") not in (None, "NA", "")}

	# Fetch crude production and finished motor gasoline supplied in thousand barrels per day.
	production = fetch("petroleum/crd/crpdn/data", "MCRFPUS2")
	supplied = fetch("petroleum/cons/psup/data", "MGFUPUS2")
	# Restrict analysis to months measured in both upstream production and product supplied.
	periods = sorted(set(production) & set(supplied))
	# Stop with a useful message if EIA has no aligned observations for these dates.
	if len(periods) < 2:
		raise ValueError("EIA returned fewer than two overlapping monthly supply observations")
	# Convert common month labels to date objects for the first panel.
	dates = [datetime.strptime(period, "%Y-%m") for period in periods]
	# Read values in the exact common-period order used by both calculations.
	production_values = np.array([production[period] for period in periods])
	supplied_values = np.array([supplied[period] for period in periods])
	# Calculate monthly percentage changes so long-run level trends do not dominate the scatter.
	# Formula reference: https://www.eia.gov/electricity/annual/pdf/tech_notes.pdf#page=2
	production_changes = np.diff(production_values) / production_values[:-1] * 100
	supplied_changes = np.diff(supplied_values) / supplied_values[:-1] * 100
	# Compute Pearson, rank-based Spearman, and least-squares checks on matched monthly changes.
	pearson = stats.pearsonr(production_changes, supplied_changes)
	spearman = stats.spearmanr(production_changes, supplied_changes)
	fit = stats.linregress(production_changes, supplied_changes)
	# Create a time-series panel and a scatter panel so both context and statistical check are visible.
	fig, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [1.2, 1]})
	# Plot upstream crude production and downstream gasoline supplied without implying a balance identity.
	axes[0].plot(dates, production_values, label="Crude oil field production")
	axes[0].plot(dates, supplied_values, label="Finished motor gasoline supplied")
	# Label the common volumetric rate and identify the supplied series as a consumption proxy.
	axes[0].set_ylabel("Thousand barrels per day")
	axes[0].set_title("Different petroleum-chain stages; product supplied is a consumption proxy")
	# Add the month-to-month change scatter used for Pearson, Spearman, and linear fitting.
	axes[1].scatter(production_changes, supplied_changes, alpha=0.35, s=14, color="tab:purple")
	# Draw the fitted line so the direction and spread of the linear association are visible.
	line_x = np.linspace(float(production_changes.min()), float(production_changes.max()), 100)
	axes[1].plot(line_x, fit.intercept + fit.slope * line_x, color="black", label="Least-squares fit")
	# Annotate coefficients and R-squared beside the observations, not in a separate report only.
	axes[1].text(0.02, 0.98, f"Pearson r={pearson.statistic:.3f}\nSpearman ρ={spearman.statistic:.3f}\nOLS R²={fit.rvalue ** 2:.3f}\nNominal Pearson p={pearson.pvalue:.3g}", transform=axes[1].transAxes, va="top")
	# Label the comparison as changes to clarify exactly what each point represents.
	axes[1].set_xlabel("Crude production monthly change (%)")
	axes[1].set_ylabel("Gasoline supplied monthly change (%)")
	axes[1].set_title("Statistical check: co-movement is not a shortage test")
	# Format the upper panel dates and add light grids for easier reading.
	axes[0].xaxis.set_major_locator(mdates.YearLocator(4))
	axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	for axis in axes:
		axis.grid(True, alpha=0.25)
	# Place the series legend on the time panel and the fit legend on the scatter panel.
	axes[0].legend(loc="upper left")
	axes[1].legend(loc="lower right")
	# Size the plot, then save the latest output to the requested filename.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	# Return the figure to keep the function useful inside an interactive session.
	return fig


if __name__ == "__main__":  # Run Step 2 immediately while leaving the interpreter interactive.
	plot_domestic_petroleum_balance()  # Draw the figure when this module is launched as a script.
