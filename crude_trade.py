#!.venv/bin/python -i

import main  # Reuse the configured EIA client.
import numpy as np  # Draw fitted regression lines.
import matplotlib.pyplot as plt  # Create and save the Step 5 figure.
from scipy import stats  # Calculate trade correlations and regression summaries.


def plot_us_crude_trade_dependence(start="1990", end="2026"):
	"""Step 5: compare U.S. crude production with imports and exports."""
	# Fetch one annual U.S. crude series, filtering to physical units.
	def fetch(activity_id):
		# Ask EIA for this U.S. crude activity and period range.
		rows = main.fetch_EIA_entries("international/data", **{
			"frequency": "annual",  # Use one observation per year.
			"data[0]": "value",  # Return the volume value.
			"facets[countryRegionId][]": "USA",  # Restrict results to the United States.
			"facets[productId][]": "57",  # Select crude oil including lease condensate.
			"facets[activityId][]": activity_id,  # Select production, imports, or exports.
			"facets[unit][]": "TBPD",  # Keep all three series in thousand barrels per day.
			"start": start,  # Use the caller's first year.
			"end": end,  # Use the caller's last year.
			"sort[0][column]": "period",  # Sort by year.
			"sort[0][direction]": "asc",  # Keep old observations before new ones.
		})
		# Retain numeric observations and ignore missing or unavailable values.
		return {row["period"]: float(row["value"]) for row in rows if row.get("value") not in (None, "NA", "")}
	# Fetch production, imports, and exports using EIA activity identifiers.
	production = fetch("1")
	imports = fetch("3")
	exports = fetch("4")
	# Keep only years for which all three trade-balance components exist.
	years = sorted(set(production) & set(imports) & set(exports))
	# Raise an explicit error rather than making an empty graph.
	if len(years) < 3:
		raise ValueError("EIA returned fewer than three common U.S. crude trade years")
	# Calculate net imports using the EIA definition: imports minus exports.
	# Formula reference: https://www.eia.gov/dnav/pet/TblDefs/pet_move_neti_tbldef2.asp
	net_imports = {year: imports[year] - exports[year] for year in years}
	# Calculate an indicative share of production-plus-net-import crude availability.
	# This project ratio is a denominator choice; it is not an EIA-published dependence index.
	latest_year = years[-1]
	net_import_share = net_imports[latest_year] / (production[latest_year] + net_imports[latest_year]) * 100
	# Prepare annual production and net-import arrays for the statistical scatter.
	production_values = np.array([production[year] for year in years])
	net_import_values = np.array([net_imports[year] for year in years])
	# Calculate Pearson, Spearman, and least-squares statistics for the annual association.
	pearson = stats.pearsonr(production_values, net_import_values)
	spearman = stats.spearmanr(production_values, net_import_values)
	fit = stats.linregress(production_values, net_import_values)
	# Make one time-series panel and one relationship-check panel.
	fig, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [1.2, 1]})
	# Plot production, gross imports, gross exports, and their net import balance by year.
	axes[0].plot(years, [production[year] for year in years], marker="o", label="Production")
	axes[0].plot(years, [imports[year] for year in years], marker="o", label="Imports")
	axes[0].plot(years, [exports[year] for year in years], marker="o", label="Exports")
	axes[0].plot(years, [net_imports[year] for year in years], linestyle="--", label="Net imports")
	# Label the compatible unit and explain the latest-year share displayed.
	axes[0].set_ylabel("Thousand barrels per day")
	axes[0].set_title(f"U.S. crude trade balance; net-import share {net_import_share:.1f}% in {latest_year}")
	# Plot net imports against domestic output for a visual association check.
	axes[1].scatter(production_values, net_import_values, alpha=0.7, color="tab:purple", label="Annual observations")
	# Draw the least-squares line across the observed production range.
	line_x = np.linspace(float(production_values.min()), float(production_values.max()), 100)
	axes[1].plot(line_x, fit.intercept + fit.slope * line_x, color="black", label="Least-squares fit")
	# Annotate both correlation measures and fit strength directly on the graph.
	axes[1].text(0.02, 0.98, f"Pearson r={pearson.statistic:.3f} | Spearman ρ={spearman.statistic:.3f} | R²={fit.rvalue ** 2:.3f} | nominal p={pearson.pvalue:.3g}", transform=axes[1].transAxes, va="top")
	# Label the scatter in the same thousand-barrel-per-day unit as the time series.
	axes[1].set_xlabel("U.S. crude production (thousand barrels per day)")
	axes[1].set_ylabel("U.S. net crude imports (thousand barrels per day)")
	axes[1].set_title("Statistical check: domestic production and net imports")
	# Add grids and legends to both panels.
	for axis in axes:
		axis.grid(True, alpha=0.25)
	axes[0].legend(loc="upper left", ncol=2)
	axes[1].legend(loc="lower right")
	# Fit layout, save the requested file, and return the figure for interactive use.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	return fig


if __name__ == "__main__":  # Run the Step 5 analysis when the module is launched directly.
	plot_us_crude_trade_dependence()  # The -i shebang leaves the interpreter available afterward.
