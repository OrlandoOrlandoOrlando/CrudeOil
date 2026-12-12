#!.venv/bin/python -i

import main  # Reuse the configured EIA client and SQLite response cache.
import numpy as np  # Build fitted regression lines.
import matplotlib.pyplot as plt  # Plot the annual trends and regression.
from scipy import stats  # Calculate ordinary least-squares regression summaries.

def check_datapoint_counts(production, exports, saudi_imports):
    """Report available and commonly matched annual observations."""

    series = {
        "U.S. Production": production,
        "Crude Exports": exports,
        "Saudi Imports": saudi_imports,
    }

    print("\n--- DATAPOINT COUNTS ---")

    for name, data in series.items():
        print(f"{name}: {len(data)} valid observations")

    common_years = sorted(
        set(production) & set(exports) & set(saudi_imports)
    )

    print(f"\nCommon observations used in regressions: {len(common_years)}")
    print(f"First year: {common_years[0] if common_years else 'N/A'}")
    print(f"Last year: {common_years[-1] if common_years else 'N/A'}")
    print(f"Years used: {common_years}")

    return len(common_years)


def analyze_us_crude_production_vs_saudi_imports(start="1990", end="2026"):
	"""Regress Saudi crude imports on U.S. crude production by year.

	Both series are annual average rates in thousand barrels per day (MBBL/D).
	The function also fits separate linear time trends to show their directions.
	"""
	# Fetch annual U.S. crude oil field production in thousand barrels per day.
	production_rows = main.fetch_EIA_entries("petroleum/crd/crpdn/data", **{
		"frequency": "annual",  # Use one observation per calendar year.
		"data[0]": "value",  # Request the numeric production value.
		"facets[series][]": "MCRFPUS2",  # U.S. crude oil field production.
		"start": start,
		"end": end,
		"sort[0][column]": "period",
		"sort[0][direction]": "asc",
	})
	# Fetch annual U.S. crude exports, matching the production unit.
	export_rows = main.fetch_EIA_entries("petroleum/move/exp/data", **{
		"frequency": "annual",
		"data[0]": "value",
		"facets[product][]": "EPC0",  # Crude oil only.
		"facets[process][]": "EEX",  # Exports.
		"facets[duoarea][]": "NUS-Z00",  # U.S. national total.
		"start": start,
		"end": end,
		"sort[0][column]": "period",
		"sort[0][direction]": "asc",
	})
	# Fetch annual U.S. crude imports from Saudi Arabia, matching the production unit.
	saudi_rows = main.fetch_EIA_entries("petroleum/move/impcus/data", **{
		"frequency": "annual",
		"data[0]": "value",
		"facets[product][]": "EPC0",  # Crude oil only, comparable with crude production.
		"facets[process][]": "IM0",  # Imports.
		"facets[duoarea][]": "NUS-NSA",  # Saudi Arabia as country of origin.
		"start": start,
		"end": end,
		"sort[0][column]": "period",
		"sort[0][direction]": "asc",
	})
	# Annual EIA tables return both annual volumes and average daily rates; keep the latter.
	
	def annual_daily_rates(rows):
		values = {}
		for row in rows:
			if row.get("units") != "MBBL/D" or row.get("value") in (None, "NA", ""):
				continue
			try:
				values[str(row["period"])] = float(row["value"])
			except (KeyError, TypeError, ValueError):
				continue
		return values
	production = annual_daily_rates(production_rows)
	exports = annual_daily_rates(export_rows)
	saudi_imports = annual_daily_rates(saudi_rows)
	n_datapoints = check_datapoint_counts(
		production, exports, saudi_imports
	)
	# Use only years with all three values so each model uses the same observations.
	years = sorted(set(production) & set(exports) & set(saudi_imports))
	if len(years) < 3:
		raise ValueError("Fewer than three common annual production, export, and Saudi import observations")
	year_values = np.asarray([int(year) for year in years], dtype=float)
	production_values = np.asarray([production[year] for year in years], dtype=float)
	export_values = np.asarray([exports[year] for year in years], dtype=float)
	saudi_values = np.asarray([saudi_imports[year] for year in years], dtype=float)
	production_minus_exports = production_values - export_values
	# Compare the original fit with a fit using crude production remaining after exports.
	production_import_fit = stats.linregress(production_values, saudi_values)
	net_production_import_fit = stats.linregress(production_minus_exports, saudi_values)
	production_trend = stats.linregress(year_values, production_values)
	saudi_trend = stats.linregress(year_values, saudi_values)
	pearson = stats.pearsonr(production_values, saudi_values)
	# Draw annual histories alongside the requested production-versus-import regression.
	fig, axes = plt.subplots(1, 2, figsize=(14, 6))
	axes[0].plot(year_values, production_values, marker="o", label="U.S. crude production")
	axes[0].plot(year_values, saudi_values, marker="o", label="Saudi crude imports")
	axes[0].set_xlabel("Year")
	axes[0].set_ylabel("Thousand barrels per day")
	axes[0].set_title("Annual U.S. crude production and Saudi imports")
	axes[0].grid(True, alpha=0.25)
	axes[0].legend()
	# Plot annual production-import pairs and the least-squares line.
	axes[1].scatter(production_values, saudi_values, color="tab:purple", alpha=0.8, label="Annual observations")
	line_x = np.linspace(production_values.min(), production_values.max(), 100)
	axes[1].plot(line_x, production_import_fit.intercept + production_import_fit.slope * line_x,
		color="black", label="Linear regression")
	axes[1].set_xlabel("U.S. crude production (thousand barrels per day)")
	axes[1].set_ylabel("Saudi crude imports (thousand barrels per day)")
	axes[1].set_title("Saudi imports vs. U.S. crude production")
	axes[1].text(
		0.04, 0.96,
		f"Slope={production_import_fit.slope:.3f}\nPearson r={pearson.statistic:.3f}\n"
		f"R²={production_import_fit.rvalue ** 2:.3f}\np={production_import_fit.pvalue:.3g}",
		transform=axes[1].transAxes, va="top",
		bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
	)
	axes[1].grid(True, alpha=0.25)
	axes[1].legend(loc="best")
	fig.suptitle(f"Annual EIA crude oil data, {years[0]}–{years[-1]} (MBBL/D)")
	fig.tight_layout()
	# Add a focused scatter/regression plot using production less crude exports.
	fig_net, ax_net = plt.subplots(figsize=(8, 6))
	ax_net.scatter(production_minus_exports, saudi_values, color="tab:green", alpha=0.8, label="Annual observations")
	net_line_x = np.linspace(production_minus_exports.min(), production_minus_exports.max(), 100)
	ax_net.plot(net_line_x, net_production_import_fit.intercept + net_production_import_fit.slope * net_line_x,
		color="black", label="Linear regression")
	ax_net.set_xlabel("U.S. crude production minus crude exports (thousand barrels per day)")
	ax_net.set_ylabel("Saudi crude imports (thousand barrels per day)")
	ax_net.set_title("Saudi crude imports vs. U.S. crude retained after exports")
	ax_net.text(
		0.04, 0.96,
		f"Slope={net_production_import_fit.slope:.3f}\nPearson r={stats.pearsonr(production_minus_exports, saudi_values).statistic:.3f}\n"
		f"R²={net_production_import_fit.rvalue ** 2:.3f}\np={net_production_import_fit.pvalue:.3g}\n"
		f"Production-only R²={production_import_fit.rvalue ** 2:.3f}",
		transform=ax_net.transAxes, va="top",
		bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
	)
	ax_net.grid(True, alpha=0.25)
	ax_net.legend(loc="best")
	fig_net.tight_layout()
	# Summarize the fitted relationships and independent trends for the terminal output.
	print(f"Common annual observations: {years[0]}–{years[-1]} (n={len(years)})")
	print(f"U.S. production trend: {production_trend.slope:+.1f} thousand barrels/day per year; p={production_trend.pvalue:.3g}")
	print(f"Saudi import trend: {saudi_trend.slope:+.1f} thousand barrels/day per year; p={saudi_trend.pvalue:.3g}")
	print(f"Saudi imports vs U.S. production: slope={production_import_fit.slope:.3f}, r={pearson.statistic:.3f}, "
		f"R²={production_import_fit.rvalue ** 2:.3f}, p={production_import_fit.pvalue:.3g}")
	print(f"Saudi imports vs production minus crude exports: slope={net_production_import_fit.slope:.3f}, "
		f"R²={net_production_import_fit.rvalue ** 2:.3f}, p={net_production_import_fit.pvalue:.3g}")
	return {
		"years": years,
		"production": production,
		"crude_exports": exports,
		"production_minus_crude_exports": dict(zip(years, production_minus_exports)),
		"saudi_imports": saudi_imports,
		"production_import_regression": production_import_fit,
		"production_minus_exports_import_regression": net_production_import_fit,
		"production_time_trend": production_trend,
		"saudi_import_time_trend": saudi_trend,
		"pearson_correlation": pearson,
		"figure": fig,
		"net_production_figure": fig_net,
	}


if __name__ == "__main__":  # Fetch the EIA series and display the analysis figure.
	result = analyze_us_crude_production_vs_saudi_imports()
	plt.show()
