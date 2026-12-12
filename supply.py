#!.venv/bin/python -i

import main  # Read the project's EIA API key from the .env argument.
import requests  # Make bounded-time direct requests without the busy SQLite cache.
import numpy as np  # Fit linear and polynomial supply-price relationships.
import matplotlib.pyplot as plt  # Plot weekly supply and the candidate supply curve.
import matplotlib.dates as mdates  # Format weekly time-series ticks.
from datetime import datetime  # Convert EIA period strings to calendar dates.


def fetch_weekly_series(route, series_id, start="1990-01-01", end="2026-12-31"):
	"""Fetch one EIA weekly series in one bounded request and normalize its week labels."""
	# Request one page because this project's full weekly history has fewer than 5,000 rows.
	query = {
		"frequency": "weekly",  # Keep supply, price, and stocks on weekly periods.
		"data[0]": "value",  # Request each series' numeric value.
		"facets[series][]": series_id,  # Select the requested EIA weekly series.
		"start": start,  # Apply the first requested date.
		"end": end,  # Apply the final requested date.
		"sort[0][column]": "period",  # Sort rows by the period label.
		"sort[0][direction]": "asc",  # Keep observations chronological.
		"length": 5000,  # Fit the data within one EIA API response page.
		"offset": 0,  # Avoid an unnecessary empty follow-up page.
	}
	# Send the request directly so a locked project cache cannot prevent analysis.
	try:
		response = requests.get(f"https://api.eia.gov/v2/{route}", params={"api_key": main.env["EIA_API_KEY"], **query}, timeout=(5, 25))
		response.raise_for_status()
		payload = response.json()
	except requests.RequestException:
		raise RuntimeError("EIA request failed; check connectivity and the weekly series route/identifier") from None
	# Extract result rows from the standard EIA v2 response envelope.
	rows = payload.get("response", {}).get("data", [])
	# Convert each source date to its ISO-week Monday so weekly tables align.
	values = {}
	for row in rows:
		if row.get("value") in (None, "NA", "--", ""):
			continue
		period_date = datetime.strptime(row["period"], "%Y-%m-%d").date()
		iso_year, iso_week, _ = period_date.isocalendar()
		week_start = datetime.fromisocalendar(iso_year, iso_week, 1).date().isoformat()
		values[week_start] = float(row["value"])
	return values


def load_weekly_market_data(start="1990-01-01", end="2026-12-31"):
	"""Return common-week crude supply, gasoline prices, and crude stock levels."""
	# Fetch crude production and imports from the EIA weekly supply/disposition table.
	production = fetch_weekly_series("petroleum/sum/sndw/data", "WCRFPUS2", start, end)
	imports = fetch_weekly_series("petroleum/sum/sndw/data", "WCRIMUS2", start, end)
	# Fetch weekly commercial crude stocks and U.S. regular gasoline retail prices.
	stocks = fetch_weekly_series("petroleum/stoc/wstk/data", "WCESTUS1", start, end)
	prices = fetch_weekly_series("petroleum/pri/gnd/data", "EMM_EPMRR_PTE_NUS_DPG", start, end)
	# Keep weeks where all four series have observations.
	weeks = sorted(set(production) & set(imports) & set(stocks) & set(prices))
	if len(weeks) < 8:
		raise ValueError("EIA returned fewer than eight matched weekly observations")
	# Convert daily production/import rates into thousand barrels per week.
	# EIA rates are TBPD; multiply by seven days: https://www.eia.gov/dnav/pet/pet_sum_sndw_dcus_nus_w.htm
	quantity_supply = np.array([(production[week] + imports[week]) * 7 for week in weeks])
	# Keep weekly gasoline price in dollars per gallon and stocks in thousand barrels.
	price = np.array([prices[week] for week in weeks])
	stock_values = np.array([stocks[week] for week in weeks])
	return weeks, quantity_supply, price, stock_values


def fit_supply_curve(quantity, price, polynomial_degree=2):
	"""Fit and summarize linear and polynomial price-versus-supply curves."""
	# Center and scale quantity to prevent instability in polynomial coefficient estimates.
	quantity_center = float(np.mean(quantity))
	quantity_scale = float(np.std(quantity))
	if quantity_scale == 0:
		raise ValueError("Weekly crude supply has no variation, so a curve cannot be fitted")
	quantity_scaled = (quantity - quantity_center) / quantity_scale
	# Fit ordinary least-squares straight-line and polynomial curves.
	# The fit minimizes Σ(priceᵢ − fitted_priceᵢ)²; see NIST regression guidance:
	# https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm
	linear_coefficients = np.polyfit(quantity_scaled, price, 1)
	polynomial_coefficients = np.polyfit(quantity_scaled, price, polynomial_degree)
	# Calculate fit statistics at the observed quantities for both candidate curves.
	def fit_stats(coefficients, degree):
		fitted = np.polyval(coefficients, quantity_scaled)
		residual_sum = float(np.sum((price - fitted) ** 2))
		total_sum = float(np.sum((price - np.mean(price)) ** 2))
		r_squared = 1 - residual_sum / total_sum if total_sum else float("nan")
		rmse = float(np.sqrt(np.mean((price - fitted) ** 2)))
		return {"coefficients": coefficients, "degree": degree, "r_squared": r_squared, "rmse": rmse}
	# Return coefficients and the scale needed to evaluate both curves on original units.
	return {
		"center": quantity_center,
		"scale": quantity_scale,
		"linear": fit_stats(linear_coefficients, 1),
		"polynomial": fit_stats(polynomial_coefficients, polynomial_degree),
	}


def plot_supply_curve(start="1990-01-01", end="2026-12-31", polynomial_degree=2):
	"""Plot weekly crude supply and compare linear and polynomial supply candidates."""
	# Load the shared weekly observations for the supply-only view.
	weeks, quantity, price, _stocks = load_weekly_market_data(start, end)
	# Convert normalized ISO week labels to dates for the time-series panel.
	dates = [datetime.strptime(week, "%Y-%m-%d") for week in weeks]
	# Fit both candidate supply curves and calculate their R-squared/RMSE checks.
	fits = fit_supply_curve(quantity, price, polynomial_degree)
	quantity_grid = np.linspace(float(quantity.min()), float(quantity.max()), 300)
	grid_scaled = (quantity_grid - fits["center"]) / fits["scale"]
	# Draw separate time series and quantity/price panels.
	fig, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [0.8, 1.2]})
	# Plot supply and price over time with separate axes because their units differ.
	axes[0].plot(dates, quantity, color="tab:blue", label="Crude production + imports")
	price_axis = axes[0].twinx()
	price_axis.plot(dates, price, color="tab:red", label="Regular gasoline price")
	axes[0].set_ylabel("Supply (thousand barrels/week)", color="tab:blue")
	price_axis.set_ylabel("Gasoline price ($/gallon)", color="tab:red")
	axes[0].set_title("Weekly U.S. crude supply and gasoline price")
	# Plot observed supply-price pairs and the two fitted price schedules.
	axes[1].scatter(quantity, price, s=12, alpha=0.3, color="tab:blue", label="Weekly observations")
	for name, color in (("linear", "tab:orange"), ("polynomial", "tab:green")):
		fit = fits[name]
		fitted_price = np.polyval(fit["coefficients"], grid_scaled)
		axes[1].plot(quantity_grid, fitted_price, color=color, linewidth=2, label=f"{name.title()} fit (R²={fit['r_squared']:.3f}, RMSE=${fit['rmse']:.3f})")
	# Label the observed relationship and mark the candidate curves as descriptive fits.
	axes[1].set_xlabel("Crude production + imports (thousand barrels per week)")
	axes[1].set_ylabel("U.S. regular gasoline price ($/gallon)")
	axes[1].set_title("Observed supply quantity and product-price relationship")
	# Format calendar years and add a combined legend for the twin-axis time series.
	axes[0].xaxis.set_major_locator(mdates.YearLocator(4))
	axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	lines = axes[0].get_lines() + price_axis.get_lines()
	axes[0].legend(lines, [line.get_label() for line in lines], loc="upper left")
	for axis in axes:
		axis.grid(True, alpha=0.25)
	axes[1].legend(loc="best")
	# Save each supply figure to the requested common output filename.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	return fig


if __name__ == "__main__":  # Allow `./supply.py .env` to run the supply module interactively.
	plot_supply_curve()  # Draw supply plots before opening the -i prompt.
