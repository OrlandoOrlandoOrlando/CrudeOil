#!.venv/bin/python -i

import main  # Reuse the project's EIA API client, API key, and response cache.
import requests  # Identify network/API failures without echoing request URLs or keys.
import numpy as np  # Calculate weekly quantities and fit the two curve shapes.
import matplotlib.pyplot as plt  # Plot observations, candidate fits, and the demand shift.
import matplotlib.dates as mdates  # Format weekly dates as calendar years.
from datetime import datetime  # Convert EIA's YYYY-MM-DD periods into dates.


def plot_supply_and_demand(start="1990-01-01", end="2026-12-31", polynomial_degree=2):
	"""Plot weekly U.S. crude supply against gasoline price and an assumed demand proxy."""
	# Fetch one weekly EIA series, retaining its period and numeric value.
	def fetch(route, series_id):
		# Request weekly values in chronological order from the EIA Open Data API.
		try:
			query = {
				"frequency": "weekly",  # Keep supply, stocks, and prices at weekly frequency.
				"data[0]": "value",  # Request the measured numeric value.
				"facets[series][]": series_id,  # Select the desired EIA weekly series.
				"start": start,  # Apply the requested first date.
				"end": end,  # Apply the requested final date.
				"sort[0][column]": "period",  # Sort records by their week-ending date.
				"sort[0][direction]": "asc",  # Put older observations before newer ones.
				"length": 5000,  # The full weekly history fits in one EIA page.
				"offset": 0,  # Request only the needed first and complete page.
			}
			response = requests.get(f"https://api.eia.gov/v2/{route}", params={"api_key": main.env["EIA_API_KEY"], **query}, timeout=(5, 25))
			response.raise_for_status()
			response = response.json()
		except requests.RequestException:
			raise RuntimeError("EIA request failed; check network access and the weekly series route/identifier") from None
		# Read the EIA response rows without making the helper's unnecessary empty-page request.
		rows = response.get("response", {}).get("data", [])
		# Normalize each source's reporting date to Monday of its ISO week for matching.
		weekly_values = {}
		for row in rows:
			if row.get("value") in (None, "NA", ""):
				continue
			period_date = datetime.strptime(row["period"], "%Y-%m-%d").date()
			iso_year, iso_week, _ = period_date.isocalendar()
			week_start = datetime.fromisocalendar(iso_year, iso_week, 1).date().isoformat()
			weekly_values[week_start] = float(row["value"])
		return weekly_values

	# Fetch weekly crude production and imports, measured in thousand barrels per day.
	production = fetch("petroleum/sum/sndw/data", "WCRFPUS2")
	imports = fetch("petroleum/sum/sndw/data", "WCRIMUS2")
	# Fetch commercial crude stocks and U.S. regular gasoline retail prices.
	stocks = fetch("petroleum/stoc/wstk/data", "WCESTUS1")
	prices = fetch("petroleum/pri/gnd/data", "EMM_EPMRR_PTE_NUS_DPG")
	# Match all four series by reported week so every plotted point uses concurrent data.
	weeks = sorted(set(production) & set(imports) & set(stocks) & set(prices))
	# Require enough observations to estimate and compare the requested curve shapes.
	if len(weeks) < max(8, polynomial_degree + 3):
		raise ValueError("EIA returned too few matched weekly observations for curve fitting")
	# Convert the common week labels for plotting and calculate total weekly crude supply.
	dates = [datetime.strptime(week, "%Y-%m-%d") for week in weeks]
	# EIA's production/import values are thousand barrels per day; multiply by seven days.
	# Series units and definitions: https://www.eia.gov/dnav/pet/pet_sum_sndw_dcus_nus_w.htm
	quantity_supply = np.array([(production[week] + imports[week]) * 7 for week in weeks])
	# Use retail gasoline dollars per gallon as a product-price observation for crude supply.
	price = np.array([prices[week] for week in weeks])
	# EIA stocks are week-ending inventories in thousand barrels.
	stock_values = np.array([stocks[week] for week in weeks])
	# Define the requested draw ratio exactly as beginning stocks minus ending stocks.
	# Formula/stock series reference: https://www.eia.gov/dnav/pet/pet_stoc_wstk_dcu_nus_w.htm
	stock_draw = stock_values[:-1] - stock_values[1:]
	# Pair each week's draw with that same week's supply, dropping the first week without a prior stock.
	quantity_supply = quantity_supply[1:]
	price = price[1:]
	dates = dates[1:]
	stock_draw_ratio = stock_draw / quantity_supply
	# Turn the stated stock-ratio assumption into a relative demand-quantity proxy.
	# The user's assumed sign convention is followed here: a larger ratio shifts inferred demand left.
	demand_quantity = quantity_supply * (1 - stock_draw_ratio)
	# Center the proxy around no shift so the displayed demand curve has a clear baseline.
	shift = np.median(quantity_supply - demand_quantity)
	# Keep fitted curves numerically stable by fitting quantity on a centered scale.
	quantity_center = float(np.mean(quantity_supply))
	quantity_scale = float(np.std(quantity_supply))
	if quantity_scale == 0:
		raise ValueError("Weekly supply has no variation, so a supply curve cannot be fitted")
	supply_x = (quantity_supply - quantity_center) / quantity_scale
	demand_x = (demand_quantity - quantity_center) / quantity_scale
	# Fit a straight line and a second-degree polynomial using least squares.
	# The minimized residual sum of squares is Σ(yᵢ - ŷᵢ)²; see the fitting example:
	# https://github.com/scipy/scipy/blob/main/scipy/optimize/_minpack_py.py
	linear_supply = np.polyfit(supply_x, price, 1)
	polynomial_supply = np.polyfit(supply_x, price, polynomial_degree)
	linear_demand = np.polyfit(demand_x, price, 1)
	polynomial_demand = np.polyfit(demand_x, price, polynomial_degree)
	# Calculate R-squared and root-mean-square error to compare fits on the same observations.
	def fit_checks(observed, fitted):
		# R-squared compares residual error with variation around the observed mean.
		residual_sum = np.sum((observed - fitted) ** 2)
		total_sum = np.sum((observed - np.mean(observed)) ** 2)
		r_squared = 1 - residual_sum / total_sum if total_sum else float("nan")
		# RMSE gives a typical fit error in the same units as the gasoline price.
		rmse = np.sqrt(np.mean((observed - fitted) ** 2))
		return r_squared, rmse
	# Evaluate both supply fits and both demand-proxy fits at the observed quantities.
	linear_supply_check = fit_checks(price, np.polyval(linear_supply, supply_x))
	polynomial_supply_check = fit_checks(price, np.polyval(polynomial_supply, supply_x))
	linear_demand_check = fit_checks(price, np.polyval(linear_demand, demand_x))
	polynomial_demand_check = fit_checks(price, np.polyval(polynomial_demand, demand_x))
	# Create supply-fit, supply/demand-curve, and proxy-diagnostic panels.
	fig, axes = plt.subplots(3, 1, figsize=(12, 14), gridspec_kw={"height_ratios": [1, 1.2, 0.8]})
	# Plot the weekly price/quantity observations before interpreting any fitted line.
	axes[0].scatter(quantity_supply, price, s=12, alpha=0.3, color="tab:blue", label="Weekly observations")
	# Generate a smooth quantity grid for displaying the candidate supply curves.
	quantity_grid = np.linspace(float(quantity_supply.min()), float(quantity_supply.max()), 300)
	grid_scaled = (quantity_grid - quantity_center) / quantity_scale
	# Convert the candidate fits back into price predictions on the original quantity scale.
	axes[0].plot(quantity_grid, np.polyval(linear_supply, grid_scaled), color="tab:orange", linewidth=2, label=f"Linear fit: R²={linear_supply_check[0]:.3f}, RMSE=${linear_supply_check[1]:.3f}")
	axes[0].plot(quantity_grid, np.polyval(polynomial_supply, grid_scaled), color="tab:green", linewidth=2, label=f"Degree-{polynomial_degree} fit: R²={polynomial_supply_check[0]:.3f}, RMSE=${polynomial_supply_check[1]:.3f}")
	# Label the supply plot with observed units and the price definition.
	axes[0].set_xlabel("U.S. crude production + imports (thousand barrels per week)")
	axes[0].set_ylabel("U.S. regular gasoline price ($ per gallon)")
	axes[0].set_title("Weekly crude quantity paired with U.S. regular gasoline price")
	# Plot the fitted supply curve against the inferred demand curve in price/quantity space.
	axes[1].scatter(quantity_supply, price, s=10, alpha=0.15, color="gray", label="Observed price/quantity pairs")
	axes[1].scatter(demand_quantity, price, s=12, alpha=0.25, color="tab:purple", label="Demand-proxy quantities")
	# Evaluate both selected polynomial fits over a shared quantity range.
	demand_grid_scaled = (quantity_grid - quantity_center) / quantity_scale
	axes[1].plot(quantity_grid, np.polyval(polynomial_supply, grid_scaled), color="tab:blue", linewidth=2.5, label=f"Supply, degree {polynomial_degree}")  # Draw the selected supply fit.
	axes[1].plot(quantity_grid, np.polyval(polynomial_demand, demand_grid_scaled), color="tab:red", linewidth=2.5, label=f"Demand proxy, degree {polynomial_degree}")  # Draw the selected shifted-demand fit.
	# Show the demand movement implied by the median observed stock ratio.
	median_supply = float(np.median(quantity_supply))
	median_demand = float(np.median(demand_quantity))
	median_price = float(np.median(price))
	axes[1].annotate("inferred demand shift", xy=(median_demand, median_price), xytext=(median_supply, median_price), arrowprops={"arrowstyle": "->", "color": "black"}, ha="center")
	# Label both axes in the requested quantity/price units.
	axes[1].set_xlabel("Quantity (thousand barrels per week; proxy for demand quantity)")
	axes[1].set_ylabel("U.S. regular gasoline price ($ per gallon)")
	axes[1].set_title("Fitted supply curve and inventory-shifted demand proxy")
	# Display the requested stock ratio over time as an explicit intermediate check.
	axes[2].scatter(dates, stock_draw_ratio * 100, s=12, alpha=0.35, color="tab:purple", label="(start stocks − end stocks) / weekly supply")
	# Add a zero line to distinguish stock builds from stock draws under the chosen sign.
	axes[2].axhline(0, color="black", linewidth=1, linestyle="--", label="No weekly stock change")
	# Annotate the ratio's assumed direction so viewers can inspect the demand-shift rule.
	axes[2].text(0.02, 0.97, "Assumption used: larger draw ratio shifts inferred demand left\nDemand quantity = supply × (1 − draw ratio)", transform=axes[2].transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
	# Label this panel as the proxy check rather than an independently observed demand series.
	axes[2].set_ylabel("Stock draw / weekly supply (%)")
	axes[2].set_title("Weekly inventory-based demand proxy")
	# Display curve comparison metrics in the figure as a visible model check.
	axes[2].text(0.02, 0.68, f"Supply fit R²: linear={linear_supply_check[0]:.3f}, polynomial={polynomial_supply_check[0]:.3f}\nDemand-proxy fit R²: linear={linear_demand_check[0]:.3f}, polynomial={polynomial_demand_check[0]:.3f}\nMedian horizontal demand shift: {shift:,.0f} thousand barrels/week", transform=axes[2].transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
	# Format the time axis and add grids/legends to make both checks readable.
	axes[2].xaxis.set_major_locator(mdates.YearLocator(4))
	axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	for axis in axes:
		axis.grid(True, alpha=0.25)
	axes[0].legend(loc="best")
	axes[1].legend(loc="best")
	axes[2].legend(loc="lower right")
	# Tighten the layout and write the figure to the established output filename.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	# Return the Matplotlib figure so it remains available in the interactive prompt.
	return fig


if __name__ == "__main__":  # Draw the supply/demand figure when launched with `./supply.py .env`.
	plot_supply_and_demand()  # Run the analysis before the -i shebang opens the interactive prompt.
