#!.venv/bin/python -i

import numpy as np  # Build moving averages and smooth curve coordinates.
import matplotlib.pyplot as plt  # Plot supply observations, demand differences, and both curves.
import matplotlib.dates as mdates  # Display dates as readable calendar years.
import supply  # Share the live weekly supply loader and linear/polynomial fits.
import demand  # Share the stock-flow demand difference and inverse-curve estimate.
from datetime import datetime  # Convert normalized EIA week labels to dates.


def plot_supply_and_demand(start="1990-01-01", end="2026-12-31", polynomial_degree=2):
	"""Show the supply fit, inventory-based demand difference, and inverse demand curve."""
	# Fetch all weekly EIA series once for the combined figure.
	weeks, quantity_supply, price, stock_values = supply.load_weekly_market_data(start, end)
	# Calculate the stock-balance demand proxy from the already loaded observations.
	demand_data = demand.calculate_demand_curve(weeks, quantity_supply, price, stock_values)
	# Fit supply price schedules against the same week's production-plus-import quantity.
	supply_fits = supply.fit_supply_curve(quantity_supply[1:], price[1:], polynomial_degree)
	# Build calendar dates for the two chronological panels.
	supply_dates = [datetime.strptime(week, "%Y-%m-%d") for week in weeks]
	demand_dates = [datetime.strptime(week, "%Y-%m-%d") for week in demand_data["weeks"]]
	# Create supply, demand-difference, and combined-curve panels in methodological order.
	fig, axes = plt.subplots(3, 1, figsize=(12, 13), gridspec_kw={"height_ratios": [1.1, 0.8, 1.2]})
	# Show the observed weekly quantity/price points with linear and polynomial supply fits.
	axes[0].scatter(quantity_supply[1:], price[1:], s=12, alpha=0.25, color="tab:blue", label="Observed supply/price weeks")
	quantity_grid = np.linspace(float(quantity_supply[1:].min()), float(quantity_supply[1:].max()), 300)
	grid_scaled = (quantity_grid - supply_fits["center"]) / supply_fits["scale"]
	for name, color in (("linear", "tab:orange"), ("polynomial", "tab:green")):
		fit = supply_fits[name]
		fitted_price = np.polyval(fit["coefficients"], grid_scaled)
		axes[0].plot(quantity_grid, fitted_price, color=color, linewidth=2, label=f"{name.title()} supply fit (R²={fit['r_squared']:.3f})")
	# Label the first panel with the original quantity and product-price units.
	axes[0].set_ylabel("Gasoline price ($/gallon)")
	axes[0].set_xlabel("Crude production + imports (thousand barrels/week)")
	axes[0].set_title("Observed weekly supply-price relationship and fitted supply candidates")
	# Show the signed demand difference derived from starting minus ending crude stocks.
	axes[1].plot(demand_dates, demand_data["demand_difference"], color="tab:purple", alpha=0.4, label="Beginning stocks − ending stocks")
	# Add a 13-week rolling mean to highlight persistent changes in the balance difference.
	window = 13
	if len(demand_data["demand_difference"]) >= window:
		moving_average = np.convolve(demand_data["demand_difference"], np.ones(window) / window, mode="valid")
		axes[1].plot(demand_dates[window - 1:], moving_average, color="black", linewidth=2, label="13-week moving average")
	# The balance identity implies this stock draw is demand dispositions minus supply.
	axes[1].axhline(0, color="gray", linestyle="--", linewidth=1)
	axes[1].set_ylabel("Demand − supply proxy\n(thousand barrels/week)")
	axes[1].set_title("Demand difference over time from the crude stock-flow identity")
	# Overlay supply and demand in the requested price/quantity space.
	axes[2].scatter(quantity_supply[1:], price[1:], s=9, alpha=0.12, color="gray", label="Observed supply quantity/price")
	axes[2].scatter(demand_data["quantity_demand"], demand_data["price"], s=10, alpha=0.18, color="tab:purple", label="Inventory-implied demand quantity/price")
	# Draw the selected supply curve and the inverse-proportional candidate demand curve.
	axes[2].plot(quantity_grid, np.polyval(supply_fits["linear"]["coefficients"], grid_scaled), color="tab:blue", linewidth=2.5, label="Linear supply fit")
	axes[2].plot(quantity_grid, np.polyval(supply_fits["polynomial"]["coefficients"], grid_scaled), color="tab:green", linewidth=2, label=f"Degree-{polynomial_degree} supply fit")
	demand_grid = np.linspace(max(float(demand_data["quantity_demand"].min()), 1), float(demand_data["quantity_demand"].max()), 300)
	axes[2].plot(demand_grid, demand_data["inverse_scale"] / demand_grid, color="tab:red", linewidth=2.5, label=f"Potential inverse demand P=k/Q (R²={demand_data['r_squared']:.3f})")
	# State the algebra and imposed inverse shape so the candidate curve is auditable.
	axes[2].text(0.98, 0.97, "Balance identity: demand = supply + (start stocks − end stocks)\nDemand shape: P = k/Q; imposed inverse relation, not causal identification", transform=axes[2].transAxes, va="top", ha="right", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
	# Label the combined price/quantity panel and explain the product proxy.
	axes[2].set_xlabel("Quantity (thousand barrels/week; crude supply or implied dispositions)")
	axes[2].set_ylabel("U.S. regular gasoline price ($/gallon)")
	axes[2].set_title("Supply fit and potential downward-sloping demand curve")
	# Format time axes and add grids/legends for all three panels.
	# Apply calendar date formatting only to the demand time-series axis.
	axes[1].xaxis.set_major_locator(mdates.YearLocator(4))
	axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	for axis in axes:
		axis.grid(True, alpha=0.25)
		axis.legend(loc="upper left" if axis is not axes[2] else "lower right")
	# Save the combined analysis figure and return it to the interactive caller.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	return fig


if __name__ == "__main__":  # Allow `./supply_demand.py .env` to run the combined analysis.
	plot_supply_and_demand()  # Draw all three panels before opening the interactive prompt.
