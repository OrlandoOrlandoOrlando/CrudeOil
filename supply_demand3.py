#!.venv/bin/python -i

# Theory check and method 3:
# The stock disposition identity is Q_s = refinery inputs + exports + (ending stocks - beginning stocks).
# Rearranging gives total dispositions = Q_s + (beginning stocks - ending stocks).
# Therefore a positive start-minus-end value is a stock draw and implies dispositions exceeded Q_s.
# A negative value is a stock build and implies dispositions fell short of Q_s.
# The ratio r = (beginning stocks - ending stocks) / Q_s measures this imbalance relative to supply.
# Multiplying by Q_s returns the imbalance quantity, so the inventory-shifted proxy is:
# Q_d,proxy = Q_s * (1 + r) = Q_s + (beginning stocks - ending stocks).
# This is a proxy for refinery inputs plus exports (not final gasoline consumption or total demand).
# Each week's stock imbalance horizontally shifts the observed quantity before fitting P = k / Q_d.
# The inverse price/quantity shape is an imposed assumption, not a result of the disposition identity.
# Supply and demand curves are not structurally identified from weekly equilibrium observations alone.
# EIA weekly series units and disposition data: https://www.eia.gov/dnav/pet/pet_sum_sndw_dcus_nus_w.htm
# Least squares minimizes sum((observed - fitted)^2); NIST reference:
# https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm

import numpy as np  # Calculate inventory-shifted quantities and fit the candidate curves.
import matplotlib.pyplot as plt  # Plot the supply fits, inventory imbalance, and combined curves.
import matplotlib.dates as mdates  # Display years on the weekly stock-imbalance chart.
import supply  # Reuse the established EIA data loader and supply-curve fitting methods.
from datetime import datetime  # Convert ISO week labels to dates for the time-series panel.
def check_datapoints(weeks, quantity_supply, quantity_demand, price):
    print("\n--- DATA POINT SUMMARY ---")
    print(f"Matched weekly observations: {len(weeks)}")
    print(f"Supply observations: {len(quantity_supply)}")
    print(f"Demand proxy observations: {len(quantity_demand)}")
    print(f"Price observations: {len(price)}")
    print(f"First observation: {weeks[0]}")
    print(f"Last observation: {weeks[-1]}")
    print(f"Total observations: {len(price)}")

def plot_supply_demand_method3(start="1990-01-01", end="2026-12-31", polynomial_degree=2):
	"""Plot descriptive supply fits and an inverse demand proxy shifted by inventory imbalance."""
	# Load matched U.S. production, imports, gasoline prices, and crude-stock levels.
	weeks, quantity_supply, price, stock_values = supply.load_weekly_market_data(start, end)
	# Compute stock start minus end and pair the weekly change with current supply and price.
	demand_difference = stock_values[:-1] - stock_values[1:]
	quantity_supply = quantity_supply[1:]
	price = price[1:]
	weeks = weeks[1:]
	# Calculate relative imbalance and use it to shift supply into an implied disposition quantity.
	demand_difference_ratio = demand_difference / quantity_supply
	quantity_demand = quantity_supply * (1 + demand_difference_ratio)
	# Retain finite, positive quantities and prices so both curve fits are well defined.
	valid = np.isfinite(quantity_supply) & np.isfinite(demand_difference_ratio) & np.isfinite(quantity_demand) & np.isfinite(price)
	valid &= (quantity_supply > 0) & (quantity_demand > 0) & (price > 0)
	quantity_supply = quantity_supply[valid]
	quantity_demand = quantity_demand[valid]
	demand_difference = demand_difference[valid]
	demand_difference_ratio = demand_difference_ratio[valid]
	price = price[valid]
	weeks = [week for week, keep in zip(weeks, valid) if keep]
	if len(price) < 8:
		raise ValueError("Fewer than eight valid weeks for the supply-demand method")
	# Fit linear and polynomial descriptive supply-price schedules on the same weeks.
	supply_fits = supply.fit_supply_curve(quantity_supply, price, polynomial_degree)
	# Fit the assumed inverse demand form P = k/Q by ordinary least squares.
	# Differentiating sum((P_i - k/Q_i)^2) with respect to k gives this closed-form estimate.
	inverse_scale = float(np.sum(price / quantity_demand) / np.sum(1 / quantity_demand ** 2))
	# Calculate the observed-price R-squared for the inverse demand proxy.
	inverse_fitted_price = inverse_scale / quantity_demand
	inverse_sse = float(np.sum((price - inverse_fitted_price) ** 2))
	price_sst = float(np.sum((price - np.mean(price)) ** 2))
	inverse_r_squared = 1 - inverse_sse / price_sst if price_sst else float("nan")
	# Print the accounting interpretation and fit diagnostics before creating the figure.
	print("Method 3: inventory-shifted inverse demand proxy")
	print(f"Matched weeks: n={len(price)}, {weeks[0]} through {weeks[-1]}")
	print("Stock draw = beginning stocks - ending stocks; positive means a net draw.")
	print("Demand proxy quantity = supply * (1 + stock-draw/supply) = supply + stock draw.")
	print(f"Supply fits: linear R²={supply_fits['linear']['r_squared']:.4f}; degree-{polynomial_degree} R²={supply_fits['polynomial']['r_squared']:.4f}")
	print(f"Inverse demand proxy P=k/Q: k={inverse_scale:.6g}; R²={inverse_r_squared:.4f}")
	print("R² is descriptive; inverse demand shape is imposed and the observed curves are not causally identified.")
	# Convert aligned week labels to dates for plotting the stock imbalance through time.
	dates = [datetime.strptime(week, "%Y-%m-%d") for week in weeks]
	# Prepare quantity grids in original units for smooth fitted supply and demand lines.
	supply_grid = np.linspace(float(quantity_supply.min()), float(quantity_supply.max()), 300)
	supply_grid_scaled = (supply_grid - supply_fits["center"]) / supply_fits["scale"]
	demand_grid = np.linspace(float(quantity_demand.min()), float(quantity_demand.max()), 300)
	# Create an ordered three-panel figure: observed supply, stock imbalance, and combined curves.
	fig, axes = plt.subplots(3, 1, figsize=(12, 13), gridspec_kw={"height_ratios": [1.0, 0.8, 1.2]})
	# Panel one shows each week's price and production-plus-import quantity with alternative fits.
	axes[0].scatter(quantity_supply, price, s=11, alpha=0.22, color="tab:blue", label="Weekly supply/price observations")
	axes[0].plot(supply_grid, np.polyval(supply_fits["linear"]["coefficients"], supply_grid_scaled), color="tab:orange", linewidth=2, label=f"Linear fit (R²={supply_fits['linear']['r_squared']:.3f})")
	axes[0].plot(supply_grid, np.polyval(supply_fits["polynomial"]["coefficients"], supply_grid_scaled), color="tab:green", linewidth=2, label=f"Degree-{polynomial_degree} fit (R²={supply_fits['polynomial']['r_squared']:.3f})")
	axes[0].set_ylabel("Gasoline price ($/gallon)")
	axes[0].set_title("1. Observed weekly production + imports versus petroleum-product price")
	# Panel two visualizes the relative excess/disposition imbalance requested by the method.
	axes[1].plot(dates, demand_difference_ratio, color="tab:purple", alpha=0.45, label="(Stock start − stock end) / supply")
	axes[1].axhline(0, color="gray", linestyle="--", linewidth=1)
	window = 13
	if len(demand_difference_ratio) >= window:
		moving_average = np.convolve(demand_difference_ratio, np.ones(window) / window, mode="valid")
		axes[1].plot(dates[window - 1:], moving_average, color="black", linewidth=2, label="13-week moving average")
	check_datapoints(weeks, quantity_supply, quantity_demand, price)
	axes[1].set_ylabel("Stock draw / supply")
	axes[1].set_title("2. Inventory imbalance used to shift the demand quantity")
	# Panel three compares observed supply and inventory-shifted quantities against price.
	axes[2].scatter(quantity_supply, price, s=9, alpha=0.14, color="tab:blue", label="Supply quantity / price")
	axes[2].scatter(quantity_demand, price, s=10, alpha=0.2, color="tab:purple", label="Inventory-shifted demand proxy / price")
	axes[2].plot(supply_grid, np.polyval(supply_fits["linear"]["coefficients"], supply_grid_scaled), color="tab:blue", linewidth=2, label="Linear supply fit")
	axes[2].plot(supply_grid, np.polyval(supply_fits["polynomial"]["coefficients"], supply_grid_scaled), color="tab:green", linewidth=2, label=f"Degree-{polynomial_degree} supply fit")
	axes[2].plot(demand_grid, inverse_scale / demand_grid, color="tab:red", linewidth=2.5, label=f"Inverse demand proxy P=k/Q (R²={inverse_r_squared:.3f})")
	axes[2].text(0.98, 0.97, "Right shift when stocks draw; left shift when stocks build.\nDemand quantity is refinery inputs + exports proxy.\nInverse shape is assumed, not identified by stock accounting.", transform=axes[2].transAxes, va="top", ha="right", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
	axes[2].set_xlabel("Weekly quantity (thousand barrels/week)")
	axes[2].set_ylabel("Gasoline price ($/gallon)")
	axes[2].set_title("3. Fitted supply schedules and inventory-shifted inverse demand proxy")
	# Format dates and add readable grids and legends across the three steps.
	axes[1].xaxis.set_major_locator(mdates.YearLocator(4))
	axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	for axis in axes:
		axis.grid(True, alpha=0.25)
		axis.legend(loc="best" if axis is not axes[2] else "lower right")
	# Save to the requested common figure path and return all series for interactive inspection.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	return {"weeks": weeks, "quantity_supply": quantity_supply, "quantity_demand": quantity_demand, "demand_difference": demand_difference, "demand_difference_ratio": demand_difference_ratio, "price": price, "supply_fits": supply_fits, "inverse_scale": inverse_scale, "inverse_r_squared": inverse_r_squared, "figure": fig}


if __name__ == "__main__":  # Run the analysis before opening the interactive prompt.
	method3_results = plot_supply_demand_method3()  # Leave the data and fit summaries available in the REPL.
