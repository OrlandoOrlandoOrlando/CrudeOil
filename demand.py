#!.venv/bin/python -i

import numpy as np  # Calculate stock-flow demand differences and inverse-curve fits.
import matplotlib.pyplot as plt  # Draw the demand-difference and potential demand panels.
import matplotlib.dates as mdates  # Format weekly dates in the time-series panel.
import supply  # Reuse the shared EIA weekly data loader and avoid duplicate fetch logic.
from datetime import datetime  # Convert ISO week labels to plotting dates.


def calculate_demand_curve(weeks, quantity_supply, price, stock_values):
	"""Estimate a stock-balance demand quantity and fit an inverse price curve."""
	# Stock values are week-ending levels, so start minus end is positive on a stock draw.
	# Stocks are measured in thousand barrels: https://www.eia.gov/dnav/pet/pet_stoc_wstk_dcu_nus_w.htm
	demand_difference = stock_values[:-1] - stock_values[1:]
	# Pair the stock draw with supply and price for the week ending at each new stock level.
	quantity_supply = quantity_supply[1:]
	price = price[1:]
	weeks = weeks[1:]
	# Under supply = refinery inputs + exports + (ending stocks − beginning stocks),
	# implied dispositions equal supply + (beginning stocks − ending stocks).
	quantity_demand = quantity_supply + demand_difference
	# Express the observed stock-balance difference as the requested share of supply.
	demand_difference_ratio = demand_difference / quantity_supply
	# Remove any points whose implied demand quantity cannot be used in an inverse curve.
	valid = np.isfinite(quantity_demand) & np.isfinite(price) & (quantity_demand > 0) & (price > 0)
	quantity_demand = quantity_demand[valid]
	quantity_supply = quantity_supply[valid]
	demand_difference = demand_difference[valid]
	demand_difference_ratio = demand_difference_ratio[valid]
	price = price[valid]
	weeks = [week for week, keep in zip(weeks, valid) if keep]
	if len(price) < 8:
		raise ValueError("Fewer than eight valid weeks for the demand proxy")
	# Fit an inverse-proportional demand curve, price = k / demand quantity.
	# Least-squares k follows from minimizing Σ(priceᵢ − k / quantityᵢ)²:
	# k = Σ(priceᵢ / quantityᵢ) / Σ(1 / quantityᵢ²); least-squares reference:
	# https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm
	inverse_scale = float(np.sum(price / quantity_demand) / np.sum(1 / quantity_demand ** 2))
	# Calculate an R-squared fit check for this deliberately inverse-shaped candidate.
	fitted_price = inverse_scale / quantity_demand
	residual_sum = float(np.sum((price - fitted_price) ** 2))
	total_sum = float(np.sum((price - np.mean(price)) ** 2))
	r_squared = 1 - residual_sum / total_sum if total_sum else float("nan")
	return {
		"weeks": weeks,
		"quantity_supply": quantity_supply,
		"quantity_demand": quantity_demand,
		"demand_difference": demand_difference,
		"demand_difference_ratio": demand_difference_ratio,
		"price": price,
		"inverse_scale": inverse_scale,
		"r_squared": r_squared,
	}


def load_demand_data(start="1990-01-01", end="2026-12-31"):
	"""Fetch weekly EIA data and calculate the inventory-balance demand proxy."""
	# Use the same matched data as supply.py so week alignment stays consistent.
	weeks, quantity_supply, price, stock_values = supply.load_weekly_market_data(start, end)
	return calculate_demand_curve(weeks, quantity_supply, price, stock_values)


def plot_demand_curve(start="1990-01-01", end="2026-12-31"):
	"""Plot the weekly stock-balance difference and its potential inverse demand curve."""
	# Calculate implied demand quantities and the inverse-proportional candidate curve.
	data = load_demand_data(start, end)
	# Convert reporting-week Mondays to dates for the demand-difference panel.
	dates = [datetime.strptime(week, "%Y-%m-%d") for week in data["weeks"]]
	# Create one time panel and one demand-curve panel to show the construction.
	fig, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [0.9, 1.1]})
	# Show how much implied demand exceeds or falls short of contemporaneous supply.
	axes[0].plot(dates, data["demand_difference"], color="tab:purple", alpha=0.45, label="Beginning stocks − ending stocks")
	# Add a 13-week moving average to expose sustained changes without altering the model inputs.
	window = 13
	if len(data["demand_difference"]) >= window:
		moving_average = np.convolve(data["demand_difference"], np.ones(window) / window, mode="valid")
		axes[0].plot(dates[window - 1:], moving_average, color="black", linewidth=2, label="13-week moving average")
	# Zero means stock levels were unchanged; positive values are net draws under this sign rule.
	axes[0].axhline(0, color="gray", linestyle="--", linewidth=1)
	axes[0].set_ylabel("Demand − supply proxy (thousand barrels/week)")
	axes[0].set_title("Weekly demand difference implied by crude stock changes")
	# Plot price against the implied demand quantity and overlay the inverse candidate.
	axes[1].scatter(data["quantity_demand"], data["price"], s=12, alpha=0.25, color="tab:purple", label="Weekly demand-proxy observations")
	quantity_grid = np.linspace(float(data["quantity_demand"].min()), float(data["quantity_demand"].max()), 300)
	axes[1].plot(quantity_grid, data["inverse_scale"] / quantity_grid, color="tab:red", linewidth=2.5, label=f"Potential inverse demand: P=k/Q (R²={data['r_squared']:.3f})")
	# Label the assumed inverse relation and report its fit check visibly.
	axes[1].set_xlabel("Implied demand quantity (thousand barrels/week)")
	axes[1].set_ylabel("U.S. regular gasoline price ($/gallon)")
	axes[1].set_title("Potential downward-sloping demand curve")
	axes[1].text(0.02, 0.97, "Demand quantity = supply + (start stocks − end stocks)\nCurve shape P = k/Q is imposed as a demand assumption", transform=axes[1].transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
	# Format time ticks and use light grids to make shifts and curve fit easy to inspect.
	axes[0].xaxis.set_major_locator(mdates.YearLocator(4))
	axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	for axis in axes:
		axis.grid(True, alpha=0.25)
	axes[0].legend(loc="best")
	axes[1].legend(loc="best")
	# Save the demand figure to the shared graph filename and return it interactively.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	return fig


if __name__ == "__main__":  # Allow `./demand.py .env` to run the demand module interactively.
	plot_demand_curve()  # Draw the demand-difference and potential curve before opening the REPL.
