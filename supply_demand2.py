#!.venv/bin/python -i

# Method 2: estimate an inventory-adjusted demand association with a time control.
# The weekly stock-flow identity gives Q_d = Q_s + (beginning stocks - ending stocks).
# Here Q_s is U.S. crude production plus imports, converted from TBPD to barrels/week.
# Fit P_t = beta_0 + beta_Q * z(Q_d,t) + beta_T * z(time_t) + error_t by OLS.
# Holding the time trend fixed produces a downward-sloping conditional price/quantity line.
# OLS minimizes sum((observed price - fitted price)^2); NIST reference:
# https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm
# R-squared = 1 - SSE/SST for this model; it includes quantity and the time control.
# EIA weekly supply and stocks units/source:
# https://www.eia.gov/dnav/pet/pet_sum_sndw_dcus_nus_w.htm
# This is an in-sample descriptive association, not a causally identified demand curve.
# A chronological holdout is reported because time trends can inflate in-sample fit.

import numpy as np  # Construct stock-adjusted quantities and least-squares regressions.
import matplotlib.pyplot as plt  # Show stock changes, fitted prices, and the conditional curve.
import matplotlib.dates as mdates  # Format the weekly date axis.
from scipy import stats  # Calculate the quantity coefficient's conventional t-test p-value.
import supply  # Reuse the validated EIA weekly supply, price, and stock loader.
from datetime import datetime  # Convert the normalized EIA weeks to plot dates.


def analyze_supply_demand_method2(start="1990-01-01", end="2026-12-31", holdout_fraction=0.2):
	"""Fit a stock-adjusted demand association with a linear time control and plot it."""
	# Load matched weekly production, imports, gasoline prices, and ending stock levels.
	weeks, quantity_supply, price, stock_values = supply.load_weekly_market_data(start, end)
	# Calculate beginning minus ending stocks so positive values represent a stock draw.
	demand_difference = stock_values[:-1] - stock_values[1:]
	# Pair each stock movement with supply and price for the week ending at the new stock level.
	quantity_supply = quantity_supply[1:]
	price = price[1:]
	weeks = weeks[1:]
	# Add stock draws to current supply to obtain the implied weekly disposition quantity.
	quantity_demand = quantity_supply + demand_difference
	# Keep only finite observations with positive quantity and price for the model.
	valid = np.isfinite(quantity_demand) & np.isfinite(demand_difference) & np.isfinite(price) & (quantity_demand > 0) & (price > 0)
	quantity_demand = quantity_demand[valid]
	quantity_supply = quantity_supply[valid]
	demand_difference = demand_difference[valid]
	price = price[valid]
	weeks = [week for week, keep in zip(weeks, valid) if keep]
	# Require a nontrivial chronological holdout and enough training weeks to fit OLS.
	if not 0 < holdout_fraction < 0.5:
		raise ValueError("holdout_fraction must be between zero and 0.5")
	if len(price) < 20:
		raise ValueError("Fewer than 20 valid weeks; method 2 needs a larger sample")
	# Standardize quantity and time for interpretable, numerically stable coefficients.
	quantity_center = float(np.mean(quantity_demand))
	quantity_scale = float(np.std(quantity_demand))
	if quantity_scale == 0:
		raise ValueError("Inventory-adjusted demand quantity has no variation")
	quantity_z = (quantity_demand - quantity_center) / quantity_scale
	time_z = np.linspace(-1.0, 1.0, len(price))
	# Set a chronological split so later weeks can test whether the association travels forward.
	train_end = int(len(price) * (1 - holdout_fraction))
	if train_end < 10 or len(price) - train_end < 2:
		raise ValueError("Not enough weeks in the chronological training or holdout set")
	# Form the OLS design with an intercept, stock-adjusted quantity, and linear time trend.
	design = np.column_stack((np.ones(len(price)), quantity_z, time_z))
	train_design = design[:train_end]
	train_price = price[:train_end]
	# Estimate descriptive coefficients on all observations, minimizing squared residuals.
	coefficients = np.linalg.lstsq(design, price, rcond=None)[0]
	# Also fit only the earlier period to produce a separate chronological validation.
	train_coefficients = np.linalg.lstsq(train_design, train_price, rcond=None)[0]
	# Calculate the in-sample fitted values and in-sample R-squared for the full model.
	fitted_price = design @ coefficients
	residual_sum = float(np.sum((price - fitted_price) ** 2))
	total_sum = float(np.sum((price - np.mean(price)) ** 2))
	r_squared = 1 - residual_sum / total_sum if total_sum else float("nan")
	# Calculate training R-squared and chronological holdout R-squared separately.
	train_prediction = train_design @ train_coefficients
	train_sse = float(np.sum((train_price - train_prediction) ** 2))
	train_sst = float(np.sum((train_price - np.mean(train_price)) ** 2))
	train_r_squared = 1 - train_sse / train_sst if train_sst else float("nan")
	holdout_price = price[train_end:]
	holdout_prediction = design[train_end:] @ train_coefficients
	holdout_sse = float(np.sum((holdout_price - holdout_prediction) ** 2))
	holdout_sst = float(np.sum((holdout_price - np.mean(holdout_price)) ** 2))
	holdout_r_squared = 1 - holdout_sse / holdout_sst if holdout_sst else float("nan")
	# Estimate conventional full-sample OLS standard errors and a two-sided quantity p-value.
	degrees_freedom = len(price) - design.shape[1]
	if degrees_freedom <= 0:
		raise ValueError("Insufficient residual degrees of freedom for the OLS coefficient check")
	full_residuals = price - fitted_price
	residual_variance = float(np.sum(full_residuals ** 2) / degrees_freedom)
	covariance = residual_variance * np.linalg.inv(design.T @ design)
	standard_errors = np.sqrt(np.diag(covariance))
	quantity_t = float(coefficients[1] / standard_errors[1]) if standard_errors[1] else float("nan")
	quantity_p_value = float(2 * stats.t.sf(abs(quantity_t), degrees_freedom))
	# Print model details so the claimed fit threshold and validation are inspectable.
	print("Method 2: stock-adjusted demand with linear time control")
	print(f"Matched weeks: n={len(price)}, {weeks[0]} through {weeks[-1]}")
	print("Demand quantity = production + imports + (beginning stocks - ending stocks)")
	print(f"Full fit: {len(price)} weeks; training sample: {train_end}; chronological holdout: {len(price) - train_end}")
	print(f"OLS price model: intercept + beta_Q * standardized demand quantity + beta_T * standardized time")
	print(f"beta_Q={coefficients[1]:.6g} $/gallon per SD demand quantity; p={quantity_p_value:.6g}")
	print(f"In-sample R²={r_squared:.4f}; training-only R²={train_r_squared:.4f}; later holdout R²={holdout_r_squared:.4f}")
	print("In-sample R² includes both quantity and time; it is not the R² of a causal demand curve.")
	# Convert normalized week starts to dates for the time-based panels.
	dates = [datetime.strptime(week, "%Y-%m-%d") for week in weeks]
	# Set time to its mean (zero standardized units) to draw the conditional price/quantity line.
	quantity_grid = np.linspace(float(np.min(quantity_demand)), float(np.max(quantity_demand)), 300)
	quantity_grid_z = (quantity_grid - quantity_center) / quantity_scale
	conditional_price = coefficients[0] + coefficients[1] * quantity_grid_z
	# Show the inventory draw, actual versus fitted price, and conditional demand association.
	fig, axes = plt.subplots(3, 1, figsize=(12, 13), gridspec_kw={"height_ratios": [0.8, 1.0, 1.2]})
	# Panel one exposes the weekly inventory movement used to adjust the quantity proxy.
	axes[0].plot(dates, demand_difference, color="tab:purple", alpha=0.5, label="Beginning stocks − ending stocks")
	axes[0].axhline(0, color="gray", linestyle="--", linewidth=1)
	axes[0].set_ylabel("Stock draw (thousand barrels/week)")
	axes[0].set_title("1. Inventory change used in the demand quantity")
	# Panel two shows the fitted time series and marks which weeks were held out.
	axes[1].plot(dates, price, color="tab:blue", alpha=0.4, linewidth=1, label="Observed gasoline price")
	axes[1].plot(dates, fitted_price, color="tab:orange", linewidth=1.6, label=f"OLS fit (full-sample R²={r_squared:.3f})")
	axes[1].axvline(dates[train_end], color="black", linestyle="--", label=f"Holdout starts (R²={holdout_r_squared:.3f})")
	axes[1].set_ylabel("Price ($/gallon)")
	axes[1].set_title("2. Observed price and stock-adjusted model fit")
	# Panel three plots the inverse conditional quantity association, holding time fixed.
	axes[2].scatter(quantity_demand[:train_end], price[:train_end], s=10, alpha=0.18, color="tab:blue", label="Training weeks")
	axes[2].scatter(quantity_demand[train_end:], price[train_end:], s=13, alpha=0.45, color="tab:orange", label="Chronological holdout")
	axes[2].plot(quantity_grid, conditional_price, color="tab:red", linewidth=2.5, label="Conditional line (time held at sample midpoint)")
	axes[2].set_xlabel("Inventory-adjusted demand quantity (thousand barrels/week)")
	axes[2].set_ylabel("U.S. regular gasoline price ($/gallon)")
	axes[2].set_title(f"3. Conditional demand association (beta_Q={coefficients[1]:.3f}; model R²={r_squared:.3f})")
	# Add calendar formatting, grid lines, and legends to make each step auditable.
	axes[0].xaxis.set_major_locator(mdates.YearLocator(4))
	axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	axes[1].xaxis.set_major_locator(mdates.YearLocator(4))
	axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	for axis in axes:
		axis.grid(True, alpha=0.25)
		axis.legend(loc="best")
	# Save the requested figure name and return all fitted values for interactive inspection.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	return {"weeks": weeks, "quantity_supply": quantity_supply, "quantity_demand": quantity_demand, "demand_difference": demand_difference, "price": price, "coefficients": coefficients, "fitted_price": fitted_price, "r_squared": r_squared, "train_r_squared": train_r_squared, "holdout_r_squared": holdout_r_squared, "quantity_p_value": quantity_p_value, "figure": fig}


if __name__ == "__main__":  # Run the method before the shebang opens its interactive prompt.
	method2_results = analyze_supply_demand_method2()  # Keep fitted results available in the REPL.
