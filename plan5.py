#!.venv/bin/python -i


def plot_weekly_market_equilibrium(start="2000-01-01", end="2026-12-31", window=260, price_bins=15, show_plots=True, smoothing_weeks=12):
	"""Estimate weekly crude schedules with binned, monotone median curves."""
	import numpy as np
	import matplotlib.pyplot as plt
	import matplotlib.dates as mdates
	import plotly.graph_objects as go
	import requests
	import tempfile
	import webbrowser
	from datetime import datetime, timedelta
	from pathlib import Path
	from scipy.interpolate import PchipInterpolator
	from scipy.ndimage import gaussian_filter1d
	import main

	if window < 20:
		raise ValueError("The rolling window must contain at least 20 weeks")
	if price_bins < 4:
		raise ValueError("At least four price bins are required")
	if smoothing_weeks < 0:
		raise ValueError("The smoothing window cannot be negative")

	def fetch_weekly(route, series_id, frequency="weekly"):
		try:
			rows = main.fetch_EIA_entries(route, **{
				"frequency": frequency,
				"data[0]": "value",
				"facets[series][]": series_id,
				"start": start,
				"end": end,
				"sort[0][column]": "period",
				"sort[0][direction]": "asc",
			})
		except requests.RequestException:
			raise RuntimeError(f"EIA request failed for {series_id} on {route}; check connectivity") from None
		values = {}
		for row in rows:
			value = row.get("value")
			if value in (None, "NA", "--", ""):
				continue
			date = datetime.strptime(row["period"], "%Y-%m-%d").date()
			iso_year, iso_week, _ = date.isocalendar()
			week = datetime.fromisocalendar(iso_year, iso_week, 1).date().isoformat()
			values.setdefault(week, []).append(float(value))
		return {week: float(np.mean(observations)) for week, observations in values.items()}

	production = fetch_weekly("petroleum/sum/sndw/data", "WCRFPUS2")
	imports = fetch_weekly("petroleum/sum/sndw/data", "WCRIMUS2")
	refinery_inputs = fetch_weekly("petroleum/pnp/wiup/data", "WCRRIUS2")
	exports = fetch_weekly("petroleum/move/wkly/data", "WCREXUS2")
	stocks = fetch_weekly("petroleum/stoc/wstk/data", "WCESTUS1")
	wti = fetch_weekly("petroleum/pri/spt/data", "RWTC", "daily")
	series = (production, imports, refinery_inputs, exports, stocks, wti)
	weeks = sorted(set.intersection(*(set(values) for values in series)))
	if len(weeks) < window + 2:
		raise ValueError("Too few matched EIA weeks for the selected rolling window")

	week_dates = [datetime.strptime(week, "%Y-%m-%d") for week in weeks]
	prices = np.array([wti[week] for week in weeks], dtype=float)
	production_values = np.array([production[week] for week in weeks], dtype=float)
	import_values = np.array([imports[week] for week in weeks], dtype=float)
	refinery_values = np.array([refinery_inputs[week] for week in weeks], dtype=float)
	export_values = np.array([exports[week] for week in weeks], dtype=float)
	stock_levels = np.array([stocks[week] for week in weeks], dtype=float)
	stock_change = np.full(len(weeks), np.nan)
	for index in range(1, len(weeks)):
		elapsed_days = (week_dates[index] - week_dates[index - 1]).days
		if elapsed_days > 0:
			stock_change[index] = (stock_levels[index] - stock_levels[index - 1]) / elapsed_days
	observed_supply = production_values + import_values
	observed_disposition = refinery_values + export_values + stock_change

	# Pool observations into equal-count price bins and summarize each bin by medians.
	# Weighted pool-adjacent-violators then gives the closest monotone binned curve.
	def isotonic_fit(values, weights, increasing):
		direction = 1.0 if increasing else -1.0
		blocks = []
		for index, (value, weight) in enumerate(zip(values, weights)):
			blocks.append([index, index + 1, direction * float(value) * float(weight), float(weight)])
			while len(blocks) > 1:
				left_mean = blocks[-2][2] / blocks[-2][3]
				right_mean = blocks[-1][2] / blocks[-1][3]
				if left_mean <= right_mean:
					break
				left = blocks[-2]
				right = blocks[-1]
				blocks[-2:] = [[left[0], right[1], left[2] + right[2], left[3] + right[3]]]
		fitted = np.empty(len(values), dtype=float)
		for first, last, weighted_total, weight_total in blocks:
			fitted[first:last] = direction * weighted_total / weight_total
		return fitted

	def fit_curve(price_window, quantity_window, increasing):
		valid = np.isfinite(price_window) & np.isfinite(quantity_window)
		price_window = price_window[valid]
		quantity_window = quantity_window[valid]
		if len(price_window) < 20 or np.ptp(price_window) <= 1e-10:
			return None
		edges = np.unique(np.quantile(price_window, np.linspace(0.0, 1.0, price_bins + 1)))
		if len(edges) < 5:
			return None
		bin_ids = np.digitize(price_window, edges[1:-1], right=True)
		bin_prices = []
		bin_quantities = []
		bin_weights = []
		for bin_id in range(len(edges) - 1):
			mask = bin_ids == bin_id
			if not np.any(mask):
				continue
			bin_prices.append(float(np.median(price_window[mask])))
			bin_quantities.append(float(np.median(quantity_window[mask])))
			bin_weights.append(int(np.sum(mask)))
		bin_prices = np.asarray(bin_prices, dtype=float)
		bin_quantities = np.asarray(bin_quantities, dtype=float)
		bin_weights = np.asarray(bin_weights, dtype=float)
		unique_prices, inverse = np.unique(bin_prices, return_inverse=True)
		if len(unique_prices) < 4:
			return None
		if len(unique_prices) != len(bin_prices):
			combined_weights = np.bincount(inverse, weights=bin_weights)
			combined_quantities = np.bincount(inverse, weights=bin_quantities * bin_weights) / combined_weights
			bin_prices = unique_prices
			bin_quantities = combined_quantities
			bin_weights = combined_weights
		fitted_quantities = isotonic_fit(bin_quantities, bin_weights, increasing)
		return {"price": bin_prices, "quantity": fitted_quantities}

	def find_intersection(supply_curve, disposition_curve, supply_window, disposition_window):
		price_min = max(float(supply_curve["price"][0]), float(disposition_curve["price"][0]))
		price_max = min(float(supply_curve["price"][-1]), float(disposition_curve["price"][-1]))
		if price_min >= price_max:
			return {"price": None, "quantity": None, "supported": False, "status": "curves have no shared price range"}
		grid = np.unique(np.r_[
			price_min,
			supply_curve["price"][(supply_curve["price"] > price_min) & (supply_curve["price"] < price_max)],
			disposition_curve["price"][(disposition_curve["price"] > price_min) & (disposition_curve["price"] < price_max)],
			price_max,
		])
		supply_quantity = np.interp(grid, supply_curve["price"], supply_curve["quantity"])
		disposition_quantity = np.interp(grid, disposition_curve["price"], disposition_curve["quantity"])
		gap = supply_quantity - disposition_quantity
		roots = []
		for index, value in enumerate(gap):
			if abs(value) <= 1e-9:
				roots.append(float(grid[index]))
			if index + 1 < len(grid) and value * gap[index + 1] < 0:
				fraction = -value / (gap[index + 1] - value)
				roots.append(float(grid[index] + fraction * (grid[index + 1] - grid[index])))
		roots = np.unique(np.round(roots, 10))
		if len(roots) == 0:
			return {"price": None, "quantity": None, "supported": False, "status": "no crossing inside shared price support"}
		if len(roots) > 1:
			return {"price": None, "quantity": None, "supported": False, "status": "curves overlap across a price interval; intersection is not unique"}
		equilibrium_price = float(roots[0])
		supply_at_crossing = float(np.interp(equilibrium_price, supply_curve["price"], supply_curve["quantity"]))
		disposition_at_crossing = float(np.interp(equilibrium_price, disposition_curve["price"], disposition_curve["quantity"]))
		equilibrium_quantity = (supply_at_crossing + disposition_at_crossing) / 2
		shared_quantity_min = max(float(np.min(supply_window)), float(np.min(disposition_window)))
		shared_quantity_max = min(float(np.max(supply_window)), float(np.max(disposition_window)))
		positive = equilibrium_price > 0 and equilibrium_quantity > 0
		supported = positive and shared_quantity_min <= equilibrium_quantity <= shared_quantity_max
		status = "supported positive crossing" if supported else ("crossing outside shared observed quantity range" if positive else "nonpositive crossing")
		return {
			"price": equilibrium_price,
			"quantity": equilibrium_quantity,
			"supported": supported,
			"status": status,
		}

	weekly_estimates = [None] * len(weeks)
	for index in range(window + 1, len(weeks)):
		first = index - window
		price_window = prices[first:index]
		supply_window = observed_supply[first:index]
		disposition_window = observed_disposition[first:index]
		supply_curve = fit_curve(price_window, supply_window, increasing=True)
		disposition_curve = fit_curve(price_window, disposition_window, increasing=False)
		if supply_curve is None or disposition_curve is None:
			continue
		intersection = find_intersection(supply_curve, disposition_curve, supply_window, disposition_window)
		weekly_estimates[index] = {
			"supply_curve": supply_curve,
			"disposition_curve": disposition_curve,
			"intersection": intersection,
			"price_min": float(np.min(price_window)),
			"price_max": float(np.max(price_window)),
		}
	curve_indices = [index for index, estimate in enumerate(weekly_estimates) if estimate is not None]
	if not curve_indices:
		raise ValueError("No weekly binned supply and disposition curves could be estimated")
	supported_indices = [
		index for index in curve_indices if weekly_estimates[index]["intersection"]["supported"]
	]
	unsupported_crossings = [
		index for index in curve_indices
		if weekly_estimates[index]["intersection"]["price"] is not None
		and not weekly_estimates[index]["intersection"]["supported"]
	]
	no_crossing_indices = [
		index for index in curve_indices if weekly_estimates[index]["intersection"]["price"] is None
	]
	latest_index = curve_indices[-1]
	latest = weekly_estimates[latest_index]

	# Fix both axes across frames so changes represent the estimated schedules, not rescaling.
	quantity_values = np.r_[observed_supply, observed_disposition]
	quantity_values = quantity_values[np.isfinite(quantity_values)].tolist()
	price_values = prices.tolist()
	for index in curve_indices:
		estimate = weekly_estimates[index]
		for curve in (estimate["supply_curve"], estimate["disposition_curve"]):
			quantity_values.extend(curve["quantity"].tolist())
		if estimate["intersection"]["supported"]:
			quantity_values.append(estimate["intersection"]["quantity"])
	quantity_max = max(float(np.max(quantity_values)), 1.0)
	price_min = float(np.min(price_values))
	price_max = float(np.max(price_values))
	quantity_range = [0.0, quantity_max * 1.04]
	price_padding = max((price_max - price_min) * 0.03, 0.5)
	price_range = [price_min - price_padding, price_max + price_padding]

	frames = []
	for frame_number, index in enumerate(curve_indices):
		estimate = weekly_estimates[index]
		supply_curve = estimate["supply_curve"]
		disposition_curve = estimate["disposition_curve"]
		intersection = estimate["intersection"]
		if intersection["supported"]:
			marker_x = [intersection["quantity"]]
			marker_y = [intersection["price"]]
			marker = {"color": "black", "symbol": "circle", "size": 10}
			marker_label = "Supported crossing"
		else:
			marker_x = []
			marker_y = []
			marker = {"color": "darkorange", "symbol": "diamond", "size": 10}
			marker_label = "No supported crossing"
		title = (
			f"Prior {window}-week binned median curves · forecast week {weeks[index]}<br>"
			f"Supply: {len(supply_curve['price'])} monotone knots · "
			f"Disposition: {len(disposition_curve['price'])} monotone knots<br>"
			f"{intersection['status']}"
		)
		frames.append(go.Frame(
			name=str(frame_number),
			data=[
				go.Scatter(x=supply_curve["quantity"], y=supply_curve["price"], mode="lines+markers", name="Crude supply", line={"color": "red", "width": 3}, marker={"size": 4}),
				go.Scatter(x=disposition_curve["quantity"], y=disposition_curve["price"], mode="lines+markers", name="Crude dispositions", line={"color": "blue", "width": 3}, marker={"size": 4}),
				go.Scatter(x=marker_x, y=marker_y, mode="markers", name=marker_label, marker=marker),
				go.Scatter(x=[observed_supply[index], observed_disposition[index]], y=[prices[index], prices[index]], mode="markers", name="Held-out weekly totals", marker={"color": "gray", "size": 7, "symbol": "diamond"}),
			],
			layout=go.Layout(title={"text": title}),
		))
	animation_figure = go.Figure(data=frames[0].data, frames=frames)
	animation_figure.update_layout(
		title={"text": frames[0].layout.title.text},
		xaxis={"title": "Quantity (thousand barrels/day)", "range": quantity_range},
		yaxis={"title": "WTI price ($/barrel)", "range": price_range},
		updatemenus=[{"type": "buttons", "showactive": False, "buttons": [
			{"label": "Play", "method": "animate", "args": [None, {"mode": "immediate", "frame": {"duration": 120, "redraw": True}, "transition": {"duration": 0}, "fromcurrent": True}]},
			{"label": "Pause", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}, "transition": {"duration": 0}}]},
		]}],
		sliders=[{"steps": [
			{"method": "animate", "label": weeks[index], "args": [[str(frame_number)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]}
			for frame_number, index in enumerate(curve_indices)
		]}],
	)

	supported_prices = np.array([weekly_estimates[index]["intersection"]["price"] for index in supported_indices], dtype=float)
	supported_quantities = np.array([weekly_estimates[index]["intersection"]["quantity"] for index in supported_indices], dtype=float)
	supported_dates = [week_dates[index] for index in supported_indices]
	trend_figure, (trend_axis, diagnostic_axis) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
	if len(supported_indices) >= 2:
		dense_indices = np.arange(supported_indices[0], supported_indices[-1] + 0.25, 0.25)
		interpolator = PchipInterpolator(supported_indices, supported_prices)
		trend_values = interpolator(dense_indices)
		if smoothing_weeks:
			trend_values = gaussian_filter1d(trend_values, sigma=smoothing_weeks / 0.25, mode="nearest")
		dense_dates = [week_dates[0] + timedelta(weeks=float(value)) for value in dense_indices]
		trend_axis.plot(dense_dates, trend_values, color="tab:purple", linewidth=2, label="Smoothed supported crossings")
	if supported_indices:
		trend_axis.scatter(supported_dates, supported_prices, color="tab:purple", alpha=0.45, s=14, label="Held-out supported crossings")
	else:
		trend_axis.text(0.02, 0.95, "No supported intersections in this sample.", transform=trend_axis.transAxes, va="top", color="darkred")
	trend_axis.plot(week_dates[window + 1:], prices[window + 1:], color="black", alpha=0.45, linewidth=1, label="Actual WTI in forecast weeks")
	if supported_indices:
		diagnostic_axis.scatter(
			[week_dates[index] for index in supported_indices],
			[1] * len(supported_indices),
			color="tab:purple", alpha=0.35, s=12, label="Supported crossing",
		)
	if unsupported_crossings:
		diagnostic_axis.scatter(
			[week_dates[index] for index in unsupported_crossings],
			[0] * len(unsupported_crossings),
			color="darkorange", marker="D", alpha=0.6, s=18, label="Crossing outside quantity support",
		)
	if no_crossing_indices:
		diagnostic_axis.scatter(
			[week_dates[index] for index in no_crossing_indices],
			[-1] * len(no_crossing_indices),
			color="0.4", marker="x", alpha=0.55, s=18, label="No unique crossing in support",
		)
	diagnostic_axis.set_yticks([1, 0, -1], ["Supported", "Outside quantity support", "No unique crossing"])
	diagnostic_axis.set_ylim(-1.5, 1.5)
	trend_axis.set_ylabel("Price ($/barrel)")
	trend_axis.set_title("Binned isotonic equilibrium estimates vs. held-out WTI")
	trend_axis.legend(loc="best")
	diagnostic_axis.set_xlabel("Forecast week")
	diagnostic_axis.set_ylabel("Curve status")
	diagnostic_axis.xaxis.set_major_locator(mdates.YearLocator(2))
	diagnostic_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	for axis in (trend_axis, diagnostic_axis):
		axis.grid(True, alpha=0.25)
	if supported_indices or unsupported_crossings or no_crossing_indices:
		diagnostic_axis.legend(loc="best")
	trend_figure.tight_layout()

	actual_prices = np.array([prices[index] for index in supported_indices], dtype=float)
	last_week_prices = np.array([prices[index - 1] for index in supported_indices], dtype=float)
	comparison_figure, comparison_axis = plt.subplots(figsize=(8, 7))
	pearson_r = None
	comparison_mae = None
	comparison_rmse = None
	baseline_r = None
	baseline_mae = None
	baseline_rmse = None
	if len(actual_prices) >= 2:
		comparison_axis.scatter(actual_prices, supported_prices, alpha=0.55, s=20, color="tab:purple")
		limits = [min(float(np.min(actual_prices)), float(np.min(supported_prices))), max(float(np.max(actual_prices)), float(np.max(supported_prices)))]
		comparison_axis.plot(limits, limits, color="black", linestyle="--", linewidth=1.5, label="Equal estimate and actual (y=x)")
		error = supported_prices - actual_prices
		comparison_mae = float(np.mean(np.abs(error)))
		comparison_rmse = float(np.sqrt(np.mean(error ** 2)))
		baseline_error = last_week_prices - actual_prices
		baseline_mae = float(np.mean(np.abs(baseline_error)))
		baseline_rmse = float(np.sqrt(np.mean(baseline_error ** 2)))
		if np.ptp(actual_prices) > 0 and np.ptp(supported_prices) > 0:
			pearson_r = float(np.corrcoef(actual_prices, supported_prices)[0, 1])
			correlation_text = f"Pearson r={pearson_r:.3f}"
		else:
			correlation_text = "Pearson r undefined (constant series)"
		if np.ptp(actual_prices) > 0 and np.ptp(last_week_prices) > 0:
			baseline_r = float(np.corrcoef(actual_prices, last_week_prices)[0, 1])
			baseline_correlation_text = f"Last-week WTI r={baseline_r:.3f}"
		else:
			baseline_correlation_text = "Last-week WTI r undefined"
		note = (
			f"Held-out weeks: n={len(actual_prices)}\n{correlation_text}\n"
			f"MAE=${comparison_mae:.2f}, RMSE=${comparison_rmse:.2f}\n"
			f"Baseline: {baseline_correlation_text}\n"
			f"Baseline MAE=${baseline_mae:.2f}, RMSE=${baseline_rmse:.2f}"
		)
		comparison_axis.text(0.04, 0.96, note, transform=comparison_axis.transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"})
		comparison_axis.legend(loc="lower right")
	else:
		comparison_axis.text(0.5, 0.5, "At least two supported held-out intersections are required.", ha="center", va="center", transform=comparison_axis.transAxes)
	comparison_axis.set_xlabel("Actual WTI price ($/barrel)")
	comparison_axis.set_ylabel("Estimated equilibrium price ($/barrel)")
	comparison_axis.set_title("One-week-ahead isotonic equilibrium estimate vs. WTI")
	comparison_axis.grid(True, alpha=0.25)
	comparison_figure.tight_layout()

	balance_residual = observed_supply - observed_disposition
	finite_residuals = balance_residual[np.isfinite(balance_residual)]
	comparison_path = Path(tempfile.gettempdir()) / "plan5_equilibrium_vs_actual.png"
	animation_path = Path(tempfile.gettempdir()) / "plan5_weekly_market_equilibrium.html"
	comparison_figure.savefig(comparison_path, dpi=150, bbox_inches="tight")
	animation_figure.write_html(str(animation_path), include_plotlyjs=True, auto_open=False)
	if show_plots:
		webbrowser.open(animation_path.resolve().as_uri())
		plt.show()

	return {
		"matched_weeks": len(weeks),
		"window_weeks": window,
		"price_bins": price_bins,
		"curve_weeks_animated": len(curve_indices),
		"supported_held_out_intersections": len(supported_indices),
		"supported_crossing_coverage": len(supported_indices) / len(curve_indices) if curve_indices else 0.0,
		"unsupported_crossings": len(unsupported_crossings),
		"weeks_without_unique_crossing": len(no_crossing_indices),
		"held_out_pearson_r": pearson_r,
		"held_out_mae": comparison_mae,
		"held_out_rmse": comparison_rmse,
		"last_week_price_baseline_r": baseline_r,
		"last_week_price_baseline_mae": baseline_mae,
		"last_week_price_baseline_rmse": baseline_rmse,
		"latest_curve_week": weeks[latest_index],
		"latest_supported_forecast_week": weeks[supported_indices[-1]] if supported_indices else None,
		"latest_supported_equilibrium_price": float(supported_prices[-1]) if supported_indices else None,
		"latest_balance_residual_kbpd": float(finite_residuals[-1]) if len(finite_residuals) else None,
		"comparison_plot": str(comparison_path),
		"animation_html": str(animation_path),
		"method_note": "Aggregate weekly supply and dispositions are summarized by equal-count price-bin medians. Weighted pool-adjacent-violators estimates nondecreasing supply and nonincreasing dispositions, followed by piecewise-linear interpolation. Each forecast week uses only prior observations. Crossings are reported only within common observed price and quantity support. This is descriptive and does not identify causal curves because price is jointly determined with quantities.",
		"latest_supply_curve": latest["supply_curve"],
		"latest_disposition_curve": latest["disposition_curve"],
	}
