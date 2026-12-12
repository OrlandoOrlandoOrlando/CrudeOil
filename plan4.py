#!.venv/bin/python -i


def plot_weekly_market_equilibrium(start="2000-01-01", end="2026-12-31", window=260, show_plots=True, smoothing_weeks=12):
	"""Estimate descriptive crude balance schedules with rolling, out-of-sample windows."""
	import numpy as np
	import matplotlib.pyplot as plt
	import matplotlib.dates as mdates
	import plotly.graph_objects as go
	import requests
	import tempfile
	import webbrowser
	from datetime import datetime, timedelta
	from pathlib import Path
	from scipy import stats
	from scipy.interpolate import PchipInterpolator
	from scipy.ndimage import gaussian_filter1d
	import main

	if window < 3:
		raise ValueError("The rolling window must contain at least three weeks")
	if smoothing_weeks < 0:
		raise ValueError("The smoothing window cannot be negative")

	# Fetch a numeric EIA series and map its period to the Monday of its ISO week.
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

	# These source series are crude quantities in thousand barrels/day, except stocks (thousand barrels).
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
	prices = np.array([wti[week] for week in weeks])
	production_values = np.array([production[week] for week in weeks])
	import_values = np.array([imports[week] for week in weeks])
	refinery_values = np.array([refinery_inputs[week] for week in weeks])
	export_values = np.array([exports[week] for week in weeks])
	stock_levels = np.array([stocks[week] for week in weeks])
	stock_change = np.full(len(weeks), np.nan)
	for index in range(1, len(weeks)):
		elapsed_days = (week_dates[index] - week_dates[index - 1]).days
		if elapsed_days > 0:
			# Convert the stock-level difference to an average daily rate for that observation interval.
			stock_change[index] = (stock_levels[index] - stock_levels[index - 1]) / elapsed_days
	observed_supply = production_values + import_values
	observed_disposition = refinery_values + export_values + stock_change
	
	# Fit aggregate quantities directly with Huber loss. This reduces the influence of
	# unusual weeks without imposing economically expected slope signs.
	def fit_total_quantity(price_window, quantity_window):
		from scipy.optimize import least_squares

		if not np.isfinite(price_window).all() or not np.isfinite(quantity_window).all() or np.ptp(price_window) <= 1e-10:
			return None
		price_center = float(np.mean(price_window))
		price_scale = float(np.std(price_window))
		if price_scale <= 1e-10:
			return None
		x = (price_window - price_center) / price_scale
		y_center = float(np.median(quantity_window))
		y_scale = max(float(np.median(np.abs(quantity_window - y_center))) * 1.4826, 1.0)
		result = least_squares(
			lambda parameters: (parameters[0] + parameters[1] * x - quantity_window) / y_scale,
			x0=np.array([float(np.mean(quantity_window)), 0.0]),
			loss="huber",
			f_scale=1.345,
			max_nfev=100,
		)
		slope = float(result.x[1] / price_scale)
		intercept = float(result.x[0] - slope * price_center)
		return slope, intercept

	# Fit the two observed aggregate totals. Neither line is shifted or forced to have
	# an expected direction.
	def fit_window(price_window, term_windows):
		supply_quantity = term_windows["production"] + term_windows["imports"]
		disposition_quantity = term_windows["refinery_inputs"] + term_windows["exports"] + term_windows["stock_change"]
		supply_fit = fit_total_quantity(price_window, supply_quantity)
		disposition_fit = fit_total_quantity(price_window, disposition_quantity)
		if supply_fit is None or disposition_fit is None:
			return None
		supply_slope, supply_intercept = supply_fit
		disposition_slope, disposition_intercept = disposition_fit
		denominator = supply_slope - disposition_slope
		if abs(denominator) <= 1e-12:
			equilibrium_price = None
			equilibrium_quantity = None
			status = "no unique intersection: fitted slopes are parallel"
			positive = False
			supported = False
		else:
			equilibrium_price = (disposition_intercept - supply_intercept) / denominator
			equilibrium_quantity = supply_slope * equilibrium_price + supply_intercept
			if not np.isfinite(equilibrium_price + equilibrium_quantity):
				return None
			positive = equilibrium_price > 0 and equilibrium_quantity > 0
			shared_quantity_min = max(float(np.min(supply_quantity)), float(np.min(disposition_quantity)))
			shared_quantity_max = min(float(np.max(supply_quantity)), float(np.max(disposition_quantity)))
			correct_directions = supply_slope > 0 and disposition_slope < 0
			supported = (
				positive and correct_directions
				and price_window.min() <= equilibrium_price <= price_window.max()
				and shared_quantity_min <= equilibrium_quantity <= shared_quantity_max
			)
			if supported:
				status = "positive intersection with expected slope signs inside prior-window data support"
			elif not correct_directions:
				status = "intersection not interpreted: fitted slopes lack expected supply/disposition directions"
			elif positive:
				status = "positive intersection outside prior-window price or quantity support"
			else:
				status = "nonpositive mathematical intersection"
		return {
			"supply_slope_raw": supply_slope, "supply_intercept_raw": supply_intercept,
			"disposition_slope_raw": disposition_slope, "disposition_intercept_raw": disposition_intercept,
			"supply_slope": supply_slope, "supply_intercept": supply_intercept,
			"disposition_slope": disposition_slope, "disposition_intercept": disposition_intercept,
			"price_min": float(np.min(price_window)), "price_max": float(np.max(price_window)),
			"equilibrium_price": equilibrium_price, "equilibrium_quantity": equilibrium_quantity,
			"status": status, "positive": positive, "supported": supported,
		}

	# Fit each target week using only the preceding rolling window.
	weekly_estimates = [None] * len(weeks)
	for index in range(window, len(weeks)):
		first = index - window
		term_windows = {
			"production": production_values[first:index],
			"imports": import_values[first:index],
			"refinery_inputs": refinery_values[first:index],
			"exports": export_values[first:index],
			"stock_change": stock_change[first:index],
		}
		weekly_estimates[index] = fit_window(prices[first:index], term_windows)
	curve_indices = [index for index, estimate in enumerate(weekly_estimates) if estimate is not None]
	if not curve_indices:
		raise ValueError("No weekly component fits could be estimated")
	positive_indices = [index for index in curve_indices if weekly_estimates[index]["positive"]]
	supported_indices = [index for index in positive_indices if weekly_estimates[index]["supported"]]
	correct_direction_indices = [
		index for index in curve_indices
		if weekly_estimates[index]["supply_slope"] > 0 and weekly_estimates[index]["disposition_slope"] < 0
	]
	extrapolated_indices = [
		index for index in positive_indices
		if index in correct_direction_indices and not weekly_estimates[index]["supported"]
	]
	wrong_direction_indices = [index for index in positive_indices if index not in correct_direction_indices]
	latest_index = curve_indices[-1]
	latest = weekly_estimates[latest_index]

	# Use consistent price limits for every week's line segment, avoiding animation-scale jumps.
	price_axis_values = prices.tolist()
	quantity_axis_values = np.r_[observed_supply, observed_disposition]
	quantity_axis_values = quantity_axis_values[np.isfinite(quantity_axis_values)].tolist()
	for index in curve_indices:
		estimate = weekly_estimates[index]
		local_prices = [estimate["price_min"], estimate["price_max"]]
		for slope, intercept in (
			(estimate["supply_slope"], estimate["supply_intercept"]),
			(estimate["disposition_slope"], estimate["disposition_intercept"]),
			(estimate["supply_slope_raw"], estimate["supply_intercept_raw"]),
			(estimate["disposition_slope_raw"], estimate["disposition_intercept_raw"]),
		):
			quantity_axis_values.extend(slope * price + intercept for price in local_prices)
		if estimate["supported"]:
			quantity_axis_values.append(estimate["equilibrium_quantity"])
	quantity_max = max(float(np.max(quantity_axis_values)), 1.0)
	price_min, price_max = float(np.min(price_axis_values)), float(np.max(price_axis_values))
	quantity_padding = max(quantity_max * 0.04, 1.0)
	price_padding = max((price_max - price_min) * 0.04, 0.5)
	quantity_range = [0.0, quantity_max + quantity_padding]
	price_range = [price_min - price_padding, price_max + price_padding]

	# Construct animated schedules in the requested quantity-horizontal, price-vertical coordinates.
	frames = []
	for frame_number, index in enumerate(curve_indices):
		estimate = weekly_estimates[index]
		line_prices = [estimate["price_min"], estimate["price_max"]]
		supply_line = [estimate["supply_slope"] * price + estimate["supply_intercept"] for price in line_prices]
		disposition_line = [estimate["disposition_slope"] * price + estimate["disposition_intercept"] for price in line_prices]
		raw_supply_line = [estimate["supply_slope_raw"] * price + estimate["supply_intercept_raw"] for price in line_prices]
		raw_disposition_line = [estimate["disposition_slope_raw"] * price + estimate["disposition_intercept_raw"] for price in line_prices]
		supply_equation = f"Q={estimate['supply_slope']:.4g}P+{estimate['supply_intercept']:.4g}"
		disposition_equation = f"Q={estimate['disposition_slope']:.4g}P+{estimate['disposition_intercept']:.4g}"
		raw_note = f"raw slopes: supply {estimate['supply_slope_raw']:.4g}, disposition {estimate['disposition_slope_raw']:.4g}"
		if estimate["equilibrium_price"] is None:
			intersection_x, intersection_y = [], []
			marker = {"color": "gray", "symbol": "x", "size": 10}
			intersection_name = "No unique intersection"
		else:
			intersection_x = [estimate["equilibrium_quantity"]]
			intersection_y = [estimate["equilibrium_price"]]
			marker_color = "black" if estimate["supported"] else "darkorange"
			marker_symbol = "circle" if estimate["supported"] else ("diamond-open" if estimate["positive"] else "x")
			marker = {"color": marker_color, "symbol": marker_symbol, "size": 10}
			intersection_name = "Supported positive intersection" if estimate["supported"] else ("Positive extrapolation" if estimate["positive"] and estimate["supply_slope"] > 0 and estimate["disposition_slope"] < 0 else ("Positive intersection with unexpected slopes" if estimate["positive"] else "Nonpositive intersection"))
		observed_supply_week = observed_supply[index]
		observed_disposition_week = observed_disposition[index]
		intersection_visible = (
			estimate["equilibrium_price"] is not None
			and quantity_range[0] <= estimate["equilibrium_quantity"] <= quantity_range[1]
			and price_range[0] <= estimate["equilibrium_price"] <= price_range[1]
		)
		frame_title = (
			f"Prior {window}-week descriptive fit · forecast week {weeks[index]}<br>"
			f"Supply {supply_equation} &nbsp; | &nbsp; Disposition {disposition_equation}<br>"
			f"{raw_note} · {estimate['status']}"
		)
		frames.append(go.Frame(
			name=str(frame_number),
			data=[
				go.Scatter(x=supply_line, y=line_prices, mode="lines", name="Observed-history supply fit", line={"color": "red", "width": 3}),
				go.Scatter(x=disposition_line, y=line_prices, mode="lines", name="Observed-history disposition fit", line={"color": "blue", "width": 3}),
							go.Scatter(x=intersection_x if intersection_visible else [], y=intersection_y if intersection_visible else [], mode="markers", name=intersection_name, marker=marker),
				go.Scatter(x=[observed_supply_week, observed_disposition_week], y=[prices[index], prices[index]], mode="markers", name="Observed weekly totals", marker={"color": "gray", "size": 7, "symbol": "diamond"}),
			],
			layout=go.Layout(title={"text": frame_title}),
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

	# Smooth only intersections inside observed price and quantity support.
	supported_prices = np.array([weekly_estimates[index]["equilibrium_price"] for index in supported_indices])
	supported_dates = [week_dates[index] for index in supported_indices]
	nonpositive_indices = [
		index for index in curve_indices
		if weekly_estimates[index]["equilibrium_price"] is not None and not weekly_estimates[index]["positive"]
	]
	trend_figure, (trend_axis, diagnostic_axis) = plt.subplots(
		2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]},
	)
	if len(supported_indices) >= 2:
		dense_step = 0.25
		dense_indices = np.arange(supported_indices[0], supported_indices[-1] + dense_step / 2, dense_step)
		interpolator = PchipInterpolator(supported_indices, supported_prices)
		interpolated_prices = interpolator(dense_indices)
		if smoothing_weeks:
			interpolated_prices = gaussian_filter1d(interpolated_prices, sigma=smoothing_weeks / dense_step, mode="nearest")
		dense_dates = [week_dates[0] + timedelta(weeks=float(index)) for index in dense_indices]
		trend_axis.plot(dense_dates, interpolated_prices, color="tab:purple", linewidth=2, label="Interpolated and smoothed supported intersections")
	if supported_indices:
		trend_axis.scatter(supported_dates, supported_prices, color="tab:purple", alpha=0.45, s=14, label="Supported positive intersections")
		# A simple expanding, one-step error band uses only earlier forecast errors.
		forecast_errors = np.array([weekly_estimates[index]["equilibrium_price"] - prices[index] for index in supported_indices])
		band_widths = []
		for forecast_number in range(len(supported_indices)):
			prior_errors = forecast_errors[max(0, forecast_number - 52):forecast_number]
			band_widths.append(1.645 * float(np.sqrt(np.mean(prior_errors ** 2))) if len(prior_errors) >= 4 else np.nan)
		band_widths = np.array(band_widths)
		band_lower = supported_prices - band_widths
		band_upper = supported_prices + band_widths
		trend_axis.fill_between(supported_dates, band_lower, band_upper, color="tab:purple", alpha=0.14, label="Approx. 90% historical-error band")
	else:
		trend_axis.text(0.02, 0.96, "No supported intersection found: crossings fail the slope or observed-range checks.", transform=trend_axis.transAxes, va="top", color="darkred")
	trend_axis.plot(week_dates[window:], prices[window:], color="black", alpha=0.45, linewidth=1, label="Observed WTI in forecast weeks")
	if extrapolated_indices:
		diagnostic_axis.scatter(
			[week_dates[index] for index in extrapolated_indices],
			[weekly_estimates[index]["equilibrium_price"] for index in extrapolated_indices],
			color="darkorange", marker="D", alpha=0.55, s=18, label="Positive intersections outside fit support",
		)
	if wrong_direction_indices:
		diagnostic_axis.scatter(
			[week_dates[index] for index in wrong_direction_indices],
			[weekly_estimates[index]["equilibrium_price"] for index in wrong_direction_indices],
			color="gray", marker="x", alpha=0.5, s=16, label="Positive crossing with unexpected slope signs",
		)
	if nonpositive_indices:
		diagnostic_axis.scatter(
			[week_dates[index] for index in nonpositive_indices],
			[weekly_estimates[index]["equilibrium_price"] for index in nonpositive_indices],
			color="darkorange", marker="x", s=18, label="Nonpositive mathematical intersections",
		)
	if not extrapolated_indices and not nonpositive_indices and not wrong_direction_indices:
		diagnostic_axis.text(0.02, 0.9, "No positive extrapolations or nonpositive intersections", transform=diagnostic_axis.transAxes, va="top")
	if supported_indices:
		latest_positive_index = supported_indices[-1]
		trend_axis.scatter([week_dates[latest_positive_index]], [weekly_estimates[latest_positive_index]["equilibrium_price"]], color="black", zorder=3, label="Latest supported estimate")
	trend_axis.set_ylabel("Price ($/barrel)")
	trend_axis.set_title("One-week-ahead descriptive equilibrium estimates vs. WTI")
	trend_axis.legend(loc="best")
	diagnostic_axis.set_xlabel("Week")
	diagnostic_axis.set_ylabel("Unsupported crossing price\n($/barrel, symlog)")
	diagnostic_axis.set_yscale("symlog", linthresh=100)
	diagnostic_axis.xaxis.set_major_locator(mdates.YearLocator(2))
	diagnostic_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	for axis in (trend_axis, diagnostic_axis):
		axis.grid(True, alpha=0.25)
	if extrapolated_indices or nonpositive_indices:
		diagnostic_axis.legend(loc="best")
	trend_figure.tight_layout()

	# Track direction diagnostics and compare the omitted balance residual.
	supply_shape_adjustments = sum(weekly_estimates[index]["supply_slope_raw"] < 0 for index in curve_indices)
	disposition_shape_adjustments = sum(weekly_estimates[index]["disposition_slope_raw"] > 0 for index in curve_indices)
	balance_residual = observed_supply - observed_disposition
	finite_mask = np.isfinite(balance_residual)
	latest_finite_residual = float(balance_residual[np.where(finite_mask)[0][-1]])
	supported_errors = np.array([weekly_estimates[index]["equilibrium_price"] - prices[index] for index in supported_indices])
	baseline_errors = np.array([prices[index - 1] - prices[index] for index in supported_indices if index > 0])
	model_mae = float(np.mean(np.abs(supported_errors))) if len(supported_errors) else None
	model_rmse = float(np.sqrt(np.mean(supported_errors ** 2))) if len(supported_errors) else None
	baseline_mae = float(np.mean(np.abs(baseline_errors))) if len(baseline_errors) else None
	baseline_rmse = float(np.sqrt(np.mean(baseline_errors ** 2))) if len(baseline_errors) else None
	positive_count = len(supported_indices)
	nonpositive_count = len(nonpositive_indices)
	positive_extrapolation_count = len(extrapolated_indices)
	no_unique_count = sum(weekly_estimates[index]["equilibrium_price"] is None for index in curve_indices)
	animation_path = Path(tempfile.gettempdir()) / "plan4_weekly_market_equilibrium.html"
	animation_figure.write_html(str(animation_path), include_plotlyjs=True, auto_open=False)
	if show_plots:
		webbrowser.open(animation_path.resolve().as_uri())
		plt.show()

	return {
		"matched_weeks": len(weeks),
		"window_weeks": window,
		"curve_weeks_animated": len(curve_indices),
		"supported_positive_intersections": positive_count,
		"positive_but_extrapolated_intersections": positive_extrapolation_count,
		"positive_intersections_with_wrong_slope_signs": len(wrong_direction_indices),
		"nonpositive_intersections": nonpositive_count,
		"weeks_without_unique_intersection": no_unique_count,
		"supply_wrong_direction_fits": int(supply_shape_adjustments),
		"disposition_wrong_direction_fits": int(disposition_shape_adjustments),
		"one_week_ahead_scored_weeks": len(supported_indices),
		"one_week_ahead_model_mae": model_mae,
		"one_week_ahead_model_rmse": model_rmse,
		"last_week_price_baseline_mae": baseline_mae,
		"last_week_price_baseline_rmse": baseline_rmse,
		"latest_curve_week": weeks[latest_index],
		"latest_supported_equilibrium_week": weeks[supported_indices[-1]] if supported_indices else None,
		"latest_supported_equilibrium_price": float(weekly_estimates[supported_indices[-1]]["equilibrium_price"]) if supported_indices else None,
		"latest_balance_residual_kbpd": latest_finite_residual,
		"animation_html": str(animation_path),
		"smoothing_weeks": smoothing_weeks,
		"method_note": "Robust Huber regressions fit total supply and total dispositions against price using only the preceding rolling window; the forecast week is held out. No slope signs or intercepts are forced. Intersections count as supported only when positive, in-range, and with supply-up/dispositions-down slopes. Fits are descriptive, not causal structural curves. The crude balance adjustment is omitted from the allowed series and appears in the balance residual.",
		"latest_raw_aggregate_supply_fit": (latest["supply_slope_raw"], latest["supply_intercept_raw"]),
		"latest_supply_fit": (latest["supply_slope"], latest["supply_intercept"]),
		"latest_raw_aggregate_disposition_fit": (latest["disposition_slope_raw"], latest["disposition_intercept_raw"]),
		"latest_disposition_fit": (latest["disposition_slope"], latest["disposition_intercept"]),
	}
