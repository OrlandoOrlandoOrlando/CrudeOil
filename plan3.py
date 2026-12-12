#!.venv/bin/python -i


def plot_weekly_market_equilibrium(start="2000-01-01", end="2026-12-31", window=260, show_plots=True, smoothing_weeks=12):
	"""Fit additive crude supply/disposition schedules over rolling weekly windows."""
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
	
	# Robustly fit each aggregate quantity on price. Huber loss limits the influence
	# of unusual weeks; slope bounds encode the assumed curve directions without
	# shifting the fitted intercepts.
	def fit_total(price_window, quantity_window, direction):
		from scipy.optimize import least_squares

		if not np.isfinite(price_window).all() or not np.isfinite(quantity_window).all() or np.ptp(price_window) <= 1e-10:
			return None
		price_center = float(np.mean(price_window))
		price_scale = float(np.std(price_window))
		if price_scale <= 1e-10:
			return None
		x = (price_window - price_center) / price_scale
		quantity_center = float(np.median(quantity_window))
		quantity_scale = max(float(np.median(np.abs(quantity_window - quantity_center))) * 1.4826, 1.0)
		ols_fit = stats.linregress(price_window, quantity_window)
		initial_slope = float(ols_fit.slope * price_scale)
		if direction == "supply":
			bounds = ([-np.inf, 0.0], [np.inf, np.inf])
		else:
			bounds = ([-np.inf, -np.inf], [np.inf, 0.0])
		initial_slope = max(initial_slope, 0.0) if direction == "supply" else min(initial_slope, 0.0)
		fit = least_squares(
			lambda parameters: (parameters[0] + parameters[1] * x - quantity_window) / quantity_scale,
			x0=np.array([float(np.mean(quantity_window)), initial_slope]),
			bounds=bounds,
			loss="huber",
			f_scale=1.345,
			max_nfev=100,
		)
		raw = (float(ols_fit.slope), float(ols_fit.intercept))
		slope = float(fit.x[1] / price_scale)
		intercept = float(fit.x[0] - slope * price_center)
		return raw, (slope, intercept)

	# Aggregate physical terms first, then estimate the two descriptive schedules.
	def fit_window(price_window, term_windows):
		supply_quantity = term_windows["production"] + term_windows["imports"]
		disposition_quantity = term_windows["refinery_inputs"] + term_windows["exports"] + term_windows["stock_change"]
		supply_fit = fit_total(price_window, supply_quantity, "supply")
		disposition_fit = fit_total(price_window, disposition_quantity, "disposition")
		if supply_fit is None or disposition_fit is None:
			return None
		supply_raw, supply_constrained = supply_fit
		disposition_raw, disposition_constrained = disposition_fit
		supply_slope_raw, supply_intercept_raw = supply_raw
		disposition_slope_raw, disposition_intercept_raw = disposition_raw
		supply_slope, supply_intercept = supply_constrained
		disposition_slope, disposition_intercept = disposition_constrained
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
			supported = (
				positive
				and price_window.min() <= equilibrium_price <= price_window.max()
				and shared_quantity_min <= equilibrium_quantity <= shared_quantity_max
			)
			if supported:
				status = "positive intersection inside prior-window price and quantity support"
			elif positive:
				status = "positive mathematical intersection outside prior-window support"
			else:
				status = "nonpositive mathematical intersection"
		return {
			"component_fits": {"supply": supply_constrained, "disposition": disposition_constrained},
			"supply_slope_raw": supply_slope_raw,
			"supply_intercept_raw": supply_intercept_raw,
			"disposition_slope_raw": disposition_slope_raw,
			"disposition_intercept_raw": disposition_intercept_raw,
			"supply_slope": supply_slope,
			"supply_intercept": supply_intercept,
			"disposition_slope": disposition_slope,
			"disposition_intercept": disposition_intercept,
			"supply_quantity_window_mean": float(np.mean(supply_quantity)),
			"disposition_quantity_window_mean": float(np.mean(disposition_quantity)),
			"price_min": float(np.min(price_window)),
			"price_max": float(np.max(price_window)),
			"equilibrium_price": equilibrium_price,
			"equilibrium_quantity": equilibrium_quantity,
			"status": status,
			"positive": positive,
			"supported": supported,
		}

	# Each forecast week's curves use only earlier observations; the target week is held out.
	weekly_estimates = [None] * len(weeks)
	for index in range(window, len(weeks)):
		first = max(1, index - window)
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
	extrapolated_indices = [index for index in positive_indices if not weekly_estimates[index]["supported"]]
	finite_intersections = [
		weekly_estimates[index] for index in curve_indices
		if weekly_estimates[index]["equilibrium_price"] is not None
	]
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
		window_start = index - window + 1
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
			intersection_name = "Supported positive equilibrium" if estimate["supported"] else ("Positive extrapolation" if estimate["positive"] else "Nonpositive intersection")
		observed_supply_week = observed_supply[index]
		observed_disposition_week = observed_disposition[index]
		intersection_visible = (
			estimate["equilibrium_price"] is not None
			and quantity_range[0] <= estimate["equilibrium_quantity"] <= quantity_range[1]
			and price_range[0] <= estimate["equilibrium_price"] <= price_range[1]
		)
		frame_title = (
			f"Rolling {window}-week crude schedules · {weeks[index]}<br>"
			f"Supply {supply_equation} &nbsp; | &nbsp; Disposition {disposition_equation}<br>"
			f"{raw_note} · {estimate['status']}"
		)
		frames.append(go.Frame(
			name=str(frame_number),
			data=[
				go.Scatter(x=supply_line, y=line_prices, mode="lines", name="Constrained crude supply", line={"color": "red", "width": 3}),
				go.Scatter(x=disposition_line, y=line_prices, mode="lines", name="Constrained crude dispositions", line={"color": "blue", "width": 3}),
				go.Scatter(x=raw_supply_line, y=line_prices, mode="lines", name="Unconstrained supply fit", line={"color": "darkred", "width": 1, "dash": "dash"}, opacity=0.55),
				go.Scatter(x=raw_disposition_line, y=line_prices, mode="lines", name="Unconstrained disposition fit", line={"color": "darkblue", "width": 1, "dash": "dash"}, opacity=0.55),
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
		trend_axis.plot(dense_dates, interpolated_prices, color="tab:purple", linewidth=2, label="PCHIP interpolation + Gaussian smoothing")
	trend_axis.scatter(supported_dates, supported_prices, color="tab:purple", alpha=0.45, s=14, label="Supported positive intersections")
	if extrapolated_indices:
		diagnostic_axis.scatter(
			[week_dates[index] for index in extrapolated_indices],
			[weekly_estimates[index]["equilibrium_price"] for index in extrapolated_indices],
			color="darkorange", marker="D", alpha=0.55, s=18, label="Positive intersections outside fit support",
		)
	if nonpositive_indices:
		diagnostic_axis.scatter(
			[week_dates[index] for index in nonpositive_indices],
			[weekly_estimates[index]["equilibrium_price"] for index in nonpositive_indices],
			color="darkorange", marker="x", s=18, label="Nonpositive mathematical intersections",
		)
	if not extrapolated_indices and not nonpositive_indices:
		diagnostic_axis.text(0.02, 0.9, "No positive extrapolations or nonpositive intersections", transform=diagnostic_axis.transAxes, va="top")
	if supported_indices:
		latest_positive_index = supported_indices[-1]
		trend_axis.scatter([week_dates[latest_positive_index]], [weekly_estimates[latest_positive_index]["equilibrium_price"]], color="black", zorder=3, label="Latest positive equilibrium")
	trend_axis.set_ylabel("Equilibrium price ($/barrel)")
	trend_axis.set_title("Supported crude disposition equilibria; raw weekly fits remain visible")
	trend_axis.legend(loc="best")
	diagnostic_axis.set_xlabel("Week")
	diagnostic_axis.set_ylabel("Unsupported P\n($/barrel)")
	diagnostic_axis.xaxis.set_major_locator(mdates.YearLocator(2))
	diagnostic_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	for axis in (trend_axis, diagnostic_axis):
		axis.grid(True, alpha=0.25)
	if extrapolated_indices or nonpositive_indices:
		diagnostic_axis.legend(loc="best")
	trend_figure.tight_layout()

	# Compare each prior-window equilibrium estimate with WTI in the held-out forecast week.
	comparison_actual = np.array([prices[index] for index in supported_indices], dtype=float)
	comparison_equilibrium = supported_prices.astype(float)
	comparison_mask = np.isfinite(comparison_actual) & np.isfinite(comparison_equilibrium)
	comparison_actual = comparison_actual[comparison_mask]
	comparison_equilibrium = comparison_equilibrium[comparison_mask]
	comparison_figure, comparison_axis = plt.subplots(figsize=(8, 7))
	pearson_r = None
	comparison_mae = None
	comparison_rmse = None
	if len(comparison_actual) >= 2:
		comparison_axis.scatter(comparison_actual, comparison_equilibrium, alpha=0.55, s=20, color="tab:purple")
		limits = [
			min(float(np.min(comparison_actual)), float(np.min(comparison_equilibrium))),
			max(float(np.max(comparison_actual)), float(np.max(comparison_equilibrium))),
		]
		comparison_axis.plot(limits, limits, color="black", linestyle="--", linewidth=1.5, label="Equal estimate and actual (y=x)")
		comparison_fit = stats.linregress(comparison_actual, comparison_equilibrium)
		comparison_axis.plot(
			limits,
			[comparison_fit.slope * value + comparison_fit.intercept for value in limits],
			color="tab:orange",
			linewidth=2,
			label="Linear fit",
		)
		if np.ptp(comparison_actual) > 0 and np.ptp(comparison_equilibrium) > 0:
			correlation = stats.pearsonr(comparison_actual, comparison_equilibrium)
			pearson_r = float(correlation.statistic)
		comparison_errors = comparison_equilibrium - comparison_actual
		comparison_mae = float(np.mean(np.abs(comparison_errors)))
		comparison_rmse = float(np.sqrt(np.mean(comparison_errors ** 2)))
		correlation_note = f"Same weeks: n={len(comparison_actual)}"
		if pearson_r is not None:
			correlation_note += f"\nPearson r={pearson_r:.3f}"
		correlation_note += f"\nMAE=${comparison_mae:.2f}, RMSE=${comparison_rmse:.2f} per barrel"
		correlation_note += "\nSame-week out-of-sample comparison; fit uses only earlier weeks."
		comparison_axis.text(0.04, 0.96, correlation_note, transform=comparison_axis.transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"})
		comparison_axis.legend(loc="lower right")
	else:
		comparison_axis.text(0.5, 0.5, "At least two supported same-week pairs are required.", ha="center", va="center", transform=comparison_axis.transAxes)
	comparison_axis.set_xlabel("Observed WTI price ($/barrel)")
	comparison_axis.set_ylabel("Estimated equilibrium price ($/barrel)")
	comparison_axis.set_title("One-week-ahead equilibrium estimate vs. actual WTI")
	comparison_axis.grid(True, alpha=0.25)
	comparison_figure.tight_layout()
	comparison_path = Path(tempfile.gettempdir()) / "plan3_equilibrium_vs_actual.png"
	comparison_figure.savefig(comparison_path, dpi=150, bbox_inches="tight")

	# Track how often expected curve directions had to be imposed and compare the omitted balance residual.
	supply_shape_adjustments = sum(weekly_estimates[index]["supply_slope_raw"] < 0 for index in curve_indices)
	disposition_shape_adjustments = sum(weekly_estimates[index]["disposition_slope_raw"] > 0 for index in curve_indices)
	balance_residual = observed_supply - observed_disposition
	finite_mask = np.isfinite(balance_residual)
	latest_finite_residual = float(balance_residual[np.where(finite_mask)[0][-1]])
	positive_count = len(supported_indices)
	nonpositive_count = len(nonpositive_indices)
	positive_extrapolation_count = len(extrapolated_indices)
	no_unique_count = sum(weekly_estimates[index]["equilibrium_price"] is None for index in curve_indices)
	animation_path = Path(tempfile.gettempdir()) / "plan3_weekly_market_equilibrium.html"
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
		"nonpositive_intersections": nonpositive_count,
		"weeks_without_unique_intersection": no_unique_count,
		"supply_slope_shape_constraints_applied": int(supply_shape_adjustments),
		"disposition_slope_shape_constraints_applied": int(disposition_shape_adjustments),
		"latest_curve_week": weeks[latest_index],
		"latest_supported_equilibrium_week": weeks[supported_indices[-1]] if supported_indices else None,
		"latest_supported_equilibrium_price": float(weekly_estimates[supported_indices[-1]]["equilibrium_price"]) if supported_indices else None,
		"latest_balance_residual_kbpd": latest_finite_residual,
		"animation_html": str(animation_path),
		"same_week_comparison_n": len(comparison_actual),
		"same_week_pearson_r": pearson_r,
		"same_week_mae": comparison_mae,
		"same_week_rmse": comparison_rmse,
		"same_week_comparison_plot": str(comparison_path),
		"same_week_comparison_note": "Each supported equilibrium estimate is fit using only the preceding weeks and compared with WTI for its forecast week. This is out-of-sample descriptive association, not causal evidence.",
		"smoothing_weeks": smoothing_weeks,
		"method_note": "Aggregate crude supply and disposition are fit directly with robust Huber regressions using only the preceding rolling window; the target week is held out. Expected slope directions are imposed as explicit bounds, but intercepts are fit from the data and intersections are not forced positive. The estimates are descriptive, not identified causal curves. The crude balance adjustment is omitted from the allowed series and appears in the balance residual.",
		"latest_component_fits": latest["component_fits"],
		"latest_raw_aggregate_supply_fit": (latest["supply_slope_raw"], latest["supply_intercept_raw"]),
		"latest_constrained_supply_fit": (latest["supply_slope"], latest["supply_intercept"]),
		"latest_raw_aggregate_disposition_fit": (latest["disposition_slope_raw"], latest["disposition_intercept_raw"]),
		"latest_constrained_disposition_fit": (latest["disposition_slope"], latest["disposition_intercept"]),
	}
