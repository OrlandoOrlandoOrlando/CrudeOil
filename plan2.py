#!.venv/bin/python -i


def plot_weekly_market_equilibrium(start="2000-01-01", end="2026-12-31", window=260, show_plots=True, smoothing_weeks=12):
	"""Fit expanding-history crude curves and plot their weekly market equilibria."""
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
	from scipy import stats
	import main

	if window < 3:
		raise ValueError("The rolling window must contain at least three weeks")
	if smoothing_weeks < 0:
		raise ValueError("The smoothing window cannot be negative")

	# Fetch one EIA series and normalize each reported period to its ISO-week Monday.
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
			period = datetime.strptime(row["period"], "%Y-%m-%d").date()
			iso_year, iso_week, _ = period.isocalendar()
			week = datetime.fromisocalendar(iso_year, iso_week, 1).date().isoformat()
			values.setdefault(week, []).append(float(value))
		return {week: float(np.mean(observations)) for week, observations in values.items()}

	# Read crude production, imports, refinery inputs, exports, stocks, and daily WTI.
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

	# EIA quantity series use thousand barrels/day; inventory changes are converted to the same daily rate.
	prices = np.array([wti[week] for week in weeks])
	production_values = np.array([production[week] for week in weeks])
	import_values = np.array([imports[week] for week in weeks])
	refinery_values = np.array([refinery_inputs[week] for week in weeks])
	export_values = np.array([exports[week] for week in weeks])
	stock_levels = np.array([stocks[week] for week in weeks])
	stock_change = np.r_[np.nan, np.diff(stock_levels) / 7]
	week_dates = [datetime.strptime(week, "%Y-%m-%d") for week in weeks]

	# Regress each term as quantity = slope * price + intercept in the trailing window.
	def linear_fit(price_window, quantity_window):
		if not np.isfinite(quantity_window).all() or np.ptp(price_window) <= 1e-10:
			return None
		fit = stats.linregress(price_window, quantity_window)
		return float(fit.slope), float(fit.intercept)

	# Average the component coefficients, invert each averaged curve, then apply the requested shifts.
	def estimate_window(price_window, production_window, import_window, refinery_window, export_window, stock_window):
		component_fits = [
			linear_fit(price_window, production_window),
			linear_fit(price_window, import_window),
			linear_fit(price_window, refinery_window),
			linear_fit(price_window, export_window),
			linear_fit(price_window, stock_window),
		]
		if any(fit is None for fit in component_fits):
			return None
		production_fit, import_fit, refinery_fit, export_fit, stock_fit = component_fits
		raw_supply_slope = (production_fit[0] + import_fit[0]) / 2
		# Keep the expected upward supply direction while averaging the component slope magnitudes.
		supply_slope = (abs(production_fit[0]) + abs(import_fit[0])) / 2
		supply_intercept = (production_fit[1] + import_fit[1]) / 2
		raw_disposition_slope = (refinery_fit[0] + export_fit[0] + stock_fit[0]) / 3
		# Demand/disposition is constrained to slope downward as requested.
		disposition_slope = -(abs(refinery_fit[0]) + abs(export_fit[0]) + abs(stock_fit[0])) / 3
		disposition_intercept = (refinery_fit[1] + export_fit[1] + stock_fit[1]) / 3
		if supply_slope <= 1e-10 or disposition_slope >= -1e-10:
			return None
		# Convert Q(P) fits to P(Q); their unshifted price intercepts are -b/m.
		supply_price_intercept = -supply_intercept / supply_slope
		disposition_price_intercept = -disposition_intercept / disposition_slope
		raw_demand_intercept = supply_price_intercept + disposition_price_intercept
		# Reflect a nonpositive summed offset so the imposed demand line intersects at positive Q and P.
		shifted_demand_intercept = max(abs(raw_demand_intercept), 1e-6)
		# Shift supply to pass through (Q=0, P=0); set demand's intercept to the sum above.
		denominator = 1 / supply_slope - 1 / disposition_slope
		if abs(denominator) <= 1e-12:
			return None
		equilibrium_quantity = shifted_demand_intercept / denominator
		equilibrium_price = equilibrium_quantity / supply_slope
		if not np.isfinite(equilibrium_quantity + equilibrium_price):
			return None
		return {
			"valid": equilibrium_quantity > 0 and equilibrium_price > 0,
			"raw_supply_slope": raw_supply_slope,
			"raw_disposition_slope": raw_disposition_slope,
			"supply_slope": supply_slope,
			"supply_intercept": supply_intercept,
			"disposition_slope": disposition_slope,
			"disposition_intercept": disposition_intercept,
			"supply_price_intercept": supply_price_intercept,
			"disposition_price_intercept": disposition_price_intercept,
			"raw_demand_intercept": raw_demand_intercept,
			"shifted_demand_intercept": shifted_demand_intercept,
			"equilibrium_price": equilibrium_price,
			"equilibrium_quantity": equilibrium_quantity,
		}

	# Begin after the minimum history, then use all observations through each target week.
	weekly_estimates = [None] * len(weeks)
	for index in range(window, len(weeks)):
		first = 1
		estimate = estimate_window(
			prices[first:index + 1],
			production_values[first:index + 1],
			import_values[first:index + 1],
			refinery_values[first:index + 1],
			export_values[first:index + 1],
			stock_change[first:index + 1],
		)
		weekly_estimates[index] = estimate
	valid_indices = [index for index, estimate in enumerate(weekly_estimates) if estimate and estimate.get("valid")]
	if not valid_indices:
		raise ValueError("No weeks had positive intersections with an upward supply and downward demand slope")
	curve_indices = [index for index, estimate in enumerate(weekly_estimates) if estimate is not None]

	# Use one fixed, positive-quadrant view for the whole animation to prevent axis jumps.
	latest_index = valid_indices[-1]
	latest = weekly_estimates[latest_index]
	all_equilibrium_quantities = np.array([weekly_estimates[index]["equilibrium_quantity"] for index in valid_indices])
	all_equilibrium_prices = np.array([weekly_estimates[index]["equilibrium_price"] for index in valid_indices])
	quantity_range = [0.0, 2 * float(np.max(all_equilibrium_quantities))]
	price_range = [0.0, 2 * float(np.max(all_equilibrium_prices))]
	frames = []
	for frame_number, index in enumerate(curve_indices):
		estimate = weekly_estimates[index]
		supply_slope_on_graph = 1 / estimate["supply_slope"]
		demand_slope_on_graph = 1 / estimate["disposition_slope"]
		demand_intercept = estimate["shifted_demand_intercept"]
		equilibrium_quantity = estimate["equilibrium_quantity"]
		equilibrium_price = estimate["equilibrium_price"]
		quantity_grid = sorted({quantity_range[0], 0.0, quantity_range[1]})
		supply_equation = f"P={supply_slope_on_graph:.5g}Q"
		demand_equation = f"P={demand_slope_on_graph:.5g}Q+{demand_intercept:.5g}"
		equilibrium_note = (
			f"Equilibrium: Q={equilibrium_quantity:,.1f} kb/d, P=${equilibrium_price:.2f}/bbl"
			if estimate["valid"] else "No positive-price, positive-quantity intersection this week"
		)
		frame_title = (
			f"Expanding-history curves · {weeks[index]}<br>"
			f"Red supply: {supply_equation} &nbsp; | &nbsp; Blue demand: {demand_equation}<br>{equilibrium_note}"
		)
		frames.append(go.Frame(
			name=str(frame_number),
			data=[
				go.Scatter(
					x=quantity_grid,
					y=[q * supply_slope_on_graph for q in quantity_grid],
					mode="lines",
					name=f"Supply · {supply_equation}",
					line={"color": "red", "width": 3},
				),
				go.Scatter(
					x=quantity_grid,
					y=[q * demand_slope_on_graph + demand_intercept for q in quantity_grid],
					mode="lines",
					name=f"Demand · {demand_equation}",
					line={"color": "blue", "width": 3},
				),
				go.Scatter(
					x=[equilibrium_quantity],
					y=[equilibrium_price],
					mode="markers",
					name="Market equilibrium" if estimate["valid"] else "Nonpositive intersection",
					marker={"color": "black" if estimate["valid"] else "darkorange", "symbol": "circle" if estimate["valid"] else "x", "size": 10},
				),
			],
			layout=go.Layout(title={"text": frame_title}),
		))
	animation_figure = go.Figure(data=frames[0].data, frames=frames)
	animation_figure.update_layout(
		title={"text": frames[0].layout.title.text},
		xaxis={"title": "Quantity (thousand barrels/day)", "range": quantity_range},
		yaxis={"title": "Price ($/barrel)", "range": price_range},
		updatemenus=[{"type": "buttons", "showactive": False, "buttons": [
			{"label": "Play", "method": "animate", "args": [None, {"mode": "immediate", "frame": {"duration": 120, "redraw": True}, "transition": {"duration": 0}, "fromcurrent": True}]},
			{"label": "Pause", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}, "transition": {"duration": 0}}]},
		]}],
		sliders=[{"steps": [
			{"method": "animate", "label": weeks[index], "args": [[str(frame_number)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]}
			for frame_number, index in enumerate(curve_indices)
		]}],
	)

	# Interpolate valid weekly estimates, then apply a Gaussian smoother for a continuous trend.
	equilibrium_prices = np.array([
		estimate["equilibrium_price"] if estimate and estimate.get("valid") else np.nan
		for estimate in weekly_estimates
	])
	equilibrium_quantities = np.array([
		estimate["equilibrium_quantity"] if estimate and estimate.get("valid") else np.nan
		for estimate in weekly_estimates
	])
	if len(valid_indices) < 2:
		raise ValueError("At least two positive equilibrium estimates are needed for interpolation")
	dense_step = 0.25
	dense_indices = np.arange(valid_indices[0], valid_indices[-1] + dense_step / 2, dense_step)
	interpolator = PchipInterpolator(valid_indices, equilibrium_prices[valid_indices])
	interpolated_prices = interpolator(dense_indices)
	if smoothing_weeks:
		interpolated_prices = gaussian_filter1d(interpolated_prices, sigma=smoothing_weeks / dense_step, mode="nearest")
	dense_dates = [week_dates[0] + timedelta(weeks=float(index)) for index in dense_indices]
	trend_figure, trend_axis = plt.subplots(figsize=(12, 6))
	trend_axis.plot(dense_dates, interpolated_prices, color="tab:purple", linewidth=2, label="Interpolated and smoothed equilibrium")
	trend_axis.scatter(
		[week_dates[index] for index in valid_indices], equilibrium_prices[valid_indices],
		color="tab:purple", alpha=0.45, s=15, label="Weekly equilibrium estimates",
	)
	trend_axis.scatter([week_dates[latest_index]], [equilibrium_prices[latest_index]], color="black", zorder=3, label="Latest valid equilibrium")
	trend_axis.set_xlabel("Week")
	trend_axis.set_ylabel("Equilibrium price ($/barrel)")
	trend_axis.set_title(f"Theoretical equilibrium price · PCHIP interpolation, {smoothing_weeks}-week Gaussian smoothing")
	trend_axis.xaxis.set_major_locator(mdates.YearLocator(2))
	trend_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
	trend_axis.grid(True, alpha=0.25)
	trend_axis.legend(loc="best")
	trend_figure.tight_layout()

	animation_path = Path(tempfile.gettempdir()) / "plan2_weekly_market_equilibrium.html"
	animation_figure.write_html(str(animation_path), include_plotlyjs=True, auto_open=False)
	if show_plots:
		# Open the self-contained HTML file; Plotly's default renderer needs a local web server.
		webbrowser.open(animation_path.resolve().as_uri())
		plt.show()
	invalid_count = len(curve_indices) - len(valid_indices)
	unevaluated_count = len(weeks) - len(curve_indices)
	return {
		"matched_weeks": len(weeks),
		"valid_equilibrium_weeks": len(valid_indices),
		"weeks_without_positive_intersection": invalid_count,
		"weeks_without_a_fitted_curve": unevaluated_count,
		"latest_equilibrium_week": weeks[latest_index],
		"latest_equilibrium_price": float(latest["equilibrium_price"]),
		"latest_equilibrium_quantity_kbpd": float(latest["equilibrium_quantity"]),
		"interpolated_plot_points": len(dense_indices),
		"smoothing_weeks": smoothing_weeks,
		"curve_weeks_animated": len(frames),
		"animation_html": str(animation_path),
		"supply_quantity_slope": float(latest["supply_slope"]),
		"raw_average_supply_quantity_slope": float(latest["raw_supply_slope"]),
		"supply_quantity_intercept": float(latest["supply_intercept"]),
		"disposition_quantity_slope": float(latest["disposition_slope"]),
		"raw_average_disposition_quantity_slope": float(latest["raw_disposition_slope"]),
		"disposition_quantity_intercept": float(latest["disposition_intercept"]),
		"shifted_demand_price_intercept": float(latest["shifted_demand_intercept"]),
		"raw_unshifted_price_intercept_sum": float(latest["raw_demand_intercept"]),
	}
