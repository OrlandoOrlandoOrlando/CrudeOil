#!.venv/bin/python -i


def analyze_weekly_crude_equilibrium(start="2000-01-01", end="2026-12-31", window=104, forecast_weeks=26, show_plots=True):
	"""Plot rolling crude balance intersections, price checks, and Bayesian forecasts."""
	import numpy as np
	import matplotlib.pyplot as plt
	import matplotlib.dates as mdates
	import plotly.graph_objects as go
	import requests
	from datetime import datetime, timedelta
	from scipy import stats
	import main

	# Fetch an EIA series and align the source period to its ISO-week Monday.
	def fetch(route, series_id, frequency="weekly"):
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
			if row.get("value") in (None, "NA", "--", ""):
				continue
			date = datetime.strptime(row["period"], "%Y-%m-%d").date()
			iso_year, iso_week, _ = date.isocalendar()
			week = datetime.fromisocalendar(iso_year, iso_week, 1).date().isoformat()
			value = float(row["value"])
			values.setdefault(week, []).append(value)
		return {week: float(np.mean(observations)) for week, observations in values.items()}

	# The EIA balance series are in thousand barrels per day; WTI is daily dollars/barrel.
	production = fetch("petroleum/sum/sndw/data", "WCRFPUS2")
	imports = fetch("petroleum/sum/sndw/data", "WCRIMUS2")
	refinery = fetch("petroleum/pnp/wiup/data", "WCRRIUS2")
	exports = fetch("petroleum/move/wkly/data", "WCREXUS2")
	stocks = fetch("petroleum/stoc/wstk/data", "WCESTUS1")
	supplied = fetch("petroleum/cons/wpsup/data", "WRPUPUS2")
	wti = fetch("petroleum/pri/spt/data", "RWTC", "daily")
	all_series = (production, imports, refinery, exports, stocks, supplied, wti)
	weeks = sorted(set.intersection(*(set(values) for values in all_series)))
	if len(weeks) < window + 30:
		raise ValueError("Too few matched EIA weeks for the requested rolling window")
	# A positive stock change is a stock build on the disposition side of the balance.
	p = np.array([wti[week] for week in weeks])
	left = np.array([production[week] + imports[week] for week in weeks])
	right = np.array([refinery[week] + exports[week] for week in weeks])
	stock_change = np.r_[np.nan, np.diff([stocks[week] for week in weeks]) / 7]
	right += stock_change
	supplied_values = np.array([supplied[week] * 1000 for week in weeks])
	valid = np.isfinite(p) & np.isfinite(left) & np.isfinite(right)
	valid[0] = False
	weeks = [week for week, keep in zip(weeks, valid) if keep]
	p, left, right, supplied_values = p[valid], left[valid], right[valid], supplied_values[valid]
	if len(weeks) < window + 30:
		raise ValueError("Too few complete weeks remain after matching EIA periods")

	# Fit quantity = slope * WTI + intercept separately for each balance side.
	def fit_line(prices, quantities):
		if np.ptp(prices) == 0:
			return None
		fit = stats.linregress(prices, quantities)
		return float(fit.slope), float(fit.intercept)

	# Solve where the rolling linear supply and disposition schedules intersect.
	def solve(left_fit, right_fit):
		if left_fit is None or right_fit is None:
			return None
		denominator = left_fit[0] - right_fit[0]
		if abs(denominator) < 1e-8:
			return None
		price = (right_fit[1] - left_fit[1]) / denominator
		quantity = left_fit[0] * price + left_fit[1]
		return (float(price), float(quantity)) if np.isfinite(price + quantity) else None

	equilibrium_weeks, equilibrium_prices, equilibrium_quantities, fits = [], [], [], []
	for end_index in range(window, len(weeks) + 1):
		prices = p[end_index - window:end_index]
		left_fit = fit_line(prices, left[end_index - window:end_index])
		right_fit = fit_line(prices, right[end_index - window:end_index])
		point = solve(left_fit, right_fit)
		if point is None or point[1] <= 0 or not prices.min() <= point[0] <= prices.max():
			continue
		equilibrium_weeks.append(weeks[end_index - 1])
		equilibrium_prices.append(point[0])
		equilibrium_quantities.append(point[1])
		fits.append((left_fit, right_fit, float(prices.min()), float(prices.max())))
	if len(equilibrium_weeks) < 30:
		raise ValueError("Fewer than 30 in-range weekly intersections could be estimated")
	equilibrium_prices = np.asarray(equilibrium_prices)
	equilibrium_quantities = np.asarray(equilibrium_quantities)
	equilibrium_dates = [datetime.strptime(week, "%Y-%m-%d") for week in equilibrium_weeks]

	# Animate both fitted schedules and their intersection in price-quantity space.
	frame_indices = np.unique(np.linspace(0, len(fits) - 1, min(160, len(fits))).astype(int))
	frames = []
	for frame_id, index in enumerate(frame_indices):
		left_fit, right_fit, low, high = fits[index]
		price_grid = np.linspace(low, high, 80)
		frames.append(go.Frame(name=str(frame_id), data=[
			go.Scatter(x=left_fit[0] * price_grid + left_fit[1], y=price_grid, mode="lines", name="Production + imports"),
			go.Scatter(x=right_fit[0] * price_grid + right_fit[1], y=price_grid, mode="lines", name="Refinery + exports + stock change"),
			go.Scatter(x=[equilibrium_quantities[index]], y=[equilibrium_prices[index]], mode="markers", name="Intersection", marker={"size": 11, "color": "black"}),
		], layout={"title": f"Weekly crude balance intersection · {equilibrium_weeks[index]}"}))
	fig_animation = go.Figure(data=frames[0].data, frames=frames)
	fig_animation.update_layout(
		title=f"Rolling {window}-week crude balance equilibrium",
		xaxis_title="Quantity (thousand barrels/day)", yaxis_title="WTI ($/barrel)",
		updatemenus=[{"type": "buttons", "buttons": [
			{"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": 80, "redraw": True}, "fromcurrent": True}]},
			{"label": "Pause", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0}}]},
		]}],
		sliders=[{"steps": [
			{"method": "animate", "label": equilibrium_weeks[index], "args": [[str(frame_id)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]}
			for frame_id, index in enumerate(frame_indices)
		]}],
	)

	# Conjugate Gaussian linear trend model with a weak prior on slope and intercept.
	def bayesian_line(x_train, y_train, x_predict):
		origin = float(x_train[-1])
		scale = max(float(np.std(x_train)), 1.0)
		design = np.column_stack((np.ones(len(x_train)), (x_train - origin) / scale))
		future = np.column_stack((np.ones(len(x_predict)), (x_predict - origin) / scale))
		precision = np.diag([1 / 25 ** 2, 1 / 5 ** 2])
		prior = np.array([float(y_train[-1]), 0.0])
		covariance = np.linalg.inv(design.T @ design + precision)
		mean_coefficients = covariance @ (design.T @ y_train + precision @ prior)
		residuals = y_train - design @ mean_coefficients
		variance = max(float(np.mean(residuals ** 2)), 0.05 ** 2)
		mean = future @ mean_coefficients
		uncertainty = np.sqrt(variance * (1 + np.sum(future @ covariance * future, axis=1)))
		return mean, uncertainty

	# Forecast both equilibrium price and quantity and show predictive uncertainty.
	indices = np.arange(len(equilibrium_prices), dtype=float)
	history = min(260, len(indices))
	future_indices = np.arange(len(indices), len(indices) + forecast_weeks, dtype=float)
	price_mean, price_error = bayesian_line(indices[-history:], equilibrium_prices[-history:], future_indices)
	quantity_mean, quantity_error = bayesian_line(indices[-history:], equilibrium_quantities[-history:], future_indices)
	forecast_dates = [equilibrium_dates[-1] + timedelta(weeks=step) for step in range(1, forecast_weeks + 1)]
	fig_forecast, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
	for axis, values, mean, error, color, label in (
		(axes[0], equilibrium_prices, price_mean, price_error, "tab:red", "Equilibrium price ($/barrel)"),
		(axes[1], equilibrium_quantities, quantity_mean, quantity_error, "tab:orange", "Equilibrium quantity (thousand barrels/day)"),
	):
		axis.plot(equilibrium_dates, values, color="tab:blue", alpha=0.65, label="Rolling intersection")
		axis.plot(forecast_dates, mean, color=color, label="Bayesian trend forecast")
		axis.fill_between(forecast_dates, mean - 1.96 * error, mean + 1.96 * error, color=color, alpha=0.18, label="95% predictive interval")
		axis.set_ylabel(label)
		axis.grid(True, alpha=0.25)
		axis.legend(loc="best")
	axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
	fig_forecast.suptitle("Bayesian trend extrapolation of weekly crude equilibrium")
	fig_forecast.tight_layout()

	# Rolling-origin one-week-ahead validation uses only equilibrium points before each forecast.
	backtest_start = max(40, min(156, len(indices) // 2))
	backtest_actual, backtest_predicted, backtest_dates = [], [], []
	for index in range(backtest_start, len(indices)):
		begin = max(0, index - 156)
		prediction, _uncertainty = bayesian_line(indices[begin:index], equilibrium_prices[begin:index], np.array([indices[index]]))
		backtest_actual.append(equilibrium_prices[index])
		backtest_predicted.append(float(prediction[0]))
		backtest_dates.append(equilibrium_dates[index])
	backtest_actual = np.asarray(backtest_actual)
	backtest_predicted = np.asarray(backtest_predicted)
	backtest_errors = backtest_actual - backtest_predicted
	backtest_rmse = float(np.sqrt(np.mean(backtest_errors ** 2)))
	backtest_mae = float(np.mean(np.abs(backtest_errors)))
	fig_backtest, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
	axes[0].plot(backtest_dates, backtest_actual, label="Observed rolling intersection", color="black", alpha=0.65)
	axes[0].plot(backtest_dates, backtest_predicted, label="One-week-ahead Bayesian forecast", color="tab:orange")
	axes[0].set_ylabel("Price ($/barrel)")
	axes[0].set_title(f"Forecast validation · RMSE ${backtest_rmse:.2f}, MAE ${backtest_mae:.2f}")
	axes[0].legend(loc="best")
	axes[1].plot(backtest_dates, backtest_errors, color="tab:purple")
	axes[1].axhline(0, color="gray", linestyle="--")
	axes[1].set_ylabel("Actual − predicted")
	axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
	for axis in axes:
		axis.grid(True, alpha=0.25)
	fig_backtest.tight_layout()

	# Compare the model intersection with same-week WTI using a descriptive chi-squared check.
	price_by_week = dict(zip(weeks, p))
	actual_price = np.array([price_by_week[week] for week in equilibrium_weeks])
	price_residual = actual_price - equilibrium_prices
	residual_scale = max(float(np.std(price_residual, ddof=1)), np.finfo(float).eps)
	chi_square = float(np.sum((price_residual / residual_scale) ** 2))
	chi_square_df = max(len(price_residual) - 1, 1)
	chi_square_p = float(stats.chi2.sf(chi_square, chi_square_df))
	fig_comparison, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
	axes[0].plot(equilibrium_dates, actual_price, label="Observed WTI weekly mean", color="gray", alpha=0.7)
	axes[0].plot(equilibrium_dates, equilibrium_prices, label="Balance intersection", color="tab:blue")
	axes[0].set_ylabel("Price ($/barrel)")
	axes[0].set_title(f"WTI comparison · descriptive χ²/df={chi_square / chi_square_df:.2f}, p={chi_square_p:.3g}")
	axes[0].legend(loc="best")
	axes[1].plot(equilibrium_dates, price_residual, color="tab:red")
	axes[1].axhline(0, color="gray", linestyle="--")
	axes[1].set_ylabel("WTI − intersection")
	axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
	for axis in axes:
		axis.grid(True, alpha=0.25)
	fig_comparison.tight_layout()

	if show_plots:
		# Open the animated Plotly chart and then display all three Matplotlib figures.
		fig_animation.show()
		plt.show()
	# Return summary values rather than large figure/data objects that swamp an interactive terminal.
	return {
		"matched_weeks": len(weeks),
		"equilibrium_weeks": len(equilibrium_weeks),
		"latest_equilibrium_week": equilibrium_weeks[-1],
		"latest_equilibrium_price": float(equilibrium_prices[-1]),
		"latest_equilibrium_quantity_kbpd": float(equilibrium_quantities[-1]),
		"chi_square": chi_square,
		"chi_square_df": chi_square_df,
		"chi_square_p_value": chi_square_p,
		"forecast_rmse": backtest_rmse,
		"forecast_mae": backtest_mae,
		"interpretation": "Rolling regressions show historical co-movement, not causal supply and demand curves. Product supplied is an all-petroleum comparison proxy; crude balance terms are crude-only.",
	}
