#!.venv/bin/python -i

import main  # Use the project's EIA API client and SQLite response cache.
import requests  # Identify API/network failures without echoing request URLs or keys.
import numpy as np  # Calculate residual sums and the supply categories.
from scipy import stats  # Calculate regression p-values and a chi-squared test.
from datetime import datetime  # Align different EIA date labels to the same ISO week.


def run_supply_checks(start="1990-01-01", end="2026-12-31"):
	"""Print regression, quadratic-fit, and chi-squared checks for weekly supply data."""
	# Fetch one weekly series and normalize dates to the Monday of their ISO reporting week.
	def fetch(route, series_id):
		# Request chronological weekly observations for the selected series.
		try:
			query = {
				"frequency": "weekly",  # Keep the analysis at weekly frequency.
				"data[0]": "value",  # Request the observation values.
				"facets[series][]": series_id,  # Select one EIA series.
				"start": start,  # Apply the first requested date.
				"end": end,  # Apply the last requested date.
				"sort[0][column]": "period",  # Sort records by their source period.
				"sort[0][direction]": "asc",  # Keep the response in time order.
				"length": 5000,  # The requested weekly history fits within one EIA page.
				"offset": 0,  # Avoid fetching an unnecessary empty follow-up page.
			}
			response = requests.get(f"https://api.eia.gov/v2/{route}", params={"api_key": main.env["EIA_API_KEY"], **query}, timeout=(5, 25))
			response.raise_for_status()
			response = response.json()
		except requests.RequestException:
			raise RuntimeError("EIA request failed; check network access and the weekly series route/identifier") from None
		# Read the single response page instead of paginating to an empty page.
		rows = response.get("response", {}).get("data", [])
		# Match tables whose weekly period labels fall on different weekdays.
		values = {}
		for row in rows:
			if row.get("value") in (None, "NA", ""):
				continue
			period_date = datetime.strptime(row["period"], "%Y-%m-%d").date()
			iso_year, iso_week, _ = period_date.isocalendar()
			week_start = datetime.fromisocalendar(iso_year, iso_week, 1).date().isoformat()
			values[week_start] = float(row["value"])
		return values
	# The EIA weekly supply/disposition route contains crude production and imports.
	# Route documentation: https://www.eia.gov/opendata/browser/petroleum/sum/sndw
	production = fetch("petroleum/sum/sndw/data", "WCRFPUS2")
	imports = fetch("petroleum/sum/sndw/data", "WCRIMUS2")
	# Fetch U.S. ending crude stocks and weekly regular gasoline prices.
	stocks = fetch("petroleum/stoc/wstk/data", "WCESTUS1")
	prices = fetch("petroleum/pri/gnd/data", "EMM_EPMRR_PTE_NUS_DPG")
	# Retain only weeks for which all four observations are available.
	weeks = sorted(set(production) & set(imports) & set(stocks) & set(prices))
	if len(weeks) < 10:
		raise ValueError("Fewer than ten matched weeks; statistical checks cannot be estimated")
	# Convert EIA's production and import rates from thousand barrels per day to weekly volume.
	# EIA units and supply/disposition table: https://www.eia.gov/dnav/pet/pet_sum_sndw_dcus_nus_w.htm
	quantity_supply = np.array([(production[week] + imports[week]) * 7 for week in weeks])[1:]
	# Use the weekly U.S. regular gasoline price as the petroleum-product price outcome.
	price = np.array([prices[week] for week in weeks])[1:]
	# Apply the requested beginning-stock minus ending-stock sign convention.
	stock_values = np.array([stocks[week] for week in weeks])
	stock_draw_ratio = (stock_values[:-1] - stock_values[1:]) / quantity_supply
	# Remove any non-finite values before calculating test statistics.
	valid = np.isfinite(quantity_supply) & np.isfinite(price) & np.isfinite(stock_draw_ratio)
	quantity_supply = quantity_supply[valid]
	price = price[valid]
	stock_draw_ratio = stock_draw_ratio[valid]
	# Standardize quantity so the linear and quadratic regression are well conditioned.
	quantity_scale = np.std(quantity_supply)
	if quantity_scale == 0:
		raise ValueError("Weekly supply has no variation; the regression is undefined")
	quantity_scaled = (quantity_supply - np.mean(quantity_supply)) / quantity_scale
	# Fit the linear model and report its slope test and coefficient of determination.
	linear = stats.linregress(quantity_scaled, price)
	linear_fitted = linear.intercept + linear.slope * quantity_scaled
	linear_sse = float(np.sum((price - linear_fitted) ** 2))
	# Fit a quadratic by least squares, following the polynomial example scripts.
	quadratic_coefficients = np.polyfit(quantity_scaled, price, 2)
	quadratic_fitted = np.polyval(quadratic_coefficients, quantity_scaled)
	quadratic_sse = float(np.sum((price - quadratic_fitted) ** 2))
	# Compare nested linear/quadratic models with an extra-sum-of-squares F test.
	# NIST regression reference: https://www.itl.nist.gov/div898/handbook/pri/section4/pri4.htm
	degrees_freedom = len(price) - 3
	if degrees_freedom <= 0 or quadratic_sse <= 0:
		raise ValueError("Insufficient residual degrees of freedom for a quadratic model check")
	f_statistic = max(0.0, (linear_sse - quadratic_sse) / (quadratic_sse / degrees_freedom))
	quadratic_p_value = stats.f.sf(f_statistic, 1, degrees_freedom)
	# Split weeks at the medians and test whether high/low supply and price are independent.
	# Pearson chi-square compares observed counts with expected counts under independence.
	supply_high = quantity_supply >= np.median(quantity_supply)
	price_high = price >= np.median(price)
	contingency = np.zeros((2, 2), dtype=int)
	for is_high_supply, is_high_price in zip(supply_high, price_high):
		contingency[int(is_high_supply), int(is_high_price)] += 1
	chi_square, chi_square_p_value, chi_square_df, expected = stats.chi2_contingency(contingency, correction=False)
	# Test the pairwise linear relationship between the requested stock ratio and price.
	stock_check = stats.linregress(stock_draw_ratio, price)
	# Calculate R-squared values directly from each model's residual sum of squares.
	total_squares = float(np.sum((price - np.mean(price)) ** 2))
	linear_r_squared = 1 - linear_sse / total_squares
	quadratic_r_squared = 1 - quadratic_sse / total_squares
	# Print the sample, test statistics, p-values, and chi-squared expected counts.
	print("Weekly crude supply and gasoline-price statistical checks")
	print(f"Matched sample: n={len(price)} weeks, {weeks[1]} through {weeks[-1]}")
	print(f"Linear fit: slope={linear.slope:.6g} $/gallon per SD supply; R²={linear_r_squared:.4f}; slope p={linear.pvalue:.6g}")
	print(f"Quadratic fit: R²={quadratic_r_squared:.4f}; SSE={quadratic_sse:.6g}")
	print(f"Added quadratic term test: F(1, {degrees_freedom})={f_statistic:.4f}; p={quadratic_p_value:.6g}")
	print("Chi-squared test: median-split supply group versus median-split gasoline-price group")
	print(f"Observed counts [[low supply, low/high price], [high supply, low/high price]]: {contingency.tolist()}")
	print(f"Expected counts if independent: {np.round(expected, 2).tolist()}")
	print(f"Pearson chi-square({chi_square_df})={chi_square:.4f}; p={chi_square_p_value:.6g}")
	print(f"Stock draw ratio vs. gasoline price: slope={stock_check.slope:.6g}; r={stock_check.rvalue:.4f}; p={stock_check.pvalue:.6g}")
	print("Interpretation: p-values measure evidence against each test's null model; they do not prove causation or identify market curves.")
	print("Caution: serial dependence can make these ordinary regression and chi-square p-values too optimistic.")
	return {"linear": linear, "quadratic_coefficients": quadratic_coefficients, "quadratic_f": f_statistic, "quadratic_p": quadratic_p_value, "chi_square": chi_square, "chi_square_p": chi_square_p_value, "stock_check": stock_check}


if __name__ == "__main__":  # Allow `./supply_check.py .env` to run checks interactively.
	run_supply_checks()  # Print the statistics and leave the -i interpreter open afterward.
