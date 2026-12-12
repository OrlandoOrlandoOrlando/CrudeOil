#!.venv/bin/python -i

from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.ndimage import gaussian_filter1d
import consume
import requests
from scipy.signal import find_peaks
import main
import pandas as pd

start="1990-01-01"
end="2026-12-31"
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

prices = fetch("petroleum/pri/gnd/data", "EMM_EPMRR_PTE_NUS_DPG")

def production_volatility_price_volaitlity_correlation(prices, derivative, window=26):

    import pandas as pd
    from scipy.stats import pearsonr, linregress

    # Get chronological price dates
    dates = pd.to_datetime(sorted(prices.keys()))

    # Fetch national finished gasoline production
    production = fetch_production()

    production = pd.Series(production, dtype=float)
    production.index = pd.to_datetime(production.index)
    production = production.sort_index()

    # Align production and price derivatives by week
    df = pd.DataFrame(index=dates)
    df["derivative"] = np.asarray(derivative)
    df["production"] = production.reindex(dates)

    # Calculate rolling volatility of gasoline prices
    df["price_volatility"] = df["derivative"].rolling(
        window=window
    ).std()

    # Calculate production changes
    df["production_change"] = df["production"].diff()

    # Calculate rolling volatility of production
    df["production_volatility"] = df["production_change"].rolling(
        window=window
    ).std()

    # Remove missing observations
    df = df.dropna()

    # Correlation: production volatility vs price volatility
    corr_level, p_level = pearsonr(
        df["production_volatility"],
        df["price_volatility"]
    )

    # Linear regression
    regression = linregress(
        df["production_volatility"],
        df["price_volatility"]
    )

    slope = regression.slope
    intercept = regression.intercept
    r_value = regression.rvalue
    p_value = regression.pvalue
    r_squared = r_value ** 2

    print("\nLINEAR REGRESSION: PRODUCTION VOLATILITY vs PRICE VOLATILITY")
    print("-------------------------------------------------------------")
    print(f"Slope:       {slope:.8f}")
    print(f"Intercept:   {intercept:.8f}")
    print(f"Correlation: {r_value:.6f}")
    print(f"R-squared:   {r_squared:.6f}")
    print(f"P-value:     {p_value:.8f}")

    # Plot regression
    plt.figure(figsize=(10, 6))

    plt.scatter(
        df["production_volatility"],
        df["price_volatility"],
        alpha=0.4,
        label="Observations"
    )

    x = np.linspace(
        df["production_volatility"].min(),
        df["production_volatility"].max(),
        200
    )

    plt.plot(
        x,
        slope * x + intercept,
        color="red",
        label=f"Regression: y = {slope:.5f}x + {intercept:.3f}"
    )

    plt.xlabel("26-Week Rolling Production Volatility")
    plt.ylabel("26-Week Rolling Price Volatility")
    plt.title("Gasoline Production Volatility vs Price Volatility")

    plt.text(
        0.05, 0.95,
        f"Pearson r = {r_value:.4f}\nR² = {r_squared:.4f}",
        transform=plt.gca().transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return df, corr_level, p_level

def fetch_production():
    url = "https://api.eia.gov/v2/seriesid/PET.WGFRPUS2.W"

    params = {
        "api_key": main.env["EIA_API_KEY"],
        "start": start,
        "end": end,
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=(5, 25)
        )
        response.raise_for_status()
        result = response.json()

    except requests.RequestException as exc:
        raise RuntimeError(
            f"EIA production request failed: {exc}"
        ) from exc

    rows = result.get("response", {}).get("data", [])

    if not isinstance(rows, list):
        raise RuntimeError(f"Unexpected production response: {result}")

    values = {}

    for row in rows:
        if not isinstance(row, dict):
            continue

        value = row.get("value")
        period = row.get("period")

        if value in (None, "NA", "") or not period:
            continue

        date = datetime.strptime(period, "%Y-%m-%d").date()

        iso_year, iso_week, _ = date.isocalendar()

        week_start = datetime.fromisocalendar(
            iso_year, iso_week, 1
        ).date().isoformat()

        values[week_start] = float(value)

    if not values:
        raise RuntimeError(
            f"No production observations returned: {result}"
        )

    return values

def production_volatility_correlation(prices, derivative, window=26):

    import pandas as pd
    from scipy.stats import pearsonr

    # Get chronological price dates
    dates = pd.to_datetime(sorted(prices.keys()))

    # Fetch national finished gasoline production
    production = fetch_production()

    production = pd.Series(production, dtype=float)
    production.index = pd.to_datetime(production.index)

    # Align production and price derivatives by week
    df = pd.DataFrame(index=dates)
    df["derivative"] = np.asarray(derivative)
    df["production"] = production.reindex(dates)

    # Calculate rolling volatility
    df["volatility"] = df["derivative"].rolling(
        window=window
    ).std()

    # Calculate change in volatility
    df["volatility_change"] = df["volatility"].diff()

    # Remove missing observations
    df = df.dropna()

    # Correlation: production vs volatility level
    corr_level, p_level = pearsonr(
        df["production"],
        df["volatility"]
    )

    # Correlation: production vs change in volatility
    corr_change, p_change = pearsonr(
        df["production"],
        df["volatility_change"]
    )

    from scipy.stats import linregress

    # Linear regression
    regression = linregress(
    df["production"],
    df["volatility"]
    )

    slope = regression.slope
    intercept = regression.intercept
    r_value = regression.rvalue
    p_value = regression.pvalue
    r_squared = r_value ** 2

    print("\nLINEAR REGRESSION: PRODUCTION vs VOLATILITY")
    print("--------------------------------------------")
    print(f"Slope:       {slope:.8f}")
    print(f"Intercept:   {intercept:.8f}")
    print(f"Correlation: {r_value:.6f}")
    print(f"R-squared:   {r_squared:.6f}")
    print(f"P-value:     {p_value:.8f}")

    # Plot regression
    plt.figure(figsize=(10, 6))

    plt.scatter(
    df["production"],
    df["volatility"],
    alpha=0.4,
    label="Observations"
    )

    x = np.linspace(
    df["production"].min(),
    df["production"].max(),
    200
    )

    plt.plot(
    x,
    slope * x + intercept,
    color="red",
    label=f"Regression: y = {slope:.5f}x + {intercept:.3f}"
    )

    plt.xlabel("National Gasoline Production (thousand barrels/day)")
    plt.ylabel("26-Week Rolling Volatility")
    plt.title("Linear Regression: Gasoline Production vs Price Volatility")
    plt.text(
    0.05, 0.95,
    f"Pearson r = {r_value:.4f}\nR² = {r_squared:.4f}",
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return df, corr_level, corr_change




def analyze_volatility(dates, derivative, window=26):

    # Calculate rolling standard deviation
    rolling_volatility = (
        pd.Series(derivative)
        .rolling(window=window)
        .std()
    )

    # Plot volatility over time
    plt.figure(figsize=(14, 5))
    plt.plot(dates, rolling_volatility, label="26-week rolling volatility")

    # Add linear trend
    x = np.arange(len(dates))
    valid = ~rolling_volatility.isna()

    slope, intercept = np.polyfit(
        x[valid],
        rolling_volatility[valid],
        1
    )

    plt.plot(
        dates,
        slope * x + intercept,
        "--",
        label="Volatility trend"
    )

    plt.title("Rolling Volatility of Gasoline Price Changes")
    plt.xlabel("Date")
    plt.ylabel("Standard Deviation of Price Derivative")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    print(f"Volatility trend slope: {slope:.6f}")
    print("Volatility is increasing." if slope > 0 else "Volatility is decreasing.")

    return rolling_volatility

def analyze_periodicity(prices):
    # Convert weekly observations into chronological arrays
    dates = np.array(sorted(prices.keys()), dtype="datetime64[D]")
    values = np.array([prices[str(d)] for d in dates], dtype=float)

    # Calculate derivative with respect to time (days)
    time_days = (dates - dates[0]).astype(float)
    derivative = np.gradient(values, time_days)
    analyze_volatility(dates, derivative)
    production_volatility_correlation(prices, derivative)
    production_volatility_price_volaitlity_correlation(prices, derivative)

    # Plot derivative
    plt.figure(figsize=(14, 5))
    plt.plot(dates, derivative)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Derivative of Weekly Gasoline Prices")
    plt.xlabel("Date")
    plt.ylabel("Price Change ($/gallon/day)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Remove mean and apply a Hann window
    signal = derivative - np.mean(derivative)
    window = np.hanning(len(signal))
    signal = signal * window

    # Fourier transform
    fft = np.fft.rfft(signal)
    frequencies = np.fft.rfftfreq(len(signal), d=7)  # cycles per day

    # Calculate power spectrum
    power = np.abs(fft)**2

    # Exclude zero frequency
    frequencies = frequencies[1:]
    power = power[1:]

    # Find the 10 strongest frequency components
    peaks, _ = find_peaks(power)

    strongest = peaks[np.argsort(power[peaks])[-10:]][::-1]

    periods_days = 1 / frequencies[strongest]
    weights = power[strongest]

    # Convert periods to weeks
    periods_weeks = periods_days / 7

    # Sort by period length
    order = np.argsort(periods_weeks)
    periods_weeks = periods_weeks[order]
    weights = weights[order]

    # Plot periodicity histogram
    plt.figure(figsize=(12, 6))
    plt.bar(
        periods_weeks,
        weights,
        width=periods_weeks * 0.05
    )

    plt.title("10 Most Heavily Weighted Periodic Components")
    plt.xlabel("Period (weeks)")
    plt.ylabel("Fourier Power")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    return periods_weeks, weights, derivative


# Run analysis
periods, weights, derivative = analyze_periodicity(prices)

print("Dominant periods:")
for period, weight in zip(periods, weights):
    print(f"{period:.2f} weeks | Power: {weight:.4e}")
