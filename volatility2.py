

from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import main
import scipy

from scipy.signal import find_peaks
from scipy.stats import pearsonr, linregress


# ============================================================
# CONFIGURATION
# ============================================================

START = "1990-01-01"
END = "2026-12-31"

PRICE_SERIES_ID = "EMM_EPMRR_PTE_NUS_DPG"
PRODUCTION_SERIES_ID = "PET.WGFRPUS2.W"

PRICE_SOURCE_UNIT = "USD/gallon"
PRODUCTION_SOURCE_UNIT = "thousand barrels/day"

PRODUCTION_CONVERSION = 1000.0

WINDOW = 26

assert PRICE_SOURCE_UNIT == "USD/gallon"
assert PRODUCTION_SOURCE_UNIT == "thousand barrels/day"
assert PRODUCTION_CONVERSION == 1000.0
assert WINDOW > 1


# ============================================================
# DATE NORMALIZATION
# ============================================================

def week_start(date_string):

    date = datetime.strptime(
        date_string, "%Y-%m-%d"
    ).date()

    iso_year, iso_week, _ = date.isocalendar()

    return datetime.fromisocalendar(
        iso_year, iso_week, 1
    ).date().isoformat()


# ============================================================
# FETCH GASOLINE PRICES
# ============================================================

def fetch(route, series_id):

    query = {
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": series_id,
        "start": START,
        "end": END,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
        "offset": 0,
    }

    try:

        response = requests.get(
            f"https://api.eia.gov/v2/{route}",
            params={
                "api_key": main.env["EIA_API_KEY"],
                **query
            },
            timeout=(5, 25)
        )

        response.raise_for_status()
        result = response.json()

    except requests.RequestException as exc:

        raise RuntimeError(
            f"EIA price request failed: {exc}"
        ) from exc

    rows = result.get("response", {}).get("data", [])

    if not isinstance(rows, list):
        raise RuntimeError("Unexpected EIA price response")

    values = {}

    for row in rows:

        value = row.get("value")
        period = row.get("period")

        if value in (None, "NA", "") or not period:
            continue

        values[week_start(period)] = float(value)

    if not values:
        raise RuntimeError("No gasoline price observations returned")

    prices = pd.Series(values, dtype=float)

    assert np.isfinite(prices).all()
    assert (prices > 0).all()

    return prices.to_dict()


# ============================================================
# FETCH GASOLINE PRODUCTION
# ============================================================

def fetch_production():

    url = (
        "https://api.eia.gov/v2/seriesid/"
        f"{PRODUCTION_SERIES_ID}"
    )

    params = {
        "api_key": main.env["EIA_API_KEY"],
        "start": START,
        "end": END,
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
        raise RuntimeError("Unexpected EIA production response")

    values = {}

    for row in rows:

        if not isinstance(row, dict):
            continue

        value = row.get("value")
        period = row.get("period")

        if value in (None, "NA", "") or not period:
            continue

        values[week_start(period)] = float(value)

    if not values:
        raise RuntimeError("No production observations returned")

    production = pd.Series(values, dtype=float)

    assert np.isfinite(production).all()
    assert (production > 0).all()

    return production


# ============================================================
# BUILD UNIT-CONSISTENT WEEKLY DATASET
# ============================================================

def build_weekly_dataset(prices):

    price = pd.Series(prices, dtype=float)

    price.index = pd.to_datetime(price.index)
    price = price.sort_index()

    production = fetch_production()

    production.index = pd.to_datetime(production.index)
    production = production.sort_index()

    # Convert production from thousand barrels/day
    # to barrels/day.

    production = production * PRODUCTION_CONVERSION

    # Create complete Monday-based weekly index.

    dates = pd.date_range(
        start=price.index.min(),
        end=price.index.max(),
        freq="W-MON"
    )

    # assert (dates.dayofweek == 0).all()

    df = pd.DataFrame(index=dates)

    df["price_usd_per_gallon"] = price.reindex(dates)

    df["production_barrels_per_day"] = (
        production.reindex(dates)
    )

    # Validate source measurements.

    assert (
        df["price_usd_per_gallon"].dropna() > 0
    ).all()

    assert (
        df["production_barrels_per_day"].dropna() > 0
    ).all()

    # Calculate weekly percentage changes.
    # Both measurements are now dimensionless percentages.

    df["price_return_pct"] = (
        df["price_usd_per_gallon"]
        .pct_change(fill_method=None) * 100
    )

    df["production_return_pct"] = (
        df["production_barrels_per_day"]
        .pct_change(fill_method=None) * 100
    )

    # Calculate rolling volatility in percentage points.

    df["price_volatility"] = (
        df["price_return_pct"]
        .rolling(window=WINDOW)
        .std()
    )

    df["production_volatility"] = (
        df["production_return_pct"]
        .rolling(window=WINDOW)
        .std()
    )

    return df


# ============================================================
# PRODUCTION VOLATILITY VS PRICE VOLATILITY
# ============================================================

def production_volatility_price_volatility_correlation(
    prices,
    window=26
):

    global WINDOW
    WINDOW = window

    assert isinstance(window, int)
    assert window > 1

    df = build_weekly_dataset(prices)

    df = df.dropna(
        subset=[
            "production_volatility",
            "price_volatility"
        ]
    )

    if len(df) < 3:
        raise ValueError("Insufficient overlapping observations")

    x_data = df["production_volatility"]
    y_data = df["price_volatility"]

    assert np.isfinite(x_data).all()
    assert np.isfinite(y_data).all()

    if x_data.nunique() < 2 or y_data.nunique() < 2:
        raise ValueError("Volatility data has insufficient variation")

    # Pearson correlation.

    corr, p_value = pearsonr(x_data, y_data)

    # Linear regression.

    regression = linregress(x_data, y_data)

    slope = regression.slope
    intercept = regression.intercept
    r_squared = regression.rvalue ** 2

    print("\nPRODUCTION VOLATILITY VS PRICE VOLATILITY")
    print("------------------------------------------")

    print(f"Observations: {len(df)}")
    print(f"Window:       {window} weeks")
    print(f"Pearson r:    {corr:.6f}")
    print(f"R-squared:    {r_squared:.6f}")
    print(f"P-value:      {p_value:.8f}")
    print(f"Slope:        {slope:.6f}")
    print(f"Intercept:    {intercept:.6f}")

    # Plot regression.

    plt.figure(figsize=(10, 6))

    plt.scatter(
        x_data,
        y_data,
        alpha=0.4,
        label="Observations"
    )

    x = np.linspace(
        x_data.min(),
        x_data.max(),
        200
    )

    plt.plot(
        x,
        slope * x + intercept,
        color="red",
        label="Linear regression"
    )

    plt.xlabel(
        "Production Volatility (% points per week)"
    )

    plt.ylabel(
        "Gasoline Price Volatility (% points per week)"
    )

    plt.title(
        f"Production vs Price Volatility ({window}-Week Window)"
    )

    plt.text(
        0.05,
        0.95,
        f"Pearson r = {corr:.4f}\n"
        f"R² = {r_squared:.4f}\n"
        f"P-value = {p_value:.6f}",
        transform=plt.gca().transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.8
        )
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return df, corr, p_value

def production_vs_price(prices):
    print("Building weekly dataset...")
    df = build_weekly_dataset(prices)
    print(f"Dataset built: {len(df)} rows")

    df = df.dropna(subset=[
        "production_barrels_per_day",
        "price_usd_per_gallon"
    ])
    print(f"Rows after dropping missing values: {len(df)}")

    x = df["production_barrels_per_day"]
    y = df["price_usd_per_gallon"]

    print("Calculating correlation...")
    corr, p_value = scipy.stats.pearsonr(x, y)
    regression = scipy.stats.linregress(x, y)

    print("Creating chart...")
    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, alpha=0.5)
    plt.plot(
        x,
        regression.intercept + regression.slope * x,
        color="red"
    )
    print(f"Pearson correlation: {corr:.4f}")
    print(f"P-value: {p_value:.6g}")
    print(f"R-squared: {regression.rvalue**2:.4f}")

    plt.xlabel("Gasoline Production (barrels/day)")
    plt.ylabel("Gasoline Price (USD/gallon)")
    plt.title("Gasoline Production vs. Gasoline Price")
    plt.grid(True)
    plt.tight_layout()
    plt.show()



    return df, corr, p_value


def price_volatility_vs_production(prices, window=26):

    from scipy.stats import pearsonr, linregress

    # Build unit-consistent dataset
    df = build_weekly_dataset(prices)

    # Calculate rolling price volatility
    df["price_volatility"] = (
        df["price_return_pct"]
        .rolling(window=window)
        .std()
    )

    # Remove missing observations
    df = df.dropna(
        subset=[
            "production_barrels_per_day",
            "price_volatility"
        ]
    )

    x_data = df["production_barrels_per_day"]
    y_data = df["price_volatility"]

    assert np.isfinite(x_data).all()
    assert np.isfinite(y_data).all()
    assert (x_data > 0).all()

    if len(df) < 3:
        raise ValueError("Insufficient observations")

    if x_data.nunique() < 2 or y_data.nunique() < 2:
        raise ValueError("Insufficient variation")

    # Pearson correlation
    corr, p_value = pearsonr(x_data, y_data)

    # Linear regression
    regression = linregress(x_data, y_data)

    slope = regression.slope
    intercept = regression.intercept
    r_squared = regression.rvalue ** 2

    print("\nPRICE VOLATILITY VS GASOLINE PRODUCTION")
    print("----------------------------------------")
    print(f"Observations: {len(df)}")
    print(f"Pearson r:    {corr:.6f}")
    print(f"R-squared:    {r_squared:.6f}")
    print(f"P-value:      {p_value:.8f}")
    print(f"Slope:        {slope:.10f}")
    print(f"Intercept:    {intercept:.6f}")

    # Plot regression
    plt.figure(figsize=(10, 6))

    plt.scatter(
        x_data,
        y_data,
        alpha=0.4,
        label="Observations"
    )

    x = np.linspace(
        x_data.min(),
        x_data.max(),
        200
    )

    plt.plot(
        x,
        slope * x + intercept,
        color="red",
        label="Linear regression"
    )

    plt.xlabel("Gasoline Production (barrels/day)")
    plt.ylabel("Price Volatility (percentage points)")
    plt.title(
        f"Gasoline Production vs Price Volatility ({window}-Week Window)"
    )

    plt.text(
        0.05,
        0.95,
        f"Pearson r = {corr:.4f}\n"
        f"R² = {r_squared:.4f}\n"
        f"P-value = {p_value:.6f}",
        transform=plt.gca().transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.8
        )
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return df, corr, p_value



# ============================================================
# ANALYZE PRICE VOLATILITY OVER TIME
# ============================================================

def analyze_volatility(price_returns_pct, window=26):

    rolling_volatility = (
        price_returns_pct
        .rolling(window=window)
        .std()
    )

    valid = rolling_volatility.dropna()

    x = np.arange(len(rolling_volatility))

    slope, intercept = np.polyfit(
        x[rolling_volatility.notna()],
        valid,
        1
    )

    plt.figure(figsize=(14, 5))

    plt.plot(
        rolling_volatility.index,
        rolling_volatility,
        label=f"{window}-Week Rolling Volatility"
    )

    plt.plot(
        rolling_volatility.index,
        slope * x + intercept,
        "--",
        label="Volatility Trend"
    )

    plt.title("Rolling Volatility of Gasoline Price Returns")
    plt.xlabel("Date")
    plt.ylabel("Volatility (Percentage Points)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    print(f"Volatility trend slope: {slope:.6f}")

    return rolling_volatility


# ============================================================
# FOURIER PERIODICITY ANALYSIS
# ============================================================

def analyze_periodicity(prices, window=26):

    # Build the unit-consistent weekly dataset.

    df = build_weekly_dataset(prices)

    # Analyze price returns.

    price_returns = df["price_return_pct"].dropna()

    if len(price_returns) < 10:
        raise ValueError("Insufficient observations for Fourier analysis")

    # Ensure observations are consecutive weekly measurements.

    differences = price_returns.index.to_series().diff().dropna()

    if not (differences == pd.Timedelta(days=7)).all():
        raise ValueError(
            "Fourier analysis requires consecutive weekly observations"
        )

    # Plot rolling volatility.

    analyze_volatility(price_returns, window)

    # Analyze production vs price volatility.

    production_volatility_price_volatility_correlation(
        prices,
        window
    )

    # Prepare Fourier signal.

    signal = price_returns.to_numpy(dtype=float)

    signal = signal - np.mean(signal)

    signal = signal * np.hanning(len(signal))

    # Fourier transform.
    # Sampling interval = 1 week.
    # Frequency = cycles per week.

    fft = np.fft.rfft(signal)

    frequencies = np.fft.rfftfreq(
        len(signal),
        d=1.0
    )

    power = np.abs(fft) ** 2

    # Exclude zero frequency.

    frequencies = frequencies[1:]
    power = power[1:]

    # Find strongest frequency components.

    peaks, _ = find_peaks(power)

    if len(peaks) == 0:
        raise RuntimeError("No periodic frequency peaks detected")

    strongest = peaks[
        np.argsort(power[peaks])[-10:]
    ][::-1]

    # Convert cycles/week into periods in weeks.

    periods_weeks = 1 / frequencies[strongest]

    weights = power[strongest]

    # Sort by period length.

    order = np.argsort(periods_weeks)

    periods_weeks = periods_weeks[order]
    weights = weights[order]

    # Plot periodicity.

    plt.figure(figsize=(12, 6))

    plt.bar(
        periods_weeks,
        weights,
        width=periods_weeks * 0.05
    )

    plt.title("10 Most Heavily Weighted Periodic Components")
    plt.xlabel("Period (Weeks)")
    plt.ylabel("Fourier Power")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    return periods_weeks, weights, price_returns


# ============================================================
# RUN ANALYSIS
# ============================================================

prices = fetch(
    "petroleum/pri/gnd/data",
    PRICE_SERIES_ID
)

periods, weights, price_returns = analyze_periodicity(
    prices,
    WINDOW
)

print("\nDOMINANT PERIODS")
print("----------------")

for period, weight in zip(periods, weights):

    print(
        f"{period:.2f} weeks | Power: {weight:.4e}"
    )
