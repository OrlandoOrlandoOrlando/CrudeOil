#!.venv/bin/python -i

from typing import Any

import main

from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.ndimage import gaussian_filter1d
import consume

route = "petroleum/stoc/wstk/data"
# "petroleum/stoc/wstk/data"
query_params = {
	"frequency": "weekly",
	"data[0]": "value",
	"facets[series][]": "WCESTUS1", # U.S. Ending Stocks excluding SPR of Crude Oil (Thousand Barrels)
	"start": "1982-08-20",
	"end": "2026-11-27",
	"sort[0][column]": "period",
	"sort[0][direction]": "asc"
}

entries = main.fetch_EIA_entries(route, **query_params)

# weeks are strings of "YYYY-MM-DD"
weeks, values, units = [entry["period"] for entry in entries], [float(entry["value"]) for entry in entries], [entry["units"] for entry in entries]
# convert weeks to datetimes
weeks = [datetime.strptime(week, "%Y-%m-%d") for week in weeks]

# assert len(set(units)) == 1, "Inconsistent units per value"
print(len(entries))

def myplt(*styles):
	derivative = np.gradient(values)

	plt.figure()
	for style in styles:
		match style:
			case "normal":
				plt.plot(weeks, derivative)
				plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=24))
				plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
				plt.grid(True, alpha=0.3)
				plt.gcf().autofmt_xdate()
				plt.tight_layout()
			case "smooth":
				smoothed_values = gaussian_filter1d(derivative, sigma=16)
				plt.plot(weeks, smoothed_values) # type: ignore
				plt.title("Product Supplied Vs. Time (Smoothed)")
				plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=24))
				plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
				plt.grid(True, alpha=0.3)
				plt.gcf().autofmt_xdate()
				plt.tight_layout()

	plt.savefig("window.png", dpi=300, bbox_inches="tight")