#!.venv/bin/python -i

from typing import Any

import main

from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.ndimage import gaussian_filter1d

entries = []
route = "petroleum/cons/wpsup/data"
query_params: dict[str, Any] = { # typing to make pylance shut up
	"frequency": "weekly",
	"data[0]": "value",
	"facets[series][]": "WRPUPUS2",
	# "facets[duoarea][]": "NUS", # National United States
	# "facets[product][]": "EP00", # Energy Product 00 designates all kinds of petroleum products
	# "facets[process][]": "VPP", # Volume of Product Provided which is the same as product supplied
	"sort[0][column]": "period",
	"sort[0][direction]": "asc",
	"start": "1990-11-09",
	"end": "2026-11-20"
}

offset = 0
length = 5000
query_params["length"] = length
while True:
	query_params["offset"] = offset
	data = main.fetch_EIA_data(route, **query_params)["response"]["data"]
	if not data:
		break
	entries.extend(data)
	offset += length

# weeks are strings of "YYYY-MM-DD"
weeks, values, units = [entry["period"] for entry in entries], [float(entry["value"]) for entry in entries], [entry["units"] for entry in entries]
# convert weeks to datetimes
weeks = [datetime.strptime(week, "%Y-%m-%d") for week in weeks]

assert len(set(units)) == 1, "Inconsistent units per value"

def myplt_product_supplied_versus_time_period(*styles, unit_of_product_supplied = "MBBL/D", unit_of_time_period = "week"):
	plt.figure()

	for style in styles:
		match style:
			case "smooth":
				smoothed_values = gaussian_filter1d(values, sigma=4)
				plt.plot(weeks, smoothed_values) # type: ignore
				plt.title("Product Supplied Vs. Time (Smoothed)")
				plt.xlabel(unit_of_time_period)
				plt.ylabel(unit_of_product_supplied)
				plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=24))
				plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
				plt.grid(True, alpha=0.3)
				plt.gcf().autofmt_xdate()
				plt.tight_layout()
			case "normal":
				plt.plot(weeks, values) # type: ignore
				plt.title("Product Supplied Vs. Time")
				plt.xlabel(unit_of_time_period)
				plt.ylabel(unit_of_product_supplied)
				plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=24))
				plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
				plt.grid(True, alpha=0.3)
				plt.gcf().autofmt_xdate()
				plt.tight_layout()

	plt.savefig("window.png", dpi=300, bbox_inches="tight")
