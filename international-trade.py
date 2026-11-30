#!.venv/bin/python -i

from typing import Any

import main

from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.ndimage import gaussian_filter1d

entries = []
route = "international/data"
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