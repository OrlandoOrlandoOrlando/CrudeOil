#!.venv/bin/python -i

import re  # Extract country names from EIA series descriptions.
import main  # Reuse the project's configured EIA client and SQLite response cache.
import pandas as pd  # Organize annual country-level import observations.
import plotly.express as px  # Draw interactive concentration and map figures.


def analyze_us_petroleum_imports(start="1981", end="2026", top_n=10):
	"""Analyze U.S. crude oil and petroleum product imports by origin country.

	The yearly Herfindahl-Hirschman Index (HHI) and top-three share describe
	concentration across reported country partners. Volumes are thousand barrels.
	"""
	# Query EIA's U.S. imports-by-country-of-origin dataset for annual total petroleum volumes.
	rows = main.fetch_EIA_entries("petroleum/move/impcus/data", **{
		"frequency": "annual",  # The dataset supplies calendar-year observations.
		"data[0]": "value",  # Request the import volume measure.
		"facets[product][]": "EP00",  # Crude oil and petroleum products together.
		"facets[process][]": "IM0",  # Imports into the United States.
		"start": start,  # Include the first requested calendar year.
		"end": end,  # Include the last requested calendar year.
		"sort[0][column]": "period",  # Retrieve observations in chronological order.
		"sort[0][direction]": "asc",
	})
	if not rows:
		raise ValueError("EIA returned no U.S. imports-by-country observations")
	# Annual query returns both volume (MBBL) and daily-rate (MBBL/D) series; use volumes only.
	annual = {}
	for row in rows:
		if row.get("units") != "MBBL":
			continue
		iso_alpha = row.get("area-name")
		period = str(row.get("period", ""))
		value = row.get("value")
		if not iso_alpha or iso_alpha == "U.S." or not period or value in (None, "NA", ""):
			continue
		try:
			amount = float(value)
		except (TypeError, ValueError):
			continue
		# EIA series descriptions provide country labels while duoarea's area-name is ISO-3.
		description = str(row.get("series-description", ""))
		match = re.search(r"U\.S\. Imports from (.+?) of Crude Oil", description)
		if not match:
			continue  # Drop the U.S. aggregate and any other non-partner totals.
		country = match.group(1)
		if country in {"Non-OPEC Countries", "OPEC Countries", "Persian Gulf Countries"}:
			continue  # These EIA aggregate groups are not individual sourcing partners.
		key = (period, iso_alpha, country)
		annual[key] = annual.get(key, 0.0) + amount
	if not annual:
		raise ValueError("EIA returned no usable annual country-level import volumes in MBBL")
	frame = pd.DataFrame([
		{"year": year, "country": country, "iso_alpha": iso, "imports": amount}
		for (year, iso, country), amount in annual.items()
	])
	# Calculate each partner's share and yearly concentration statistics.
	totals = frame.groupby("year")["imports"].transform("sum")
	frame["share_pct"] = frame["imports"] / totals * 100
	concentration = frame.groupby("year").agg(
		total_imports_thousand_barrels=("imports", "sum"),
		country_count=("country", "nunique"),
		hhi=("share_pct", lambda shares: (shares ** 2).sum()),
		top3_share_pct=("share_pct", lambda shares: shares.nlargest(3).sum()),
	).reset_index()
	# Plot HHI and top-three share over time to show changes in sourcing concentration.
	fig_concentration = px.line(
		concentration, x="year", y=["hhi", "top3_share_pct"], markers=True,
		title="U.S. crude oil and petroleum import sourcing concentration",
		labels={"year": "Year", "value": "Percent / HHI points", "variable": "Metric"},
	)
	fig_concentration.update_layout(legend_title_text="HHI is on the 0–10,000 scale")
	# Animate imports by country of origin, using ISO-3 codes for complete map coverage.
	map_frame = frame.loc[frame["iso_alpha"].str.fullmatch(r"[A-Z]{3}")]
	fig_map = px.choropleth(
		map_frame, locations="iso_alpha", locationmode="ISO-3", color="imports", hover_name="country",
		animation_frame="year", color_continuous_scale="Blues",
		title="U.S. crude oil and petroleum imports by country of origin",
		labels={"imports": "Annual imports (thousand barrels)"},
	)
	fig_map.update_geos(showframe=False, showcoastlines=True)
	# Print the latest partner ranking and return source data and figures for further inspection.
	latest_year = frame["year"].max()
	latest_ranking = frame.loc[frame["year"] == latest_year].nlargest(max(1, top_n), "imports")
	print(f"Latest year: {latest_year}; product: crude oil and petroleum products (MBBL)")
	print(latest_ranking[["country", "imports", "share_pct"]].to_string(index=False))
	return {"annual_country_imports": frame, "concentration": concentration, "latest_ranking": latest_ranking,
		"concentration_figure": fig_concentration, "animated_map": fig_map}


if __name__ == "__main__":  # Fetch data and display the interactive figures when run directly.
	result = analyze_us_petroleum_imports()
	result["concentration_figure"].show()
	result["animated_map"].show()
