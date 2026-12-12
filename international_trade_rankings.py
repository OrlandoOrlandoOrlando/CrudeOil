#!.venv/bin/python -i

import main  # Reuse the configured EIA client and the SQLite response cache.
import requests  # Catch network/API failures without printing a URL containing a key.
import matplotlib.pyplot as plt  # Draw and save the import/export rankings.


def plot_international_crude_trade_rankings(start="1980", end="2026", top_n=10):
	"""Rank countries by their latest annual crude-oil import and export volumes."""
	# Request one annual international activity from EIA and return country rows by year.
	def fetch_activity(activity_id):
		# Query one activity using crude oil and a consistent thousand-barrel/day unit.
		try:
			query = {
				"frequency": "annual",  # Request yearly values rather than monthly observations.
				"data[0]": "value",  # Request the activity's numeric volume.
				"facets[productId][]": "57",  # Select crude oil including lease condensate.
				"facets[activityId][]": activity_id,  # Select import or export activity.
				"facets[unit][]": "TBPD",  # Keep all countries in thousand barrels per day.
				"start": start,  # Use the caller's beginning year.
				"end": end,  # Use the caller's ending year.
				"sort[0][column]": "period",  # Sort observations by annual period.
				"sort[0][direction]": "desc",  # Request the latest years first.
				"length": 5000,  # Country data fit on a single EIA response page.
				"offset": 0,  # Avoid a second empty-page request.
			}
			response = requests.get("https://api.eia.gov/v2/international/data", params={"api_key": main.env["EIA_API_KEY"], **query}, timeout=(5, 25))
			response.raise_for_status()
			response = response.json()
		except requests.RequestException:
			raise RuntimeError("EIA international request failed; check connectivity and API query facets") from None
		# Read the single response page and collect numeric country-level records by year.
		rows = response.get("response", {}).get("data", [])
		country_values = {}
		for row in rows:
			if row.get("countryRegionTypeId") != "c":
				continue
			if row.get("value") in (None, "NA", ""):
				continue
			try:
				country_values.setdefault(row["period"], {})[row["countryRegionName"]] = float(row["value"])
			except (KeyError, TypeError, ValueError):
				continue
		return country_values
	# EIA's international petroleum data describes annual country imports and exports.
	# Data catalog and coverage: https://www.eia.gov/international/data/
	# Activity identifiers 3 and 4 mean imports and exports, respectively.
	imports_by_year = fetch_activity("3")
	exports_by_year = fetch_activity("4")
	# Find the latest year with country-level values for each trade category.
	latest_import_year = max(imports_by_year, default=None)
	latest_export_year = max(exports_by_year, default=None)
	if latest_import_year is None or latest_export_year is None:
		raise ValueError("EIA returned no annual country-level crude import/export observations")
	# Count numeric country observations to detect the recent sparse-coverage years.
	import_counts = {year: len(values) for year, values in imports_by_year.items()}
	export_counts = {year: len(values) for year, values in exports_by_year.items()}
	# Require at least 80% of maximum country coverage in each activity before ranking.
	import_minimum = max(1, int(max(import_counts.values()) * 0.8 + 0.999))
	export_minimum = max(1, int(max(export_counts.values()) * 0.8 + 0.999))
	broad_years = [year for year in set(imports_by_year) & set(exports_by_year) if import_counts[year] >= import_minimum and export_counts[year] >= export_minimum]
	if not broad_years:
		raise ValueError("EIA returned no common year with broad country coverage")
	# Select the latest year with broad coverage instead of a sparse partial-year cohort.
	import_year = max(broad_years)
	export_year = import_year
	# Locate the latest nonmissing observation for major countries to document omissions.
	def latest_country_value(data_by_year, country):
		observations = [(year, values[country]) for year, values in data_by_year.items() if country in values]
		return max(observations, key=lambda item: item[0]) if observations else None
	# Audit countries expected to be important in crude oil trade against the latest raw year.
	major_exporters = ("Saudi Arabia", "Russia", "Iraq", "United Arab Emirates", "Iran")
	missing_latest_exporters = [country for country in major_exporters if country not in exports_by_year.get(latest_export_year, {})]
	saudi_last_export = latest_country_value(exports_by_year, "Saudi Arabia")
	china_last_import = latest_country_value(imports_by_year, "China")
	india_last_import = latest_country_value(imports_by_year, "India")
	# Rank each country's value in the selected broad-coverage year.
	import_ranking = sorted(imports_by_year[import_year].items(), key=lambda item: item[1], reverse=True)[:max(1, top_n)]
	export_ranking = sorted(exports_by_year[export_year].items(), key=lambda item: item[1], reverse=True)[:max(1, top_n)]
	# Create comparable horizontal bar charts for the two international trade directions.
	fig, axes = plt.subplots(1, 2, figsize=(15, 8))
	# Reverse the lists so the largest bar appears at the top of each chart.
	imports_ordered = import_ranking[::-1]
	exports_ordered = export_ranking[::-1]
	# Plot the ten largest crude importers in the latest available import year.
	axes[0].barh([country for country, _value in imports_ordered], [value for _country, value in imports_ordered], color="tab:blue")
	axes[0].set_title(f"Top {len(import_ranking)} crude importers, {import_year}")
	axes[0].set_xlabel("Crude oil imports (thousand barrels per day)")
	# Plot the ten largest crude exporters in the latest available export year.
	axes[1].barh([country for country, _value in exports_ordered], [value for _country, value in exports_ordered], color="tab:orange")
	axes[1].set_title(f"Top {len(export_ranking)} crude exporters, {export_year}")
	axes[1].set_xlabel("Crude oil exports (thousand barrels per day)")
	# Add light grids and value labels to make country rankings easy to compare.
	for axis, ranking in zip(axes, (imports_ordered, exports_ordered)):
		axis.grid(axis="x", alpha=0.25)
		axis.set_xlim(0, max(value for _country, value in ranking) * 1.12)
		for index, (_country, value) in enumerate(ranking):
			axis.text(value, index, f" {value:,.0f}", va="center", fontsize=9)
	# Explain the common year, coverage rule, and omitted notable countries on the figure.
	fig.suptitle(f"International crude oil trade by country (EIA annual data; TBPD; {import_year})")
	coverage_note = f"Rankings use the latest broad-coverage year: {import_year} ({import_counts[import_year]} import and {export_counts[export_year]} export countries).\n"
	coverage_note += f"The raw latest year is {latest_import_year}/{latest_export_year}, but only {import_counts[latest_import_year]}/{export_counts[latest_export_year]} country values are reported."
	if missing_latest_exporters:
		coverage_note += f" Missing latest-year exporters: {', '.join(missing_latest_exporters)}."
	if saudi_last_export:
		coverage_note += f" Saudi Arabia last reported {saudi_last_export[1]:,.1f} TBPD in {saudi_last_export[0]}."
	if china_last_import and india_last_import:
		coverage_note += f" China and India last reported imports of {china_last_import[1]:,.1f} and {india_last_import[1]:,.1f} TBPD in {china_last_import[0]} and {india_last_import[0]}."
	fig.text(0.02, 0.015, coverage_note, ha="left", va="bottom", fontsize=9, wrap=True)
	fig.tight_layout(rect=(0, 0.09, 1, 0.94))
	# Save the figure with the same filename used by the other interactive analysis modules.
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	# Return rankings along with the figure so they are inspectable in the interactive session.
	# Print the coverage audit so omitted major countries are visible in terminal runs too.
	print(coverage_note.replace("\n", " "))
	return {"imports": (import_year, import_ranking), "exports": (export_year, export_ranking), "coverage": coverage_note, "figure": fig}


if __name__ == "__main__":  # Allow `./international_trade_rankings.py .env` to run interactively.
	plot_international_crude_trade_rankings()  # Draw both rankings before opening the -i prompt.
