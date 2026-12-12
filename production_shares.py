#!.venv/bin/python -i

import main  # Use the project EIA client for international production records.
import numpy as np  # Calculate cumulative production shares for the concentration curve.
import matplotlib.pyplot as plt  # Draw and save the country ranking figure.


def plot_global_crude_production_shares(start="2010", end="2026", top_n=10):
	"""Step 4: rank countries by crude production and show market concentration."""
	# Fetch international crude-oil production in consistent thousand-barrel-per-day units.
	rows = main.fetch_EIA_entries("international/data", **{
		"frequency": "annual",  # Use annual output to include country reporting.
		"data[0]": "value",  # Request the numeric production observations.
		"facets[productId][]": "57",  # Select crude oil including lease condensate.
		"facets[activityId][]": "1",  # Select production rather than imports or exports.
		"facets[unit][]": "TBPD",  # Hold physical units constant across countries.
		"start": start,  # Use the requested starting year.
		"end": end,  # Use the requested ending year.
		"sort[0][column]": "period",  # Sort by annual period.
		"sort[0][direction]": "desc",  # Make the newest year available first.
		"length": 5000,  # Request enough rows for countries and the world total.
	})
	# Find the latest year returned by this particular EIA table.
	latest_year = max((row["period"] for row in rows), default=None)
	# Reject an empty response before calculating country shares.
	if latest_year is None:
		raise ValueError("EIA returned no international crude-production observations")
	# Keep only country records for that year, excluding regional aggregates.
	country_rows = [row for row in rows if row["period"] == latest_year and row.get("countryRegionTypeId") == "c"]
	# Parse valid country production values and keep the country labels.
	countries = {}
	for row in country_rows:
		try:
			countries[row["countryRegionName"]] = float(row["value"])
		except (KeyError, TypeError, ValueError):
			continue
	# Locate EIA's world production total to calculate shares consistently.
	world_row = next((row for row in rows if row["period"] == latest_year and row.get("countryRegionId") == "WORL"), None)
	# Use the reported world total when available; otherwise use the sum of country observations.
	try:
		world_total = float(world_row["value"]) if world_row else sum(countries.values())
	except (KeyError, TypeError, ValueError):
		world_total = sum(countries.values())
	# Ensure the denominator and the country observations can support a share calculation.
	if not countries or world_total <= 0:
		raise ValueError("EIA returned no valid country production values or world total")
	# Sort countries from highest output to lowest output.
	ranked = sorted(countries.items(), key=lambda item: item[1], reverse=True)
	# Convert production into percentage shares of world production.
	shares = [(country, value / world_total * 100) for country, value in ranked]
	# Select at most the requested number of producers for the bar chart.
	top = shares[:max(1, top_n)]
	# Calculate the top-five aggregate share for the chart annotation.
	top_five_share = sum(share for _country, share in shares[:5])
	# Calculate HHI as the sum of squared percentage shares; source: DOJ HHI definition.
	# Formula reference: https://www.justice.gov/atr/herfindahl-hirschman-index
	hhi = sum(share ** 2 for _country, share in shares)
	# Build a cumulative curve showing how quickly production accumulates across ranked countries.
	cumulative_share = np.cumsum([share for _country, share in shares])
	# Express the x-axis as cumulative percentage of countries.
	country_percent = np.arange(1, len(shares) + 1) / len(shares) * 100
	# Create a rank plot and a cumulative concentration plot.
	fig, axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1.2, 1]})
	# Draw the largest producers with the largest producer at the bottom of the horizontal list.
	axes[0].barh([item[0] for item in top][::-1], [item[1] for item in top][::-1], color="tab:blue")
	# Label the quantity and include the year and concentration summaries.
	axes[0].set_xlabel("Share of world crude production (%)")
	axes[0].set_title(f"Top {len(top)} producers, {latest_year}")
	axes[0].text(0.03, 0.97, f"Top-five share: {top_five_share:.1f}%\nCountry HHI: {hhi:.0f}", transform=axes[0].transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})  # Keep summary statistics readable over the bars.
	# Plot cumulative production against cumulative country count to visualize concentration.
	axes[1].plot(country_percent, cumulative_share, color="tab:orange", linewidth=2, label="Observed cumulative share")
	# Add the equality reference line for an evenly distributed production benchmark.
	axes[1].plot([0, 100], [0, 100], color="gray", linestyle="--", label="Equal-share reference")
	# Explain that this curve is a descriptive distribution check.
	axes[1].set_xlabel("Cumulative share of producing countries (%)")
	axes[1].set_ylabel("Cumulative share of world production (%)")
	axes[1].set_title("Production concentration curve")
	# Use the same percentage scale on both axes and show light grid lines.
	axes[1].set_xlim(0, 100)
	axes[1].set_ylim(0, 100)
	axes[1].grid(True, alpha=0.25)
	axes[1].legend(loc="upper left")
	# Tighten the figure and save it using the requested output name.
	fig.tight_layout()
	fig.savefig("window.png", dpi=300, bbox_inches="tight")
	# Return the completed figure for interactive inspection.
	return fig


if __name__ == "__main__":  # Run this module's Step 4 figure when launched as a script.
	plot_global_crude_production_shares()  # The -i shebang then leaves the interpreter available.
