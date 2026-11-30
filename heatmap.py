#!.venv/bin/python

import plotly.graph_objects as go

def create_map():
	go.Choropleth(
		locationmode="ISO-3",
		colorscale="Reds",
		colorbar_title="Imports Exports"
	)