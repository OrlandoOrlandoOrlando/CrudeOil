#!.venv/bin/python -i

import atexit
import requests
import argparse
import requests
import sqlite3
import json
import time

parser = argparse.ArgumentParser()
parser.add_argument("path_to_env")
args = parser.parse_args()
database_con = sqlite3.connect("megadatabase")

def parse_env(path_to_env):
	with open(path_to_env) as env:
		return {
			key.strip(): value.strip()
			for key, _, value in (
				pair.partition("=") for pair in env if not pair.strip().startswith("#")
			)
		}
env = parse_env(args.path_to_env)

def fetch_EIA_data(route, **query_params):
	"""Spits out python dicts for the Json responses"""
	response = recall_http_response(route, query_params)
	if response is not None:
		return response

	url = "https://api.eia.gov/v2/"
	url += route
	response = requests.get(url, params={"api_key": env["EIA_API_KEY"], **query_params})

	try:
		response.raise_for_status()
	except requests.HTTPError as exception:
		exception.args = (str(exception).replace(env["EIA_API_KEY"], "REDACTED"),)
		raise

	data = response.json()
	store_http_response(route, query_params, data)
	return data

def fetch_EIA_entries(route, **query_params):
	"""Uses length and offset to paginate entries and return an array"""

	entries = []
	start_time = time.monotonic()
	offset = 0
	length = 5000
	query_params["length"] = length

	while True:
		if time.monotonic() - start_time > 30:
			raise TimeoutError("Took too long, longer than 30 seconds, to fetch EIA entries")

		query_params["offset"] = offset
		data = fetch_EIA_data(route, **query_params)["response"]["data"]
		if not data:
			break
		entries.extend(data)
		offset += length

	return entries

def test_EIA_server():
	response = requests.get("https://api.eia.gov/v2/petroleum/cons/wpsup/data", params = {
		"api_key": env["EIA_API_KEY"],
		"frequency": "weekly",
		"data[0]": "value",
		"facets[series][]": "WRPUPUS2",
		"length": 1
	}, timeout = 15)

	if (response.status_code >= 500):
		print(response.text)

def init_database():
	database_con.execute("""
		CREATE TABLE IF NOT EXISTS http_response_cache (
			url TEXT,
			params TEXT,
			response TEXT,
			PRIMARY KEY (url, params)
		)
	""")
init_database()

def store_http_response(route, params, response):
	params = json.dumps(params, sort_keys=True)
	response = json.dumps(response)

	database_con.execute("""
		INSERT OR REPLACE INTO http_response_cache (url, params, response)
		VALUES (?, ?, ?)
	""", (route, params, response))

	database_con.execute("""
		DELETE FROM http_response_cache
		WHERE rowid NOT IN (
			SELECT rowid FROM http_response_cache
			ORDER BY rowid DESC
			LIMIT 100
		)
	""")

def recall_http_response(route, params):
	params = json.dumps(params, sort_keys=True)
	result = database_con.execute("""
		SELECT response FROM http_response_cache
		WHERE url = ? AND params = ?
	""", (route, params)).fetchone()

	return json.loads(result[0]) if result else None

def commit_and_close_database():
	database_con.commit()
	database_con.close()

def test_database():
	route = "petroleum/sum/sndw"
	params = {
		"frequency": "weekly",
		"data[0]": "value",
		"start": "2026-01-01",
		"end": "2026-01-07",
		"sort[0][column]": "period",
		"sort[0][direction]": "asc"
	}

	response = fetch_EIA_data(route, **params)
	store_http_response(route, params, response)
	assert response == recall_http_response(route, params)

def cleanup():
	commit_and_close_database()

atexit.register(cleanup)