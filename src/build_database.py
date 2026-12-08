"""Build the SQLite database from cleaned CSVs and print example queries."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from indicators import INDICATORS, OUTPUT_DIR, RENEWABLE_ELECTRICITY, latest_decade

SCHEMA = """
CREATE TABLE IF NOT EXISTS countries (
    country_id TEXT PRIMARY KEY NOT NULL,
    country_name TEXT NOT NULL,
    region TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indicators (
    indicator_id TEXT PRIMARY KEY NOT NULL,
    indicator_name TEXT NOT NULL,
    unit TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observations (
    country_id TEXT NOT NULL REFERENCES countries(country_id),
    indicator_id TEXT NOT NULL REFERENCES indicators(indicator_id),
    year INTEGER NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (country_id, indicator_id, year)
);
"""


def load_observations(cleaned_dir):
    frames = [
        pd.read_csv(cleaned_dir / indicator.cleaned_file) for indicator in INDICATORS
    ]
    return latest_decade(pd.concat(frames, ignore_index=True))


def populate_database(connection, frame):
    countries = frame[["Country Code", "Country Name", "Region"]].drop_duplicates()
    indicators = frame[["Indicator Code", "Indicator Name", "Unit"]].drop_duplicates()
    observations = frame[["Country Code", "Indicator Code", "Year", "Value"]]

    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA)
    with connection:
        connection.execute("DELETE FROM observations")
        connection.execute("DELETE FROM countries")
        connection.execute("DELETE FROM indicators")
        connection.executemany(
            "INSERT INTO countries VALUES (?, ?, ?)",
            countries.itertuples(index=False, name=None),
        )
        connection.executemany(
            "INSERT INTO indicators VALUES (?, ?, ?)",
            indicators.itertuples(index=False, name=None),
        )
        connection.executemany(
            "INSERT INTO observations VALUES (?, ?, ?, ?)",
            observations.itertuples(index=False, name=None),
        )


def run_queries(connection):
    regional_averages = """
        SELECT c.region, o.indicator_id, AVG(o.value) AS avg_value
        FROM observations o
        JOIN countries c ON c.country_id = o.country_id
        GROUP BY c.region, o.indicator_id
        ORDER BY c.region, o.indicator_id
    """
    rolling_average = """
        SELECT indicator_id, year, value,
               AVG(value) OVER (
                   PARTITION BY indicator_id ORDER BY year
                   RANGE BETWEEN 9 PRECEDING AND CURRENT ROW
               ) AS rolling_10y
        FROM observations
        WHERE country_id = 'USA'
        ORDER BY indicator_id, year
    """
    european_renewables = """
        SELECT c.country_name, AVG(o.value) AS avg_share, COUNT(*) AS years_observed
        FROM observations o
        JOIN countries c ON c.country_id = o.country_id
        WHERE c.region = 'Europe' AND o.indicator_id = ?
        GROUP BY c.country_id, c.country_name
        ORDER BY avg_share {direction}, c.country_name
        LIMIT 10
    """

    print("\nRegional averages")
    print(pd.read_sql_query(regional_averages, connection).to_string(index=False))
    print("\nU.S. rolling 10-year averages")
    print(pd.read_sql_query(rolling_average, connection).to_string(index=False))
    for label, direction in (("Highest", "DESC"), ("Lowest", "ASC")):
        print(f"\n{label} average shares of non-hydro renewable electricity in Europe")
        print(
            pd.read_sql_query(
                european_renewables.format(direction=direction),
                connection,
                params=(RENEWABLE_ELECTRICITY.code,),
            ).to_string(index=False)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    frame = load_observations(args.output_dir / "cleaned_data")
    database_path = args.output_dir / "world_indicators.sqlite"
    with closing(sqlite3.connect(database_path)) as connection:
        populate_database(connection, frame)
        run_queries(connection)
    print(f"\nWrote {database_path}")


if __name__ == "__main__":
    main()
