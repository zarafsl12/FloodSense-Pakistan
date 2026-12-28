"""Rebuild the bundled daily data. Internet required only for this script."""

from pathlib import Path
from time import sleep

import pandas as pd
import requests

sites = {"Sukkur": (27.705, 68.85), "Tarbela": (34.09, 72.70)}
sites.update(
    {
        "Kotri": (25.425, 68.275),
        "Taunsa": (30.525, 70.825),
        "Chashma": (32.425, 71.325),
        "Guddu": (28.425, 69.675),
    }
)


def download(name, lat, lon):
    params = dict(
        latitude=lat, longitude=lon, start_date="2015-01-01", end_date="2025-12-31"
    )
    frame = pd.DataFrame()
    for domain, endpoint, col in [
        ("flood-api", "flood", "river_discharge"),
        ("archive-api", "archive", "precipitation_sum"),
    ]:
        r = requests.get(
            f"https://{domain}.open-meteo.com/v1/{endpoint}",
            params={**params, "daily": col},
            timeout=60,
        )
        r.raise_for_status()
        j = r.json()
        print(name, col, j["latitude"], j["longitude"], flush=True)
        table = pd.DataFrame(j["daily"]).set_index("time")
        frame = frame.join(table, how="outer")
        if col == "river_discharge":
            frame["latitude"], frame["longitude"] = j["latitude"], j["longitude"]
        sleep(1)
    assert len(frame) == 4018 and not frame.isna().any().any()
    print(frame.describe().loc[["min", "max"]], flush=True)
    folder = Path(__file__).parent / "refreshed"
    folder.mkdir(exist_ok=True)
    frame.to_csv(folder / f"{name}.csv")


if __name__ == "__main__":
    for name, coords in sites.items():
        try:
            download(name, *coords)
        except Exception as error:
            print(name, error)
