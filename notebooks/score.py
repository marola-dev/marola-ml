"""Hourly NDBC verification. Run a single writer on the MLflow host."""

import json
import math
import os
import sys
import traceback
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.request import urlopen

from forecasts import Catalog

# Fixed Atlantic stations from NDBC latest_obs. PIRATA 31003 is offshore Brazil.
STATIONS = {"31003": (-8.0, -30.0), "41009": (28.508, -80.185), "41004": (32.502, -79.099)}
DATASET = "ndbc-realtime2"
SCORER = "nearest-v1"


def observations(lines):
    matches = {}
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        row = line.split()
        stamp = datetime(*map(int, row[:5]), tzinfo=UTC)
        hour = (stamp + timedelta(minutes=30)).replace(minute=0)
        delta = abs((stamp - hour).total_seconds())
        if delta > 1200:
            continue
        for variable, column in (("hs", 8), ("wind_speed", 6)):
            if row[column] == "MM":
                continue
            value = float(row[column])
            key = (hour, variable)
            if 0 <= value < 99 and (key not in matches or delta < matches[key][0]):
                matches[key] = (delta, stamp, value)
    return matches


def sample(grid, step, lat, lon, variable):
    x = round(((lon - grid["lon0"]) % 360) / grid["dx"])
    y = round((lat - grid["lat0"]) / grid["dy"])
    if grid["nx"] * grid["dx"] == 360:
        x %= grid["nx"]
    if not (0 <= x < grid["nx"] and 0 <= y < grid["ny"]):
        return None
    i = y * grid["nx"] + x
    if variable == "hs":
        height = step["hs_cm"][i]
        return height / 100 if height is not None and height >= 0 else None
    u, v = step["u10_cms"][i], step["v10_cms"][i]
    return None if None in (u, v) else math.hypot(u, v) / 100


def score(catalog, product, run, buoys, now, completed):
    wave = product == "marola-wave"
    variable, unit = ("hs", "m") if wave else ("wind_speed", "mps")
    source = run["run_id"]
    if wave:
        key = run["tags"].get("wave_cycle", "")
        if "/ww3-gpu/global-" not in key or ".." in key or key.startswith("/"):
            return
        folder = Path(os.getenv("WAVE_ROOT", "/var/lib/marola-waves/global")) / key
        if not (folder / "index.json").exists():
            print("No local cycle", key)
            return
        doc = json.loads((folder / "index.json").read_bytes())
    else:
        uri = catalog.api("runs/get", run_id=source)["run"]["info"]["artifact_uri"]
        path = uri.removeprefix("mlflow-artifacts:/")
        with urlopen(
            catalog.root.replace("/mlflow/", "/mlflow-artifacts/artifacts/")
            + path
            + "/latest.json",
            timeout=60,
        ) as response:
            doc = json.load(response)
    init = datetime.fromisoformat(doc["run_init"])
    grid = doc["grid"]
    for step in doc["steps"]:
        valid = datetime.fromisoformat(step["valid_time"])
        lead = step["lead_h"]
        if valid != init + timedelta(hours=lead):
            raise ValueError("Inconsistent lead time")
        if valid > now - timedelta(hours=2):
            continue
        field = None
        for station, records in buoys.items():
            if (source, station, str(lead)) in completed or (valid, variable) not in records:
                continue
            if field is None:
                field = (
                    json.loads((folder / Path(step["file"]).name).read_bytes()) if wave else step
                )
            prediction = sample(grid, field, *STATIONS[station], variable)
            if prediction is None:
                continue
            _, stamp, obs = records[valid, variable]
            identifier = catalog.verify(
                source,
                [(prediction, obs)],
                station=station,
                lead_h=lead,
                variable=variable,
                unit=unit,
                dataset=DATASET,
                scorer=SCORER,
                evidence=dict(
                    observed_at=stamp.isoformat(),
                    valid_at=valid.isoformat(),
                    observed=str(obs),
                    predicted=str(prediction),
                ),
            )
            print(product, station, valid, identifier, flush=True)


def main():
    catalog = Catalog(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    now = datetime.now(UTC)
    buoys = {}
    failed = False
    for station in STATIONS:
        try:
            with urlopen(
                f"https://www.ndbc.noaa.gov/data/realtime2/{station}.txt", timeout=45
            ) as response:
                buoys[station] = observations(response.read().decode().splitlines())
            if not buoys[station]:
                raise ValueError(f"No observations for {station}")
        except Exception:
            traceback.print_exc()
            failed = True
    for product in ("marola-wind", "marola-wave"):
        start = (now - timedelta(days=33)).date().isoformat()
        scores = catalog.search(product, start, verification=True, dataset=DATASET, scorer=SCORER)
        completed = {
            tuple(row["tags"]["forecast." + k] for k in ("source_run", "station", "lead_h"))
            for row in scores
        }
        for run in catalog.search(product, start):
            try:
                score(catalog, product, run, buoys, now, completed)
            except Exception:
                traceback.print_exc()
                failed = True
    return int(failed)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        data = observations(["2026 12 01 00 20 100 5 8 1.2", "2026 12 01 00 00 MM 4 MM MM"])
        assert sorted(v[2] for v in data.values()) == [1.2, 4]
        assert (
            sample(
                dict(nx=360, ny=1, lon0=0, lat0=0, dx=1, dy=1),
                dict(hs_cm=[None] * 359 + [123]),
                0,
                -1,
                "hs",
            )
            == 1.23
        )
    else:
        sys.exit(main())
