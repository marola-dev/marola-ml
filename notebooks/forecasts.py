"""Marola MLflow REST client for a trusted local endpoint or SSH tunnel."""

import json
import math
import re
import sys
from datetime import date
from time import time_ns
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def errors(pairs, circular=False):
    """Pairs are (forecast, observation) at matching stations and valid times."""
    residuals = [pred - obs for pred, obs in pairs]
    if not residuals or not all(map(math.isfinite, residuals)):
        raise ValueError("Expected finite matched observations")
    if circular:
        residuals = [(x + 180) % 360 - 180 for x in residuals]
    n = len(residuals)
    return dict(
        count=n,
        bias=sum(residuals) / n,
        mae=sum(map(abs, residuals)) / n,
        rmse=math.sqrt(sum(x * x for x in residuals) / n),
    )


def fields(run, key):
    return {item["key"]: item["value"] for item in run["data"].get(key, [])}


class Catalog:
    def __init__(self, uri="http://127.0.0.1:15000"):
        self.root = uri.rstrip("/") + "/api/2.0/mlflow/"

    def api(self, route, **body):
        data = None
        if route.endswith(("get-by-name", "/get")):
            route += "?" + urlencode(body)
        else:
            data = json.dumps(body, allow_nan=False).encode()
        request = Request(self.root + route, data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=30) as response:
            return json.load(response)

    def experiment(self, name, create=False):
        try:
            return self.api("experiments/get-by-name", experiment_name=name)["experiment"][
                "experiment_id"
            ]
        except HTTPError as exc:
            if exc.code != 404 or json.load(exc).get("error_code") != "RESOURCE_DOES_NOT_EXIST":
                raise
            if create:
                return self.api("experiments/create", name=name)["experiment_id"]
            return None

    def search(
        self, product, start=None, end=None, *, verification=False, status="FINISHED", **filters
    ):
        """Inclusive UTC model dates. Extra keyword arguments match forecast.* tags."""
        if product not in ("marola-wave", "marola-wind"):
            raise ValueError(product)
        experiment = self.experiment(product + ("-verification" if verification else ""))
        if experiment is None:
            return []
        terms = []
        if status:
            if status not in ("FINISHED", "FAILED", "RUNNING", "KILLED"):
                raise ValueError(status)
            terms.append(f"attributes.status = '{status}'")
        for key, value in filters.items():
            if not re.fullmatch(r"[a-z_]+", key) or not re.fullmatch(r"[\w.:-]+", str(value)):
                raise ValueError(key)
            terms.append(f"tags.`forecast.{key}` = '{value}'")
        query = dict(experiment_ids=[experiment], filter=" AND ".join(terms), max_results=100)
        rows = []
        while True:
            page = self.api("runs/search", **query)
            for run in page.get("runs", []):
                tags = fields(run, "tags")
                init = (
                    tags.get("forecast.run_init")
                    or fields(run, "params").get("run_init")
                    or tags.get("wave_cycle", "").split("/")[0]
                )
                if not init and (start or end):
                    continue
                day = init[:10] if init else ""
                if start and day < date.fromisoformat(start).isoformat():
                    continue
                if end and day > date.fromisoformat(end).isoformat():
                    continue
                rows.append(
                    dict(
                        run_id=run["info"]["run_id"],
                        status=run["info"]["status"],
                        init=init,
                        tags=tags,
                        metrics=fields(run, "metrics"),
                    )
                )
            if not page.get("next_page_token"):
                break
            query["page_token"] = page["next_page_token"]
        return sorted(rows, key=lambda row: row["init"] or "")

    def verify(
        self,
        run_id,
        pairs,
        *,
        station,
        lead_h,
        variable,
        unit,
        dataset,
        scorer,
        circular=False,
        evidence=None,
    ):
        """One immutable score per source and cohort. Version dataset/scorer on changes."""
        metrics = errors(pairs, circular)
        source = self.api("runs/get", run_id=run_id)["run"]
        tags = fields(source, "tags")
        if "forecast.product" not in tags:
            if tags.get("forecast.source") == "NOAA GFS 0.25°":
                tags.update(
                    {
                        "forecast.product": "marola-wind",
                        "forecast.grid": "0.25deg",
                        "forecast.domain": "regional",
                        "forecast.span": "32h",
                    }
                )
            elif tags.get("wave_cycle", "").endswith("/ww3-gpu/global-1deg"):
                tags.update(
                    {
                        "forecast.product": "marola-wave",
                        "forecast.grid": "1deg",
                        "forecast.domain": "global",
                        "forecast.span": "30d",
                        "forecast.run_init": tags["wave_cycle"].split("/")[0],
                    }
                )
            tags["forecast.kind"] = "operational-forecast"
            tags["forecast.cycle"] = "cycle" + str(int(tags["forecast.run_init"][11:13]) // 6 + 1)
        product = tags["forecast.product"]
        if source["info"]["status"] != "FINISHED" or source["info"][
            "experiment_id"
        ] != self.experiment(product):
            raise ValueError("Select a finished forecast")
        if type(lead_h) is not int or lead_h < 0:
            raise ValueError("Invalid lead")
        identity = dict(
            source_run=run_id,
            station=station,
            lead_h=str(lead_h),
            variable=variable,
            unit=unit,
            dataset=dataset,
            scorer=scorer,
            mode="angular" if circular else "linear",
        )
        previous = self.search(product, verification=True, **identity)
        if previous:
            if len(previous) != 1 or previous[0]["metrics"] != metrics:
                raise ValueError("Conflicting scores. Check versions and duplicate runs.")
            return previous[0]["run_id"]
        metadata = {
            key: tags[key]
            for key in (
                "forecast.product",
                "forecast.run_init",
                "forecast.grid",
                "forecast.span",
                "forecast.cycle",
                "forecast.kind",
                "forecast.domain",
            )
        }
        metadata.update({"forecast." + key: value for key, value in identity.items()})
        metadata.update({"match." + key: value for key, value in (evidence or {}).items()})
        experiment = self.experiment(product + "-verification", create=True)
        now = time_ns() // 1000000
        run = self.api(
            "runs/create",
            experiment_id=experiment,
            start_time=now,
            run_name=f"{tags['forecast.run_init']}-{station}-{variable}-{lead_h}h",
            tags=[dict(key=k, value=v) for k, v in metadata.items()],
        )["run"]
        identifier = run["info"]["run_id"]
        try:
            self.api(
                "runs/log-batch",
                run_id=identifier,
                metrics=[
                    dict(key=k, value=v, timestamp=now, step=lead_h) for k, v in metrics.items()
                ],
            )
        except Exception:
            self.api(
                "runs/update", run_id=identifier, status="FAILED", end_time=time_ns() // 1000000
            )
            raise
        self.api("runs/update", run_id=identifier, status="FINISHED", end_time=time_ns() // 1000000)
        return identifier


def self_test():
    assert errors([(3, 1), (1, 2)]) == dict(count=2, bias=0.5, mae=1.5, rmse=math.sqrt(2.5))
    assert errors([(359, 1)], circular=True)["bias"] == -2


if __name__ == "__main__" and sys.argv[1:] == ["--self-test"]:
    self_test()
