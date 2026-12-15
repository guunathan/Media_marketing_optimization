from __future__ import annotations

import json

import numpy as np
import pandas as pd


class FakeResponse:
    def __init__(self, content: bytes = b"", status_code: int = 200, payload=None):
        self.content = content
        self.status_code = status_code
        self._payload = payload
        self.text = content.decode("utf-8", "replace") if content else json.dumps(payload or {})

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def get(self, url, params=None, **kwargs):
        self.calls.append((url, params))
        return self.handler(url, params or {})


def open_meteo_archive(params: dict) -> dict:
    days = pd.date_range(params["start_date"], params["end_date"], freq="D")
    hours = pd.date_range(days[0], days[-1] + pd.Timedelta(hours=23), freq="h")
    rng = np.random.default_rng(len(days))
    daily = {"time": days.strftime("%Y-%m-%d").tolist()}
    for v in params["daily"].split(","):
        if v in ("sunrise", "sunset"):
            daily[v] = (days + pd.Timedelta(hours=6 if v == "sunrise" else 18)).strftime("%Y-%m-%dT%H:%M").tolist()
        else:
            daily[v] = rng.normal(28, 2, len(days)).round(1).tolist()
    hourly = {"time": hours.strftime("%Y-%m-%dT%H:%M").tolist()}
    for v in params["hourly"].split(","):
        vals = rng.normal(28, 2, len(hours)).round(1)
        hourly[v] = [None if i % 997 == 0 else float(x) for i, x in enumerate(vals)]
    return {"latitude": 13.75, "longitude": 100.5, "timezone": params["timezone"], "daily_units": {},
            "hourly_units": {}, "daily": daily, "hourly": hourly}  # fmt: skip


def open_meteo_air(params: dict) -> dict:
    hours = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
    hours = hours[(hours.hour != 5) | (hours.day % 3 != 0)]
    hours = hours[~((hours.month == 3) & (hours.day == 10) & (hours.hour < 10))]
    rng = np.random.default_rng(1)
    vals = rng.gamma(4, 6, len(hours)).round(1)
    return {"latitude": 13.75, "longitude": 100.5,
            "hourly": {"time": hours.strftime("%Y-%m-%dT%H:%M").tolist(), "pm2_5": vals.tolist()}}  # fmt: skip


def pcd_csv(year: int, stations=("02T", "27T", "54T", "59T", "61T", "99X"), day_first=False) -> bytes:
    days = pd.date_range(f"{year}-01-01", f"{year}-03-31", freq="D")
    rng = np.random.default_rng(year)
    lines = ["Date," + ",".join(stations)]
    for i, d in enumerate(days):
        a, b = (d.day, d.month) if day_first else (d.month, d.day)
        vals = ["" if (i + j) % 11 == 0 else f"{x:.0f}" for j, x in enumerate(rng.gamma(4, 7, len(stations)))]
        lines.append(f"{a}/{b}/{d.year}," + ",".join(vals))
    lines.append(lines[-1])
    lines.append("หมายเหตุ,,,")
    return "\n".join(lines).encode("utf-8-sig")


def eppo_p09(years=(2014, 2015, 2016)) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    rows = [["title"] + [None] * 20, ["Table 9 retail prices"] + [None] * 20]
    months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    for y in years:
        for stat in ("MIN", "WT.AVG", "MAX"):
            rows.append([f"{y} ({stat})"] + list(rng.uniform(20, 40, 20).round(2)))
        for m in months:
            base = rng.uniform(20, 40, 20)
            rows.append([f"-{m}  (MIN)"] + list((base - 1).round(2)))
            rows.append(["(WT.AVG)"] + [None if k == 4 and y == 2014 else round(v, 2) for k, v in enumerate(base)])
            rows.append(["( MAX)"] + list((base + 1).round(2)))
            rows.append(["(MAX)"] + ["-" if k == 12 else round(v + 1, 2) for k, v in enumerate(base)])
    return pd.DataFrame(rows)


def wikimedia(url: str, params: dict) -> FakeResponse:
    from urllib.parse import unquote

    if "Temu" in url or "JD" in unquote(url) or "เจดี" in unquote(url):
        return FakeResponse(status_code=404)
    parts = url.split("/")
    if "per-article" in url:
        start, end = parts[-2], parts[-1]
        seed = sum(map(ord, unquote(parts[-5])))
        first = pd.Timestamp(start) + pd.Timedelta(days=seed % 900)
        days = pd.date_range(first, end, freq="D")
        days = days[days.day != 13]
        key, scale = "views", 50 + seed % 300
    elif "unique-devices" in url:
        days = pd.date_range(parts[-2], parts[-1], freq="D")[200:]
        key, scale = "devices", 90000
    elif "legacy" in url:
        days = pd.date_range(parts[-2][:8], parts[-1][:8], freq="D")
        key, scale = "count", 400000
    else:
        days = pd.date_range(parts[-2][:8], parts[-1][:8], freq="D")
        days = days[days.month != 2] if "mobile-app" in url else days
        key, scale = "views", 300000
    rng = np.random.default_rng(len(days))
    items = [{"timestamp": d.strftime("%Y%m%d") + "00", key: int(v)}
             for d, v in zip(days, rng.poisson(scale, len(days)), strict=True)]  # fmt: skip
    return FakeResponse(payload={"items": items})
