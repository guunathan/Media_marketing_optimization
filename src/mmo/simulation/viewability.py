from __future__ import annotations

import io
import time

import numpy as np
import pandas as pd
import requests

VW_CHANNELS = {"Facebook": "FB", "Instagram": "IG", "TikTok": "TT", "YouTube": "YT"}

VW_VIEWABILITY = {"Facebook": 0.7, "Instagram": 0.7, "TikTok": 0.71, "YouTube": 0.71}

_VW_QUERIES = {
    "device_type": "&device=Desktop%20vs%20Mobile%20vs%20Tablet&device_hidden=desktop%2Bmobile%2Btablet&statType_hidden=comparison&statType=Platform%20Comparison",
    "os_mobile": "&device=Mobile&device_hidden=mobile&statType_hidden=os_combined&statType=Operating%20System",
    "os_desktop": "&device=Desktop&device_hidden=desktop&statType_hidden=os_combined&statType=Operating%20System",
    "os_tablet": "&device=Tablet&device_hidden=tablet&statType_hidden=os_combined&statType=Operating%20System",
}

_VW_PAGE = {
    "device_type": "https://gs.statcounter.com/platform-market-share/desktop-mobile-tablet/thailand",
    "os_mobile": "https://gs.statcounter.com/os-market-share/mobile/thailand",
    "os_desktop": "https://gs.statcounter.com/os-market-share/desktop/thailand",
    "os_tablet": "https://gs.statcounter.com/os-market-share/tablet/thailand",
}

_VW_OS_MAP = {"Android": "Android", "iOS": "iOS", "Windows": "Windows", "OS X": "macOS", "macOS": "macOS"}


def build(ns: dict) -> dict:
    result = ns.get("result")
    VW_FROM, VW_TO = ("2015-01", "2025-12")
    _VW_BASE = f"https://gs.statcounter.com/chart.php?region_hidden=TH&granularity=monthly&region=Thailand&fromInt={VW_FROM.replace('-', '')}&toInt={VW_TO.replace('-', '')}&fromMonthYear={VW_FROM}&toMonthYear={VW_TO}&csv=1"

    def _vw_fetch(dim):
        r = requests.get(
            _VW_BASE + _VW_QUERIES[dim],
            headers={"User-Agent": "Mozilla/5.0 (compatible; colab-research-notebook)"},
            timeout=60,
        )
        r.raise_for_status()
        t = pd.read_csv(io.StringIO(r.text))
        if "Date" not in t or t.shape[1] < 2:
            raise ValueError(f"StatCounter {dim}: unexpected CSV layout {t.shape}")
        return t.melt(id_vars="Date", var_name="category", value_name="share_pct").assign(
            dimension=dim, source_url=_VW_PAGE[dim]
        )

    _vw_raw = []
    for _dim in _VW_QUERIES:
        _vw_raw.append(_vw_fetch(_dim))
        time.sleep(1.0)
    statcounter_th_monthly_df = pd.concat(_vw_raw, ignore_index=True)
    statcounter_th_monthly_df["month"] = pd.to_datetime(statcounter_th_monthly_df["Date"] + "-01")
    statcounter_th_monthly_df = statcounter_th_monthly_df.drop(columns="Date")[
        ["month", "dimension", "category", "share_pct", "source_url"]
    ]
    viewability_benchmark_df = pd.DataFrame(
        [
            (
                "WordStream",
                "native_display",
                70.0,
                "2025-07..2026-06",
                "USA TODAY Network, ใช้กับ Facebook/Instagram",
                "https://www.wordstream.com/blog/display-video-ads-benchmarks",
            ),
            (
                "WordStream",
                "video",
                71.0,
                "2025-07..2026-06",
                "USA TODAY Network, ใช้กับ TikTok/YouTube",
                "https://www.wordstream.com/blog/display-video-ads-benchmarks",
            ),
            (
                "WordStream",
                "high_impact_display",
                62.0,
                "2025-07..2026-06",
                "เก็บไว้เทียบ",
                "https://www.wordstream.com/blog/display-video-ads-benchmarks",
            ),
            (
                "IAS MQR 21st",
                "display_apac",
                63.4,
                "2025",
                "เก็บไว้เทียบ",
                "https://iabhongkong.com/sites/default/files/2026-07/GLB_MQR_21st_Edition_IAS.pdf",
            ),
            (
                "IAS MQR 21st",
                "video_apac",
                80.2,
                "2025",
                "เก็บไว้เทียบ",
                "https://iabhongkong.com/sites/default/files/2026-07/GLB_MQR_21st_Edition_IAS.pdf",
            ),
        ],
        columns=["source", "metric", "viewability_pct", "period", "note", "source_url"],
    )
    _s = statcounter_th_monthly_df.copy()
    _dev = _s[_s["dimension"] == "device_type"].rename(columns={"category": "device_type", "share_pct": "device_pct"})
    _dev["device_type"] = _dev["device_type"].str.lower()
    _dev["device_share"] = _dev["device_pct"] / _dev.groupby("month")["device_pct"].transform("sum")
    _os = _s[_s["dimension"].str.startswith("os_")].copy()
    _os["device_type"] = _os["dimension"].str.replace("os_", "", regex=False)
    _os["os"] = _os["category"].map(_VW_OS_MAP).fillna("Other")
    _os = _os.groupby(["month", "device_type", "os"], as_index=False)["share_pct"].sum()
    _os["os_share"] = _os["share_pct"] / _os.groupby(["month", "device_type"])["share_pct"].transform("sum")
    _mix = _os.merge(_dev[["month", "device_type", "device_share"]], on=["month", "device_type"], how="inner")
    _mix["mix_share"] = _mix["device_share"] * _mix["os_share"]
    _mix = _mix[_mix["mix_share"] > 0][["month", "device_type", "os", "device_share", "os_share", "mix_share"]]
    _vw_src = result.df.reset_index() if result.df.index.name in ("date", "week_start") else result.df.copy()
    _vw_src["date"] = pd.to_datetime(_vw_src["date"])
    _vw_ch = []
    for _c, _code in VW_CHANNELS.items():
        _p = pd.DataFrame(
            {
                "date": _vw_src["date"],
                "channel": _c,
                "channel_code": _code,
                "impressions": _vw_src[f"{_c}_impressions"].astype(float),
            }
        ).dropna(subset=["impressions"])
        _p["viewability_rate"] = VW_VIEWABILITY[_c]
        _vw_ch.append(_p)
    _vw_ch = pd.concat(_vw_ch, ignore_index=True)
    _vw_ch["viewable_impressions"] = np.round(_vw_ch["impressions"] * _vw_ch["viewability_rate"])
    _vw_ch["month"] = _vw_ch["date"].dt.to_period("M").dt.to_timestamp()
    _vw = _vw_ch.merge(_mix, on="month", how="left")
    _vw["impressions_split"] = (_vw["impressions"] * _vw["mix_share"]).round(2)
    _vw["viewable_impressions_split"] = (_vw["viewable_impressions"] * _vw["mix_share"]).round(2)
    _vw["placement"] = np.nan
    _vw["placement_note"] = "NO_PUBLIC_PLACEMENT_DATA"
    _vw["share_source"] = "STATCOUNTER_TH_MONTHLY"
    _vw["is_imputed"] = 1
    device_os_daily_df = (
        _vw.drop(columns="month").sort_values(["date", "channel", "device_type", "os"]).reset_index(drop=True)
    )
    _g = device_os_daily_df
    device_os_channel_daily_df = (
        _vw_ch.drop(columns="month")
        .merge(
            _g[_g["device_type"] == "mobile"]
            .groupby(["date", "channel"])["mix_share"]
            .sum()
            .rename("mobile_share")
            .reset_index(),
            on=["date", "channel"],
            how="left",
        )
        .merge(
            _g[_g["os"] == "iOS"].groupby(["date", "channel"])["mix_share"].sum().rename("ios_share").reset_index(),
            on=["date", "channel"],
            how="left",
        )
        .merge(
            _g[_g["os"] == "Android"]
            .groupby(["date", "channel"])["mix_share"]
            .sum()
            .rename("android_share")
            .reset_index(),
            on=["date", "channel"],
            how="left",
        )
    )
    device_os_channel_daily_df["placement"] = np.nan
    device_os_channel_daily_df["is_imputed"] = 1
    return {
        "VW_CHANNELS": VW_CHANNELS,
        "VW_VIEWABILITY": VW_VIEWABILITY,
        "VW_FROM": VW_FROM,
        "VW_TO": VW_TO,
        "statcounter_th_monthly_df": statcounter_th_monthly_df,
        "viewability_benchmark_df": viewability_benchmark_df,
        "device_os_daily_df": device_os_daily_df,
        "device_os_channel_daily_df": device_os_channel_daily_df,
    }
