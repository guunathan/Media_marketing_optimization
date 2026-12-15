import time as _gitime
import numpy as _ginp
import pandas as _gipd
import requests as _gireq

GI_START, GI_END = "2015-01-01", "2025-12-31"
GI_PROJECT = "th.wikipedia.org"
GI_UA = "ads-survey-colab/1.0 (personal research notebook; python-requests)"
GI_BASE = "https://wikimedia.org/api/rest_v1/metrics"
GI_ACCESS = {"all-access": "wiki_th_views", "desktop": "wiki_th_views_desktop",
             "mobile-web": "wiki_th_views_mobile_web", "mobile-app": "wiki_th_views_mobile_app"}

def _gi_get(url):
    for _try in range(4):
        r = _gireq.get(url, headers={"User-Agent": GI_UA}, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            _gitime.sleep(2 ** _try)
            continue
        if r.status_code == 404:
            return []
        r.raise_for_status()
        return r.json().get("items", [])
    r.raise_for_status()
    return []

_gi_parts = []
for _acc, _col in GI_ACCESS.items():
    _it = _gi_get(f"{GI_BASE}/pageviews/aggregate/{GI_PROJECT}/{_acc}/user/daily/2015070100/{GI_END.replace('-', '')}00")
    _d = _gipd.DataFrame(_it)
    if len(_d):
        _gi_parts.append(_gipd.DataFrame({"date": _gipd.to_datetime(_d["timestamp"].str[:8], format="%Y%m%d"),
                                          _col: _d["views"].astype("int64")}).set_index("date"))
    print(f"pageviews {_acc}: {len(_d):,} วัน")
    _gitime.sleep(0.2)

_it = _gi_get(f"{GI_BASE}/unique-devices/{GI_PROJECT}/all-sites/daily/{GI_START.replace('-', '')}/{GI_END.replace('-', '')}")
_d = _gipd.DataFrame(_it)
if len(_d):
    _gi_parts.append(_gipd.DataFrame({"date": _gipd.to_datetime(_d["timestamp"].str[:8], format="%Y%m%d"),
                                      "wiki_th_unique_devices": _d["devices"].astype("int64")}).set_index("date"))
print(f"unique-devices: {len(_d):,} วัน")
_gitime.sleep(0.2)

_it = _gi_get(f"{GI_BASE}/legacy/pagecounts/aggregate/{GI_PROJECT}/all-sites/daily/{GI_START.replace('-', '')}00/2016080100")
_d = _gipd.DataFrame(_it)
if len(_d):
    _gi_parts.append(_gipd.DataFrame({"date": _gipd.to_datetime(_d["timestamp"].str[:8], format="%Y%m%d"),
                                      "wiki_th_legacy_pagecounts": _d["count"].astype("int64")}).set_index("date"))
print(f"legacy pagecounts: {len(_d):,} วัน")

general_interest_daily_df = _gipd.DataFrame(index=_gipd.date_range(GI_START, GI_END, freq="D", name="date"))
for _p in _gi_parts:
    general_interest_daily_df = general_interest_daily_df.join(_p[~_p.index.duplicated()], how="left")
general_interest_daily_df = general_interest_daily_df.reindex(
    columns=list(GI_ACCESS.values()) + ["wiki_th_unique_devices", "wiki_th_legacy_pagecounts"]).reset_index()
_gi_v = general_interest_daily_df["wiki_th_views"]
general_interest_daily_df["wiki_th_mobile_share"] = ((general_interest_daily_df["wiki_th_views_mobile_web"]
                                                     + general_interest_daily_df["wiki_th_views_mobile_app"]) / _gi_v).round(4)
general_interest_daily_df["wiki_th_views_7d"] = _gi_v.rolling(7, min_periods=7).mean().round(0)
_gi_b = _gi_v[general_interest_daily_df["date"].dt.year == 2019].mean()
general_interest_daily_df["wiki_th_views_idx2019"] = (_gi_v / _gi_b * 100).round(2)
general_interest_daily_df["has_pageviews"] = _gi_v.notna().astype(int)
general_interest_daily_df["source"] = "Wikimedia REST API th.wikipedia.org (pageviews agent=user / unique-devices / legacy pagecounts)"
general_interest_daily_df["is_imputed"] = 0

print("general_interest_daily_df:", general_interest_daily_df.shape, general_interest_daily_df["date"].min().date(), "->",
      general_interest_daily_df["date"].max().date())
general_interest_daily_df.to_csv("general_interest_wiki_th_daily_2015_2025.csv", index=False)
general_interest_daily_df.assign(year=general_interest_daily_df["date"].dt.year).groupby("year").agg(
    days=("has_pageviews", "sum"), views_mean=("wiki_th_views", "mean"), mobile_share=("wiki_th_mobile_share", "mean"),
    devices_mean=("wiki_th_unique_devices", "mean"), legacy_mean=("wiki_th_legacy_pagecounts", "mean")).round(3)


import matplotlib.pyplot as plt
from IPython.display import display
_gq = general_interest_daily_df
_gq_num = ["wiki_th_views", "wiki_th_views_desktop", "wiki_th_views_mobile_web", "wiki_th_views_mobile_app",
           "wiki_th_unique_devices", "wiki_th_legacy_pagecounts", "wiki_th_mobile_share"]
print(f"=== general_interest_daily_df: {_gq.shape[0]:,} rows x {_gq.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_gq['date'].min().date()} -> {_gq['date'].max().date()} | วันหาย: "
      f"{len(_gipd.date_range(_gq['date'].min(), _gq['date'].max())) - _gq['date'].nunique()} | date ซ้ำ: {_gq['date'].duplicated().sum()}")
display(_gipd.DataFrame({
    "field_name": _gq.columns, "dtype": _gq.dtypes.astype(str).values, "n_unique": _gq.nunique().values,
    "n_null": _gq.isna().sum().values,
    "first_date": [_gq.loc[_gq[c].notna(), "date"].min().date() if _gq[c].notna().any() else None for c in _gq.columns],
    "last_date": [_gq.loc[_gq[c].notna(), "date"].max().date() if _gq[c].notna().any() else None for c in _gq.columns]}))
_gq_sum = _gq[["wiki_th_views_desktop", "wiki_th_views_mobile_web", "wiki_th_views_mobile_app"]].sum(axis=1, min_count=3)
_gq_ok = _gq["wiki_th_views"].notna() & _gq_sum.notna()
print("ตรวจ desktop + mobile-web + mobile-app = all-access: ต่างกัน",
      int((_gq.loc[_gq_ok, "wiki_th_views"] - _gq_sum[_gq_ok]).abs().gt(0).sum()), "วัน จาก", int(_gq_ok.sum()))
print("วันที่ยอดเป็น 0 หรือติดลบ:", int((_gq["wiki_th_views"] <= 0).sum()))
print("การกระจาย:")
display(_gq[_gq_num].describe(percentiles=[0.05, 0.5, 0.95]).T.round(3))
print("สรุปรายปี:")
display(_gq.assign(year=_gq["date"].dt.year).groupby("year").agg(
    days=("has_pageviews", "sum"), views_mean=("wiki_th_views", "mean"), views_idx2019=("wiki_th_views_idx2019", "mean"),
    mobile_share=("wiki_th_mobile_share", "mean"), devices_mean=("wiki_th_unique_devices", "mean")).round(2))
print("วันในสัปดาห์ (ค่าเฉลี่ยดัชนี 2019 = 100):")
display(_gq.assign(dow=_gq["date"].dt.day_name()).groupby("dow")["wiki_th_views_idx2019"].mean().round(1)
        .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).to_frame().T)
_gq_z = (_gq["wiki_th_views"] - _gq["wiki_th_views"].rolling(28, center=True, min_periods=14).median()) / _gq["wiki_th_views"].rolling(28, center=True, min_periods=14).median()
print("10 วันที่ยอดพุ่งสูงสุดเทียบค่ากลาง 28 วัน (อาจเป็นข่าวใหญ่หรือ bot):")
display(_gq.assign(jump=_gq_z.round(2)).nlargest(10, "jump")[["date", "wiki_th_views", "jump"]])

_gqfig, _gqax = plt.subplots(1, 2, figsize=(15, 3.6))
_gq.set_index("date")[["wiki_th_views_7d"]].plot(ax=_gqax[0], linewidth=0.9)
_gq.set_index("date")["wiki_th_legacy_pagecounts"].rolling(7).mean().rename("legacy pagecounts (7d, incl. bots)").plot(ax=_gqax[0], linewidth=0.8, color="tab:gray")
_gqax[0].set_title("th.wikipedia daily views, 7-day mean", loc="left"); _gqax[0].legend(fontsize=7, frameon=False)
_gq.set_index("date")["wiki_th_mobile_share"].rolling(28).mean().plot(ax=_gqax[1], linewidth=0.9, color="tab:green")
_gqax[1].set_title("Mobile share of views (28-day mean)", loc="left")
for _ax in _gqax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
