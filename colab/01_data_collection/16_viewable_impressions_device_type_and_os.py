import io as _vwio
import time as _vwtime
import numpy as _vwnp
import pandas as _vwpd
import requests as _vwreq

VW_CHANNELS = {"Facebook": "FB", "Instagram": "IG", "TikTok": "TT", "YouTube": "YT"}
VW_VIEWABILITY = {"Facebook": 0.70, "Instagram": 0.70, "TikTok": 0.71, "YouTube": 0.71}
VW_FROM, VW_TO = "2015-01", "2025-12"
_VW_BASE = ("https://gs.statcounter.com/chart.php?region_hidden=TH&granularity=monthly&region=Thailand"
            f"&fromInt={VW_FROM.replace('-', '')}&toInt={VW_TO.replace('-', '')}&fromMonthYear={VW_FROM}&toMonthYear={VW_TO}&csv=1")
_VW_QUERIES = {
    "device_type": "&device=Desktop%20vs%20Mobile%20vs%20Tablet&device_hidden=desktop%2Bmobile%2Btablet&statType_hidden=comparison&statType=Platform%20Comparison",
    "os_mobile":   "&device=Mobile&device_hidden=mobile&statType_hidden=os_combined&statType=Operating%20System",
    "os_desktop":  "&device=Desktop&device_hidden=desktop&statType_hidden=os_combined&statType=Operating%20System",
    "os_tablet":   "&device=Tablet&device_hidden=tablet&statType_hidden=os_combined&statType=Operating%20System",
}
_VW_PAGE = {"device_type": "https://gs.statcounter.com/platform-market-share/desktop-mobile-tablet/thailand",
            "os_mobile": "https://gs.statcounter.com/os-market-share/mobile/thailand",
            "os_desktop": "https://gs.statcounter.com/os-market-share/desktop/thailand",
            "os_tablet": "https://gs.statcounter.com/os-market-share/tablet/thailand"}

def _vw_fetch(dim):
    r = _vwreq.get(_VW_BASE + _VW_QUERIES[dim], headers={"User-Agent": "Mozilla/5.0 (compatible; colab-research-notebook)"}, timeout=60)
    r.raise_for_status()
    t = _vwpd.read_csv(_vwio.StringIO(r.text))
    if "Date" not in t or t.shape[1] < 2:
        raise ValueError(f"StatCounter {dim}: รูปแบบ CSV ไม่ตรง ({t.shape})")
    t.to_csv(f"statcounter_th_{dim}_{VW_FROM}_{VW_TO}.csv", index=False)
    return (t.melt(id_vars="Date", var_name="category", value_name="share_pct")
             .assign(dimension=dim, source_url=_VW_PAGE[dim]))

_vw_raw = []
for _dim in _VW_QUERIES:
    _vw_raw.append(_vw_fetch(_dim)); _vwtime.sleep(1.0)
statcounter_th_monthly_df = _vwpd.concat(_vw_raw, ignore_index=True)
statcounter_th_monthly_df["month"] = _vwpd.to_datetime(statcounter_th_monthly_df["Date"] + "-01")
statcounter_th_monthly_df = statcounter_th_monthly_df.drop(columns="Date")[["month", "dimension", "category", "share_pct", "source_url"]]

viewability_benchmark_df = _vwpd.DataFrame([
    ("WordStream", "native_display", 70.0, "2025-07..2026-06", "USA TODAY Network, ใช้กับ Facebook/Instagram", "https://www.wordstream.com/blog/display-video-ads-benchmarks"),
    ("WordStream", "video", 71.0, "2025-07..2026-06", "USA TODAY Network, ใช้กับ TikTok/YouTube", "https://www.wordstream.com/blog/display-video-ads-benchmarks"),
    ("WordStream", "high_impact_display", 62.0, "2025-07..2026-06", "เก็บไว้เทียบ", "https://www.wordstream.com/blog/display-video-ads-benchmarks"),
    ("IAS MQR 21st", "display_apac", 63.4, "2025", "เก็บไว้เทียบ", "https://iabhongkong.com/sites/default/files/2026-07/GLB_MQR_21st_Edition_IAS.pdf"),
    ("IAS MQR 21st", "video_apac", 80.2, "2025", "เก็บไว้เทียบ", "https://iabhongkong.com/sites/default/files/2026-07/GLB_MQR_21st_Edition_IAS.pdf"),
], columns=["source", "metric", "viewability_pct", "period", "note", "source_url"])

_VW_OS_MAP = {"Android": "Android", "iOS": "iOS", "Windows": "Windows", "OS X": "macOS", "macOS": "macOS"}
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
_vw_src["date"] = _vwpd.to_datetime(_vw_src["date"])
_vw_ch = []
for _c, _code in VW_CHANNELS.items():
    _p = _vwpd.DataFrame({"date": _vw_src["date"], "channel": _c, "channel_code": _code,
                          "impressions": _vw_src[f"{_c}_impressions"].astype(float)}).dropna(subset=["impressions"])
    _p["viewability_rate"] = VW_VIEWABILITY[_c]
    _vw_ch.append(_p)
_vw_ch = _vwpd.concat(_vw_ch, ignore_index=True)
_vw_ch["viewable_impressions"] = _vwnp.round(_vw_ch["impressions"] * _vw_ch["viewability_rate"])
_vw_ch["month"] = _vw_ch["date"].dt.to_period("M").dt.to_timestamp()

_vw = _vw_ch.merge(_mix, on="month", how="left")
_vw["impressions_split"] = (_vw["impressions"] * _vw["mix_share"]).round(2)
_vw["viewable_impressions_split"] = (_vw["viewable_impressions"] * _vw["mix_share"]).round(2)
_vw["placement"] = _vwnp.nan
_vw["placement_note"] = "NO_PUBLIC_PLACEMENT_DATA"
_vw["share_source"] = "STATCOUNTER_TH_MONTHLY"
_vw["is_imputed"] = 1
device_os_daily_df = (_vw.drop(columns="month")
                        .sort_values(["date", "channel", "device_type", "os"]).reset_index(drop=True))

_g = device_os_daily_df
device_os_channel_daily_df = (_vw_ch.drop(columns="month")
    .merge(_g[_g["device_type"] == "mobile"].groupby(["date", "channel"])["mix_share"].sum().rename("mobile_share").reset_index(), on=["date", "channel"], how="left")
    .merge(_g[_g["os"] == "iOS"].groupby(["date", "channel"])["mix_share"].sum().rename("ios_share").reset_index(), on=["date", "channel"], how="left")
    .merge(_g[_g["os"] == "Android"].groupby(["date", "channel"])["mix_share"].sum().rename("android_share").reset_index(), on=["date", "channel"], how="left"))
device_os_channel_daily_df["placement"] = _vwnp.nan
device_os_channel_daily_df["is_imputed"] = 1

print("statcounter_th_monthly_df :", statcounter_th_monthly_df.shape, statcounter_th_monthly_df["month"].min().date(), "->", statcounter_th_monthly_df["month"].max().date())
print("device_os_daily_df        :", device_os_daily_df.shape, device_os_daily_df["date"].min().date(), "->", device_os_daily_df["date"].max().date())
print("device_os_channel_daily_df:", device_os_channel_daily_df.shape)
device_os_daily_df.to_csv("device_os_viewable_daily.csv", index=False)
viewability_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _vw_fields(df):
    return _vwpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_s = statcounter_th_monthly_df
print(f"=== statcounter_th_monthly_df (CSV ดิบ): {_s.shape[0]:,} rows ===")
display(_s.groupby("dimension").agg(n_months=("month", "nunique"), n_categories=("category", "nunique"),
                                    month_min=("month", "min"), month_max=("month", "max"), n_null=("share_pct", lambda x: int(x.isna().sum()))))
print("ผลรวมส่วนแบ่งดิบต่อเดือน (ควรใกล้ 100):")
display(_s.groupby(["dimension", "month"])["share_pct"].sum().groupby("dimension").describe()[["min", "max"]].round(2))

_d = device_os_daily_df
print(f"\n=== device_os_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel + device + os): {_d.duplicated(['date', 'channel', 'device_type', 'os']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())} (placement ที่ตั้งใจเว้นว่าง: {int(_d['placement'].isna().sum())})")
display(_vw_fields(_d))
_chk = _d.groupby(["date", "channel"]).agg(imp=("impressions", "first"), split=("impressions_split", "sum"), vis=("viewable_impressions_split", "sum"), v=("viewable_impressions", "first"))
print("ตรวจ: ผลรวม impressions_split = impressions ทุกวัน:", bool(_vwnp.allclose(_chk["split"], _chk["imp"], rtol=1e-4)))
print("ตรวจ: ผลรวม viewable_split = viewable_impressions:", bool(_vwnp.allclose(_chk["vis"], _chk["v"], rtol=1e-4)))
print("ตรวจ: viewable <= impressions:", bool((_d["viewable_impressions"] <= _d["impressions"]).all()))
print("ตรวจ: ทุกวันมีส่วนแบ่ง (ไม่มีเดือนหาย):", bool(_d["mix_share"].notna().all()))

_c = device_os_channel_daily_df
print(f"\n=== device_os_channel_daily_df: {_c.shape[0]:,} rows | key ซ้ำ: {_c.duplicated(['date', 'channel']).sum()} ===")
print("ส่วนแบ่ง mobile / iOS / Android รายปี (เฉลี่ย, % ใช้กับทุกช่องทางเท่ากัน):")
display((_c[_c["channel"] == "Facebook"].assign(year=lambda x: x["date"].dt.year)
           .groupby("year")[["mobile_share", "ios_share", "android_share"]].mean() * 100).round(1))
print("viewable_impressions รวม / impressions รวม ต่อช่องทาง:")
display((_c.groupby("channel")["viewable_impressions"].sum() / _c.groupby("channel")["impressions"].sum()).round(4).rename("viewable_ratio").to_frame())

_vwfig, _vwax = plt.subplots(1, 2, figsize=(15, 3.6))
_pv = _s[_s["dimension"] == "device_type"].pivot_table(index="month", columns="category", values="share_pct")
_pv.plot(ax=_vwax[0], lw=1.2); _vwax[0].set_title("StatCounter Thailand: device share % (monthly)", loc="left")
_po = (_d[_d["channel"] == "Facebook"].groupby([_d["date"].dt.to_period("M").dt.to_timestamp(), "os"])["mix_share"].mean().unstack() * 100)
_po.plot(ax=_vwax[1], lw=1.2); _vwax[1].set_title("OS share of impressions % (device x OS mix)", loc="left")
for _ax in _vwax:
    _ax.set_xlabel(""); _ax.legend(fontsize=8, frameon=False); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
