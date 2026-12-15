import numpy as _rfnp
import pandas as _rfpd

RF_CHANNELS = {"Facebook": "FB", "Instagram": "IG", "TikTok": "TT", "YouTube": "YT"}
RF_NBD_K = None
_RF_URL = "https://datareportal.com/reports/digital-{}-thailand"
_rf_rows = [
    ("Facebook", "2022-01-01", 50.05, 2022), ("YouTube", "2022-01-01", 42.80, 2022), ("Instagram", "2022-01-01", 18.50, 2022), ("TikTok", "2022-01-01", 35.80, 2022),
    ("Facebook", "2023-01-01", 48.10, 2023), ("YouTube", "2023-01-01", 43.90, 2023), ("Instagram", "2023-01-01", 17.35, 2023), ("TikTok", "2023-01-01", 40.28, 2023),
    ("Facebook", "2024-01-01", 49.10, 2024), ("YouTube", "2024-01-01", 44.20, 2024), ("Instagram", "2024-01-01", 18.75, 2024), ("TikTok", "2024-01-01", 44.38, 2024),
    ("Facebook", "2025-01-01", 51.00, 2025), ("YouTube", "2025-01-01", 47.60, 2025), ("Instagram", "2025-01-01", 18.50, 2025), ("TikTok", "2025-01-01", 34.00, 2025),
    ("Facebook", "2025-10-01", 51.50, 2026), ("YouTube", "2025-10-01", 47.20, 2026), ("Instagram", "2025-10-01", 20.60, 2026), ("TikTok", "2025-10-01", 56.60, 2026),
]
thai_ad_audience_df = _rfpd.DataFrame(_rf_rows, columns=["channel", "data_date", "ad_audience_m", "report"])
thai_ad_audience_df["data_date"] = _rfpd.to_datetime(thai_ad_audience_df["data_date"])
thai_ad_audience_df["base"] = _rfnp.where(thai_ad_audience_df["channel"] == "TikTok", "ADULTS_18_PLUS", "ALL_AD_AUDIENCE")
thai_ad_audience_df["source_url"] = thai_ad_audience_df["report"].map(lambda y: _RF_URL.format(y))
thai_ad_audience_df["note"] = _rfnp.where(thai_ad_audience_df["report"] == 2026, "ข้อมูล ต.ค. 2025, ค่าปัดจากหน้าเว็บ (about)", "")
thai_ad_audience_df = thai_ad_audience_df.sort_values(["channel", "data_date"]).reset_index(drop=True)

def _rf_reach(imp, aud, k=None):
    imp = _rfnp.asarray(imp, dtype=float); aud = _rfnp.asarray(aud, dtype=float)
    if k is None:
        r = aud * (1.0 - _rfnp.exp(-imp / aud))
    else:
        r = aud * (1.0 - (1.0 + imp / (k * aud)) ** (-k))
    return _rfnp.minimum(_rfnp.round(r), imp)

def _rf_ns(s):
    return _rfpd.to_datetime(s).astype("datetime64[ns]").astype("int64").to_numpy(dtype=float)

_rf_src = result.df.reset_index() if result.df.index.name in ("date", "week_start") else result.df.copy()
_rf_src["date"] = _rfpd.to_datetime(_rf_src["date"])
_rf_list = []
for _c, _code in RF_CHANNELS.items():
    _a = thai_ad_audience_df[thai_ad_audience_df["channel"] == _c]
    _p = _rfpd.DataFrame({"date": _rf_src["date"], "channel": _c, "channel_code": _code,
                          "impressions": _rf_src[f"{_c}_impressions"].astype(float)}).dropna(subset=["impressions"])
    _x = _rf_ns(_p["date"])
    _p["ad_audience"] = _rfnp.round(_rfnp.interp(_x, _rf_ns(_a["data_date"]), _a["ad_audience_m"].to_numpy() * 1e6))
    _p["audience_source"] = _rfnp.select([_p["date"] < _a["data_date"].min(), _p["date"] > _a["data_date"].max()],
                                         ["BACKFILL_2022", "HOLD_LAST"], "DATAREPORTAL_INTERP")
    _rf_list.append(_p)
_rf = _rfpd.concat(_rf_list, ignore_index=True)
_rf["reach"] = _rf_reach(_rf["impressions"], _rf["ad_audience"], RF_NBD_K)
_rf["frequency"] = (_rf["impressions"] / _rf["reach"].where(_rf["reach"] > 0)).round(4)
_rf["reach_pct_of_audience"] = (_rf["reach"] / _rf["ad_audience"] * 100).round(2)
_rf["rf_model"] = "POISSON" if RF_NBD_K is None else f"NBD_k{RF_NBD_K}"
_rf["is_imputed"] = 1
reach_frequency_daily_df = _rf.sort_values(["date", "channel"]).reset_index(drop=True)

def _rf_period(df, key):
    g = (df.groupby([key, "channel", "channel_code"], as_index=False)
           .agg(n_days=("date", "size"), impressions=("impressions", "sum"), ad_audience=("ad_audience", "mean")))
    g["ad_audience"] = g["ad_audience"].round()
    g["reach"] = _rf_reach(g["impressions"], g["ad_audience"], RF_NBD_K)
    g["frequency"] = (g["impressions"] / g["reach"].where(g["reach"] > 0)).round(4)
    g["reach_pct_of_audience"] = (g["reach"] / g["ad_audience"] * 100).round(2)
    g["is_imputed"] = 1
    return g

_rf_d = reach_frequency_daily_df
reach_frequency_weekly_df = _rf_period(_rf_d.assign(week_start=_rf_d["date"] - _rfpd.to_timedelta(_rf_d["date"].dt.day_of_week, unit="D")), "week_start")
reach_frequency_monthly_df = _rf_period(_rf_d.assign(month=_rf_d["date"].dt.to_period("M").dt.to_timestamp()), "month")
reach_frequency_monthly_df.insert(0, "campaign_id", "CMP_" + reach_frequency_monthly_df["channel_code"] + "_" + reach_frequency_monthly_df["month"].dt.strftime("%Y%m"))

print("thai_ad_audience_df       :", thai_ad_audience_df.shape)
print("reach_frequency_daily_df  :", reach_frequency_daily_df.shape, _rf_d["date"].min().date(), "->", _rf_d["date"].max().date())
print("reach_frequency_weekly_df :", reach_frequency_weekly_df.shape)
print("reach_frequency_monthly_df:", reach_frequency_monthly_df.shape, "| model:", _rf_d["rf_model"].iloc[0])
reach_frequency_daily_df.to_csv("reach_frequency_daily.csv", index=False)
thai_ad_audience_df


import matplotlib.pyplot as plt
from IPython.display import display
def _rf_fields(df):
    return _rfpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = reach_frequency_daily_df
print(f"=== reach_frequency_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel): {_d.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())}")
display(_rf_fields(_d))
print("แถวตามที่มาของขนาดผู้ชม:")
display(_d.groupby(["channel", "audience_source"]).size().unstack(fill_value=0))

for _n, _t in [("daily", _d), ("weekly", reach_frequency_weekly_df), ("monthly", reach_frequency_monthly_df)]:
    print(f"ตรวจ {_n}: reach <= impressions: {bool((_t['reach'] <= _t['impressions']).all())} | reach <= ad_audience: "
          f"{bool((_t['reach'] <= _t['ad_audience']).all())} | frequency >= 1: {bool((_t['frequency'].dropna() >= 1).all())}")
_w = reach_frequency_weekly_df
print(f"\n=== weekly: {_w.shape[0]:,} rows, สัปดาห์ไม่ครบ 7 วัน: {int((_w['n_days'] < 7).sum())} | monthly: {reach_frequency_monthly_df.shape[0]:,} rows, "
      f"campaign_id ซ้ำ: {reach_frequency_monthly_df['campaign_id'].duplicated().sum()}")
if "ad_campaign_df" in globals() and "campaign_id" in ad_campaign_df:
    print("campaign_id อยู่ใน ad_campaign_df ทั้งหมด:", bool(reach_frequency_monthly_df["campaign_id"].isin(ad_campaign_df["campaign_id"]).all()))

print("\nค่ากลาง (median) ของ frequency และ reach % ของผู้ชม:")
_med = _rfpd.concat({"daily": _d.groupby("channel")[["frequency", "reach_pct_of_audience"]].median(),
                     "weekly": _w.groupby("channel")[["frequency", "reach_pct_of_audience"]].median(),
                     "monthly": reach_frequency_monthly_df.groupby("channel")[["frequency", "reach_pct_of_audience"]].median()}, axis=1)
display(_med.round(2))
print("ความไว: frequency รายเดือน (median) ถ้าใช้ NBD k = 1 แทน Poisson:")
_mo = reach_frequency_monthly_df
display((_mo["impressions"] / _rf_reach(_mo["impressions"], _mo["ad_audience"], 1.0)).groupby(_mo["channel"]).median().round(2).rename("frequency_nbd_k1").to_frame())

_rffig, _rfax = plt.subplots(1, 3, figsize=(17, 3.6))
for _c in RF_CHANNELS:
    _a = thai_ad_audience_df[thai_ad_audience_df["channel"] == _c]
    _s = _d[_d["channel"] == _c].set_index("date")
    _rfax[0].plot(_s.index, _s["ad_audience"] / 1e6, lw=1.2, label=_c)
    _rfax[0].scatter(_a["data_date"], _a["ad_audience_m"], s=12)
    _m = _mo[_mo["channel"] == _c].set_index("month")
    _rfax[1].plot(_m.index, _m["frequency"], lw=1.0, label=_c)
_rfax[0].set_title("Ad audience A (million), dots = DataReportal", loc="left")
_rfax[1].set_title("Monthly frequency", loc="left"); _rfax[1].set_yscale("log")
_x = _rfnp.linspace(0, 5, 200)
_rfax[2].plot(_x, 1 - _rfnp.exp(-_x), label="Poisson"); _rfax[2].plot(_x, 1 - (1 + _x) ** -1.0, label="NBD k=1")
_rfax[2].set_title("Reach curve: reach/A vs impressions/A", loc="left")
for _ax in _rfax:
    _ax.legend(fontsize=8, frameon=False); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
