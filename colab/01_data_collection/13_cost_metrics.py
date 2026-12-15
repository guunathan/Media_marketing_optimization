import warnings as _cmwarn
import numpy as _cmnp
import pandas as _cmpd

CM_CHANNELS = ["Facebook", "Instagram", "Google_Search", "YouTube", "TikTok"]
CM_VIDEO_CHANNELS = ["YouTube", "TikTok"]
CM_VIEWABILITY, CM_COMPLETION = 0.71, 0.67
_CM_FB = "https://www.wordstream.com/blog/facebook-ads-benchmarks-{}"
cost_benchmark_df = _cmpd.DataFrame([
    ("Facebook", "2023", "lead_cvr_pct", 8.25, "2022-09-15", "Could not find it", _CM_FB.format(2024), "ค่าปีก่อนที่อ้างในรายงาน 2024, anchor สมมติ"),
    ("Facebook", "2024", "lead_cvr_pct", 8.78, "2023-09-15", "2023-02-01..2024-04-30", _CM_FB.format(2024), "รายงาน 2025 อ้างค่าปีก่อนเป็น 8.67% (ไม่ตรงกัน) ใช้ค่าในรายงาน 2024 เอง"),
    ("Facebook", "2025", "lead_cvr_pct", 7.72, "2024-11-15", "2024-04-01..2025-06-30", _CM_FB.format(2025), ""),
    ("Facebook", "2026", "lead_cvr_pct", 8.54, "2025-11-15", "2025-04-01..2026-06-30", _CM_FB.format(2026), ""),
    ("Google", "2026", "lead_cvr_pct", 8.18, "2025-09-15", "2025-04..2026-03", "https://www.wordstream.com/blog/2026-google-ads-benchmarks", "conversion rate เฉลี่ย Google Ads search"),
    ("Video", "2026", "viewability_pct", 71.0, None, "2025-04..2026-06", "https://www.wordstream.com/blog/display-video-ads-benchmarks", "video ads บน USA TODAY Network"),
    ("Video", "2026", "completion_pct", 67.0, None, "2025-04..2026-06", "https://www.wordstream.com/blog/display-video-ads-benchmarks", "video ads บน USA TODAY Network"),
], columns=["platform", "report", "metric", "value", "anchor_date", "data_window", "source_url", "note"])
cost_benchmark_df["anchor_date"] = _cmpd.to_datetime(cost_benchmark_df["anchor_date"])

def _cm_sim_conversions(seed):
    _sim = Simulate(random_seed=seed)
    _keep = {}
    _orig = _sim.calculate_channel_roi
    def _wrap(mmm_df):
        _keep["mmm"] = mmm_df.copy()
        return _orig(mmm_df=mmm_df)
    _sim.calculate_channel_roi = _wrap
    with _cmwarn.catch_warnings():
        _cmwarn.simplefilter("ignore")
        _res = _sim.run_with_config(config=CONFIG)
    return _res, _keep["mmm"]
_cm_res, _cm_mmm = _cm_sim_conversions(SEED)
_cm_mmm = _cm_mmm.copy()
_cm_mmm["date"] = _cmpd.to_datetime(_cm_mmm["date"])
_cm_ref = result.df.reset_index() if result.df.index.name in ("date", "week_start") else result.df.copy()
_cm_same = all(_cmnp.allclose(_cm_mmm[f"{c}_spend"].to_numpy(dtype=float), _cm_ref[f"{c}_spend"].to_numpy(dtype=float), equal_nan=True)
               for c in CM_CHANNELS)
print("spend จากการรันซ้ำตรงกับ result.df:", _cm_same)

_cm_long = []
for _c in CM_CHANNELS:
    _imp = f"{_c}_impressions" if f"{_c}_impressions" in _cm_mmm else None
    _p = _cmpd.DataFrame({"date": _cm_mmm["date"], "channel": _c, "spend": _cm_mmm[f"{_c}_spend"],
                          "conversions": _cm_mmm[f"{_c}_conversions"],
                          "impressions": _cm_mmm[_imp] if _imp else _cmnp.nan})
    _cm_long.append(_p)
_cm = _cmpd.concat(_cm_long, ignore_index=True).dropna(subset=["spend"])
_cm = _cm[_cm["spend"].notna() & _cm["conversions"].notna()]

_cm_gs = _cm_mmm[["date", "Google_Search_clicks"]].rename(columns={"Google_Search_clicks": "clicks"}).assign(channel="Google_Search")
_cm_ck = channel_clicks_daily_df[["date", "channel", "clicks"]]
_cm = _cm.merge(_cmpd.concat([_cm_gs, _cm_ck], ignore_index=True), on=["date", "channel"], how="left")
_cm["clicks_source"] = _cmnp.where(_cm["channel"].eq("Google_Search"), "PYSIMMMULATOR", "WORDSTREAM_CTR (channel_clicks_daily_df)")

_cm_fbl = cost_benchmark_df.query("platform == 'Facebook' and metric == 'lead_cvr_pct'").sort_values("anchor_date")
_cm_fb_line = _cmnp.interp(_cm["date"].astype("datetime64[ns]").astype("int64").to_numpy(),
                           _cm_fbl["anchor_date"].astype("datetime64[ns]").astype("int64").to_numpy(), _cm_fbl["value"].to_numpy())
_cm_google = float(cost_benchmark_df.query("platform == 'Google'")["value"].iloc[0])
_cm["lead_cvr_pct"] = _cmnp.where(_cm["channel"].isin(["Google_Search", "YouTube"]), _cm_google, _cm_fb_line)
_cm["lead_cvr_source"] = _cmnp.where(_cm["channel"].isin(["Google_Search", "YouTube"]), "WS_GOOGLE_ADS_2026", "WS_FB_LEADS_INTERP")
_cm["leads"] = _cmnp.round(_cm["clicks"] * _cm["lead_cvr_pct"] / 100)

_cm["video_view_rate"] = _cmnp.where(_cm["channel"].isin(CM_VIDEO_CHANNELS), CM_VIEWABILITY * CM_COMPLETION, _cmnp.nan)
_cm["video_views"] = _cmnp.round(_cm["impressions"] * _cm["video_view_rate"])

def _cm_div(a, b):
    return (a / b.where(b > 0)).round(4)
_cm["cpa"] = _cm_div(_cm["spend"], _cm["conversions"])
_cm["cost_per_lead"] = _cm_div(_cm["spend"], _cm["leads"])
_cm["cpv"] = _cm_div(_cm["spend"], _cm["video_views"])
_cm["cost_per_install"] = _cmnp.nan
_cm["install_note"] = "NO_APP_IN_SCOPE"
_cm["is_imputed"] = 1
cost_metrics_daily_df = _cm[["date", "channel", "spend", "impressions", "clicks", "clicks_source", "conversions", "cpa",
                             "lead_cvr_pct", "lead_cvr_source", "leads", "cost_per_lead", "video_view_rate", "video_views",
                             "cpv", "cost_per_install", "install_note", "is_imputed"]].sort_values(["channel", "date"]).reset_index(drop=True)

cost_metrics_daily_df.to_csv("cost_metrics_cpa_cpl_cpv_daily.csv", index=False)
print("cost_benchmark_df     :", cost_benchmark_df.shape)
print("cost_metrics_daily_df :", cost_metrics_daily_df.shape,
      cost_metrics_daily_df["date"].min().date(), "->", cost_metrics_daily_df["date"].max().date())
cost_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _cm_fields(df):
    return _cmpd.DataFrame({
        "field_name": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values,
        "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns],
        "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns],
    })

_d = cost_metrics_daily_df
print(f"=== cost_metrics_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel): {_d.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())}")
display(_cm_fields(_d))

print("ที่มาของ null (ตั้งใจ):")
display(_d.isna().groupby(_d["channel"]).sum().loc[:, lambda x: x.sum() > 0])
print("ตรวจ: cpa x conversions = spend:", bool(_cmnp.allclose((_d["cpa"] * _d["conversions"]).dropna(), _d.loc[_d["cpa"].notna(), "spend"], rtol=1e-3)))
print("ตรวจ: leads <= clicks ทุกแถว:", bool((_d["leads"].dropna() <= _d.loc[_d["leads"].notna(), "clicks"]).all()))

print("\nค่ากลาง (median) รายช่องทาง (หน่วยเงินตาม sim):")
display(_d.groupby("channel")[["cpa", "cost_per_lead", "cpv", "conversions", "leads", "video_views"]].median().round(4))
print("conversions ต่อ clicks (median) -> ถ้ามากกว่า 1 แปลว่า conversions ของ sim ไม่ได้ผูกกับ clicks:")
display((_d["conversions"] / _d["clicks"]).groupby(_d["channel"]).median().round(3).rename("conv_per_click").to_frame())
print("cpa รายปี (median):")
display(_d.assign(year=_d["date"].dt.year).pivot_table(index="year", columns="channel", values="cpa", aggfunc="median").round(3))
print("อ้างอิง WordStream (USD): cost per lead Facebook 2026 $27.39, Google Ads 2026 ดูหน้า benchmark")

_cmfig, _cmax = plt.subplots(1, 3, figsize=(16, 3.6))
for _ax, _col in zip(_cmax, ["cpa", "cost_per_lead", "cpv"]):
    _sub = _d.dropna(subset=[_col])
    _sub.boxplot(column=_col, by="channel", ax=_ax, showfliers=False)
    _ax.set_title(f"{_col} by channel (no outliers)", loc="left"); _ax.set_xlabel("")
    _ax.tick_params(axis="x", labelsize=7)
    _ax.spines[["top", "right"]].set_visible(False)
plt.suptitle(""); plt.tight_layout(); plt.show()
