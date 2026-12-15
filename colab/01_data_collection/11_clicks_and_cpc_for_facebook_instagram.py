import numpy as _cknp
import pandas as _ckpd

CK_SEED = 20261212
CK_CHANNELS = ["Facebook", "Instagram", "TikTok", "YouTube"]
_CK_FB_URL = "https://www.wordstream.com/blog/facebook-ads-benchmarks-{}"
wordstream_ctr_benchmark_df = _ckpd.DataFrame([
    ("Facebook", "2017", "ctr_all_objectives", 0.90, "2017-02-28", "Could not find it", "https://www.wordstream.com/blog/ws/2017/02/28/facebook-advertising-benchmarks", "anchor = วันเผยแพร่"),
    ("Facebook", "2019", "ctr_all_objectives", 0.89, "2019-11-12", "Could not find it", "https://www.wordstream.com/blog/ws/2019/11/12/facebook-ad-benchmarks", "anchor = วันเผยแพร่"),
    ("Facebook", "2023", "ctr_traffic_median", 1.51, "2022-09-15", "Could not find it", _CK_FB_URL.format(2024), "ค่าปีก่อนที่อ้างในรายงาน 2024, anchor = จุดกลาง 2024 - 1 ปี (สมมติ)"),
    ("Facebook", "2024", "ctr_traffic_median", 1.57, "2023-09-15", "2023-02-01..2024-04-30", _CK_FB_URL.format(2024), "anchor = จุดกลางช่วงข้อมูล"),
    ("Facebook", "2025", "ctr_traffic_median", 1.71, "2024-11-15", "2024-04-01..2025-06-30", _CK_FB_URL.format(2025), "anchor = จุดกลางช่วงข้อมูล"),
    ("Facebook", "2026", "ctr_traffic_median", 1.93, "2025-11-15", "2025-04-01..2026-06-30", _CK_FB_URL.format(2026), "anchor = จุดกลางช่วงข้อมูล"),
    ("Instagram", "2026", "ctr_healthy_target", 2.00, None, "Could not find it", "https://www.wordstream.com/blog/instagram-ads-cost", "เป็นเป้า ไม่ใช่ค่าเฉลี่ย -> ไม่ใช้ ใช้เส้น Facebook แทน"),
    ("TikTok", "2026", "ctr_implied_cpm_over_cpc", round(6.0 / (1000 * 0.90) * 100, 4), None, "Could not find it",
     "https://www.wordstream.com/blog/tiktok-ads-cost", "In-Feed CPM $4-8 (กลาง 6), CPC $0.30-1.50 (กลาง 0.90)"),
    ("YouTube", "2026", "ctr_video_ads_usatoday", 0.09, None, "2025-04..2026-06",
     "https://www.wordstream.com/blog/display-video-ads-benchmarks", "video ads บน USA TODAY Network ไม่ใช่ YouTube"),
], columns=["platform", "report", "metric", "value_pct", "anchor_date", "data_window", "source_url", "note"])
wordstream_ctr_benchmark_df["anchor_date"] = _ckpd.to_datetime(wordstream_ctr_benchmark_df["anchor_date"])

_CK_FB_IND_2026 = [1.85, 1.51, 2.71, 1.77, 1.47, 1.51, 2.73, 1.64, 1.55, 1.50, 1.46, 1.90, 1.86, 1.76, 2.06, 1.93, 1.90, 2.37, 2.68, 1.88, 1.77, 2.28]
CK_NOISE_SIGMA = float(_cknp.std(_cknp.log(_CK_FB_IND_2026), ddof=1))

_ck_sim = result.df.copy()
if _ck_sim.index.name in ("date", "week_start"):
    _ck_sim = _ck_sim.reset_index()
_ck_sim = _ck_sim.rename(columns={_ck_sim.columns[0]: "date"})
_ck_sim["date"] = _ckpd.to_datetime(_ck_sim["date"])
_ck_parts = []
for _ch in CK_CHANNELS:
    _p = _ck_sim[["date", f"{_ch}_impressions", f"{_ch}_spend"]].copy()
    _p.columns = ["date", "impressions", "spend"]
    _p.insert(1, "channel", _ch)
    _ck_parts.append(_p)
_ck = _ckpd.concat(_ck_parts, ignore_index=True).dropna(subset=["impressions", "spend"])

_ck_fb = wordstream_ctr_benchmark_df.query("platform == 'Facebook'").sort_values("anchor_date")
_ck_x = _ck["date"].astype("datetime64[ns]").astype("int64").to_numpy()
_ck_fb_line = _cknp.interp(_ck_x, _ck_fb["anchor_date"].astype("datetime64[ns]").astype("int64").to_numpy(), _ck_fb["value_pct"].to_numpy())
_ck_const = {"TikTok": wordstream_ctr_benchmark_df.query("platform == 'TikTok'")["value_pct"].iloc[0],
             "YouTube": wordstream_ctr_benchmark_df.query("platform == 'YouTube'")["value_pct"].iloc[0]}
_ck["ctr_benchmark_pct"] = _cknp.where(_ck["channel"].isin(["Facebook", "Instagram"]), _ck_fb_line,
                                      _ck["channel"].map(_ck_const).astype(float))
_ck["ctr_source"] = _ck["channel"].map({"Facebook": "WS_FB_TRAFFIC_INTERP", "Instagram": "WS_FB_TRAFFIC_INTERP (proxy)",
                                       "TikTok": "WS_TIKTOK_IMPLIED_CPM_CPC", "YouTube": "WS_VIDEO_ADS_USATODAY (proxy)"})

_ck_rng = _cknp.random.default_rng(CK_SEED)
_ck_noise = _cknp.exp(_ck_rng.normal(-0.5 * CK_NOISE_SIGMA ** 2, CK_NOISE_SIGMA, len(_ck)))
_ck["ctr"] = (_ck["ctr_benchmark_pct"] / 100 * _ck_noise).clip(upper=1.0)
_ck["clicks"] = _cknp.round(_ck["impressions"] * _ck["ctr"]).astype("int64")
_ck["cpc"] = (_ck["spend"] / _ck["clicks"].replace(0, _cknp.nan)).round(4)
_ck["cpm"] = (_ck["spend"] / _ck["impressions"].replace(0, _cknp.nan) * 1000).round(4)
_ck["is_imputed"] = 1
channel_clicks_daily_df = _ck[["date", "channel", "impressions", "spend", "ctr_benchmark_pct", "ctr", "clicks",
                               "cpc", "cpm", "ctr_source", "is_imputed"]].sort_values(["channel", "date"]).reset_index(drop=True)

channel_clicks_daily_df.to_csv("channel_clicks_cpc_wordstream_daily.csv", index=False)
print("wordstream_ctr_benchmark_df:", wordstream_ctr_benchmark_df.shape)
print("channel_clicks_daily_df    :", channel_clicks_daily_df.shape,
      channel_clicks_daily_df["date"].min().date(), "->", channel_clicks_daily_df["date"].max().date(),
      f"| noise sigma = {CK_NOISE_SIGMA:.3f}")
wordstream_ctr_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _ck_fields(df):
    return _ckpd.DataFrame({
        "field_name": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values,
        "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns],
        "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns],
    })

_df = channel_clicks_daily_df
print(f"=== channel_clicks_daily_df: {_df.shape[0]:,} rows x {_df.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_df['date'].min().date()} -> {_df['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_df.duplicated().sum()} | key ซ้ำ (date + channel): {_df.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_df.isna().sum().sum())} | วันที่ clicks = 0 (cpc ว่าง): {(_df['clicks'] == 0).sum()}")
display(_ck_fields(_df))

print("ตรวจ: clicks <= impressions ทุกแถว:", bool((_df["clicks"] <= _df["impressions"]).all()))
print("\nสรุปรายช่องทาง (ctr เป็น %, cpc/cpm หน่วยตาม sim):")
display(_df.groupby("channel").agg(days=("date", "size"), ctr_mean_pct=("ctr", lambda s: s.mean() * 100),
        clicks_per_day=("clicks", "mean"), cpc_median=("cpc", "median"), cpm_median=("cpm", "median")).round(4))
print("CTR รายปี (%):")
display((_df.assign(year=_df["date"].dt.year).pivot_table(index="year", columns="channel", values="ctr", aggfunc="mean") * 100).round(3))
print("เทียบ cpc ของ sim กับ CPC ของ WordStream (USD): Facebook traffic 2026 = $0.60, Instagram $0.40-0.70, TikTok $0.30-1.50")
print("-> cpc ของ sim ใช้หน่วยเงินและ CPM ตาม config ของ PySiMMMulator จึงเทียบได้แค่ลำดับขนาด")

_ckfig, _ckax = plt.subplots(1, 3, figsize=(16, 3.6))
for _ch, _g in _df.groupby("channel"):
    _ckax[0].plot(_g["date"], _g["ctr_benchmark_pct"], lw=1.2, label=_ch)
_fb = wordstream_ctr_benchmark_df.query("platform == 'Facebook'")
_ckax[0].scatter(_fb["anchor_date"], _fb["value_pct"], color="black", s=14, zorder=3, label="WordStream FB point")
_ckax[0].set_title("CTR benchmark line (%)", loc="left"); _ckax[0].legend(fontsize=7)
for _ch, _g in _df.groupby("channel"):
    _ckax[1].hist(_g["ctr"] * 100, bins=60, alpha=0.5, label=_ch)
_ckax[1].set_title("daily CTR after noise (%)", loc="left"); _ckax[1].legend(fontsize=7)
_df.boxplot(column="cpc", by="channel", ax=_ckax[2], showfliers=False)
_ckax[2].set_title("daily cpc (sim currency, no outliers)", loc="left"); _ckax[2].set_xlabel("")
plt.suptitle("")
for _a in _ckax:
    _a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
