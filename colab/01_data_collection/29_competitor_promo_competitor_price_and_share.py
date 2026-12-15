import numpy as _svnp
import pandas as _svpd

SV_START, SV_END = "2015-01-01", "2025-12-31"
SV_PROMO_START_YEAR = {"12.12": 2015, "11.11": 2015, "9.9": 2018, "10.10": 2018, "MONTHLY_DOUBLE_DATE": 2019, "PAYDAY_SALE": 2019}
SV_DISCOUNT = {"MEGA_DOUBLE_DATE": 0.18, "MONTHLY_DOUBLE_DATE": 0.18, "PAYDAY_SALE": 0.10}
SV_SRC = "DAAT x Kantar, compiled by Relevant Audience (relevantaudience.com/digital-marketing-en/thailand-digital-ad-spend-by-year/, seen 2026-12-12)"
SV_MARKET_TOTAL = {2015: 8084, 2016: 9479, 2017: 12402, 2018: 16928, 2019: 19555, 2020: 21058,
                   2021: 24766, 2022: 25729, 2023: 29283, 2024: 31544, 2025: 33105}
SV_MARKET_CHANNEL = {
    "Meta":    {2022: 8748, 2023: 8656, 2024: 8731, 2025: 8451},
    "TikTok":  {2022: 1048, 2023: 2130, 2024: 4167, 2025: 6776},
    "YouTube": {2022: 3546, 2023: 4273, 2024: 4346, 2025: 4397},
    "Search":  {2022: 1650, 2023: 2063, 2024: 1918, 2025: 1941},
}
SV_SIM_GROUP = {"Total digital": ["Facebook", "Instagram", "TikTok", "YouTube", "Google_Search"],
                "Meta": ["Facebook", "Instagram"], "TikTok": ["TikTok"], "YouTube": ["YouTube"], "Search": ["Google_Search"]}

daat_digital_spend_df = _svpd.DataFrame(
    [(y, "Total digital", v) for y, v in SV_MARKET_TOTAL.items()]
    + [(y, g, v) for g, d in SV_MARKET_CHANNEL.items() for y, v in d.items()],
    columns=["year", "channel_group", "market_spend_mthb"])
daat_digital_spend_df["status"] = _svnp.where(daat_digital_spend_df["year"] == 2025, "H1 actual + H2 forecast", "actual")
daat_digital_spend_df["source"] = SV_SRC

_sv_sim = result.df.copy()
if _sv_sim.index.name in ("date", "week_start"):
    _sv_sim = _sv_sim.reset_index()
_sv_sim = _sv_sim.rename(columns={_sv_sim.columns[0]: "date"})
_sv_sim["date"] = _svpd.to_datetime(_sv_sim["date"])
_sv_rows = []
for _g, _chs in SV_SIM_GROUP.items():
    _s = _sv_sim[["date"] + [f"{c}_spend" for c in _chs]].dropna()
    _s = _s.assign(spend=_s[[f"{c}_spend" for c in _chs]].sum(axis=1), year=_s["date"].dt.year)
    _a = _s.groupby("year").agg(sim_spend_thb=("spend", "sum"), sim_days=("date", "nunique")).reset_index()
    _a["channel_group"] = _g
    _sv_rows.append(_a)
share_of_voice_yearly_df = _svpd.concat(_sv_rows, ignore_index=True)
share_of_voice_yearly_df["days_in_year"] = share_of_voice_yearly_df["year"].apply(lambda y: 366 if _svpd.Timestamp(int(y), 1, 1).is_leap_year else 365)
share_of_voice_yearly_df["sim_spend_annualized_thb"] = (share_of_voice_yearly_df["sim_spend_thb"]
    / share_of_voice_yearly_df["sim_days"] * share_of_voice_yearly_df["days_in_year"])
share_of_voice_yearly_df = share_of_voice_yearly_df.merge(daat_digital_spend_df[["year", "channel_group", "market_spend_mthb", "status"]],
                                                          on=["year", "channel_group"], how="left")
share_of_voice_yearly_df["market_spend_thb"] = share_of_voice_yearly_df["market_spend_mthb"] * 1e6
share_of_voice_yearly_df["share_of_voice"] = (share_of_voice_yearly_df["sim_spend_annualized_thb"]
                                              / share_of_voice_yearly_df["market_spend_thb"])
share_of_voice_yearly_df = share_of_voice_yearly_df[
    ["year", "channel_group", "sim_spend_thb", "sim_days", "days_in_year", "sim_spend_annualized_thb",
     "market_spend_mthb", "market_spend_thb", "share_of_voice", "status"]].sort_values(["channel_group", "year"]).reset_index(drop=True)

_sv = _svpd.DataFrame({"date": _svpd.date_range(SV_START, SV_END, freq="D")})
_svy, _svm, _svd = _sv["date"].dt.year, _sv["date"].dt.month, _sv["date"].dt.day
_sv_mega = _svpd.Series(False, index=_sv.index)
for _k in ["9.9", "10.10", "11.11", "12.12"]:
    _mm = int(_k.split(".")[0])
    _sv_mega |= (_svm == _mm) & (_svd == _mm) & (_svy >= SV_PROMO_START_YEAR[_k])
_sv_monthly = (_svm <= 8) & (_svd == _svm) & (_svy >= SV_PROMO_START_YEAR["MONTHLY_DOUBLE_DATE"])
_sv_payday = (_svd == 25) & (_svy >= SV_PROMO_START_YEAR["PAYDAY_SALE"])
_sv["competitor_promo_type"] = _svnp.select([_sv_mega, _sv_monthly, _sv_payday],
                                            ["MEGA_DOUBLE_DATE", "MONTHLY_DOUBLE_DATE", "PAYDAY_SALE"], default="NONE")
_sv["competitor_promo_flag"] = (_sv["competitor_promo_type"] != "NONE").astype(int)
_sv["competitor_discount_pct"] = _sv["competitor_promo_type"].map(SV_DISCOUNT).fillna(0.0)
_sv["competitor_price_index"] = (1 - _sv["competitor_discount_pct"]).round(4)
_sv["year"] = _svy
_sv_wide = share_of_voice_yearly_df.pivot_table(index="year", columns="channel_group", values="share_of_voice")
_sv_wide = _sv_wide.reindex(columns=list(SV_SIM_GROUP)).rename(columns={
    "Total digital": "sov_total_digital", "Meta": "sov_meta", "TikTok": "sov_tiktok", "YouTube": "sov_youtube", "Search": "sov_search"})
_sv = _sv.merge(_sv_wide.reset_index(), on="year", how="left").drop(columns="year")
_sv["sov_note"] = _svnp.where(_sv["date"].dt.year < 2022, "channel split not published before 2022", "")
_sv["is_imputed"] = 1
competitor_promo_sov_daily_df = _sv

print("competitor_promo_sov_daily_df:", competitor_promo_sov_daily_df.shape,
      competitor_promo_sov_daily_df["date"].min().date(), "->", competitor_promo_sov_daily_df["date"].max().date())
print("วันโปรคู่แข่ง:", competitor_promo_sov_daily_df["competitor_promo_type"].value_counts().to_dict())
competitor_promo_sov_daily_df.to_csv("competitor_promo_sov_daily_2015_2025.csv", index=False)
share_of_voice_yearly_df.pivot_table(index="year", columns="channel_group", values="share_of_voice").round(4)


import matplotlib.pyplot as plt
from IPython.display import display
def _sv_fields(df):
    return _svpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() if df[c].notna().any() else None for c in df.columns],
        "max": [df[c].max() if df[c].notna().any() else None for c in df.columns]})

_v = competitor_promo_sov_daily_df
print(f"=== competitor_promo_sov_daily_df: {_v.shape[0]:,} rows x {_v.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_v['date'].min().date()} -> {_v['date'].max().date()} | วันหาย: {len(_svpd.date_range(_v['date'].min(), _v['date'].max())) - _v['date'].nunique()}")
print(f"แถวซ้ำทั้งแถว: {_v.duplicated().sum()} | date ซ้ำ: {_v['date'].duplicated().sum()}")
print("null ต่อคอลัมน์ (SOV แยกช่องทางก่อน 2022 = ว่าง):", {k: int(v) for k, v in _v.isna().sum().items() if v})
display(_sv_fields(_v))

print("วันโปรคู่แข่งรายปี:")
display(_v.assign(year=_v["date"].dt.year).pivot_table(index="year", columns="competitor_promo_type", values="date", aggfunc="count", fill_value=0))
print("ส่วนลดเฉลี่ยในวันโปร:", round(_v.loc[_v["competitor_promo_flag"] == 1, "competitor_discount_pct"].mean(), 4),
      "| ดัชนีราคาเฉลี่ยทั้งปี:", round(_v["competitor_price_index"].mean(), 4))

_s = share_of_voice_yearly_df
print(f"=== share_of_voice_yearly_df: {_s.shape[0]} rows x {_s.shape[1]} columns ===")
print(f"(year, channel_group) ซ้ำ: {_s.duplicated(['year', 'channel_group']).sum()} | sim_days < days_in_year: "
      f"{_s.loc[_s['sim_days'] < _s['days_in_year'], ['year', 'channel_group', 'sim_days']].drop_duplicates('year').to_dict('records')}")
display(_s.round({"share_of_voice": 4, "sim_spend_thb": 0, "sim_spend_annualized_thb": 0}))
_chk = daat_digital_spend_df[daat_digital_spend_df["channel_group"] != "Total digital"].groupby("year")["market_spend_mthb"].sum()
print("ตรวจ: งบ 4 กลุ่มช่องทาง ÷ งบดิจิทัลรวม (ส่วนที่ sim ครอบคลุม):",
      (_chk / _svpd.Series(SV_MARKET_TOTAL)).dropna().round(3).to_dict())

_svfig, _svax = plt.subplots(1, 2, figsize=(15, 3.6))
_sw = _s.pivot_table(index="year", columns="channel_group", values="share_of_voice")
_sw.plot(ax=_svax[0], marker="o", logy=True)
_svax[0].set_title("Share of voice by year (sim spend / Thai digital ad spend, log)", loc="left"); _svax[0].legend(fontsize=7, frameon=False)
daat_digital_spend_df.pivot_table(index="year", columns="channel_group", values="market_spend_mthb").plot(ax=_svax[1], marker="o")
_svax[1].set_title("Thai digital ad spend, million THB (DAAT x Kantar)", loc="left"); _svax[1].legend(fontsize=7, frameon=False)
for _ax in _svax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
