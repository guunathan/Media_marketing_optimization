import numpy as _ennp
import pandas as _enpd

engagement_benchmark_df = _enpd.DataFrame([
    ("Metricool", "Meta", "paid_engagement_rate_reach_pct", 2.15, "2026-01..2026-06", "objective Engagement, 628,969 แคมเปญ, 44,355 ผู้ลงโฆษณา", "https://metricool.com/social-ads-benchmarks/"),
    ("Metricool", "TikTok", "paid_engagement_rate_reach_pct", 1.99, "2026-01..2026-06", "objective Engagement", "https://metricool.com/social-ads-benchmarks/"),
    ("Socialinsider", "Facebook", "likes_per_post", 255, "2025", "organic, 1K-1M followers", "https://www.socialinsider.io/social-media-benchmarks"),
    ("Socialinsider", "Facebook", "comments_per_post", 22, "2025", "organic", "https://www.socialinsider.io/social-media-benchmarks"),
    ("Socialinsider", "Facebook", "shares_per_post", 17, "2025", "organic", "https://www.socialinsider.io/social-media-benchmarks"),
    ("Socialinsider", "Instagram", "likes_per_post", 335, "2025", "organic", "https://www.socialinsider.io/social-media-benchmarks"),
    ("Socialinsider", "Instagram", "comments_per_post", 20, "2025", "organic", "https://www.socialinsider.io/social-media-benchmarks"),
    ("Socialinsider", "Instagram", "shares_per_post", 45, "2025", "organic", "https://www.socialinsider.io/social-media-benchmarks"),
    ("Socialinsider", "TikTok", "likes_per_post", 3492, "2025", "organic", "https://www.socialinsider.io/social-media-benchmarks"),
    ("Socialinsider", "TikTok", "comments_per_post", 50, "2025", "organic", "https://www.socialinsider.io/social-media-benchmarks"),
    ("Socialinsider", "TikTok", "shares_per_post", 248, "2025", "organic", "https://www.socialinsider.io/social-media-benchmarks"),
], columns=["source", "platform", "metric", "value", "period", "note", "source_url"])

EN_RATE = {"Facebook": 0.0215, "Instagram": 0.0215, "TikTok": 0.0199}
_en_si = engagement_benchmark_df[engagement_benchmark_df["source"] == "Socialinsider"].pivot_table(index="platform", columns="metric", values="value")
_en_si = _en_si.div(_en_si.sum(axis=1), axis=0)
EN_MIX = {p: {"likes": _en_si.loc[p, "likes_per_post"], "comments": _en_si.loc[p, "comments_per_post"],
              "shares": _en_si.loc[p, "shares_per_post"]} for p in _en_si.index}
EN_MISSING = ["saves", "follows", "profile_visits", "line_friends_added", "messages_started", "negative_feedback"]

if "reach_frequency_daily_df" not in globals():
    raise NameError("ต้องรันหัวข้อ 'Reach & frequency from Thai ad audience size' ก่อน")
_en = reach_frequency_daily_df[["date", "channel", "impressions", "reach"]].copy()
_en["engagement_rate_source"] = _en["channel"].map(lambda c: "METRICOOL_PAID_2026H1" if c in EN_RATE else "NO_PUBLIC_RATE")
_en["paid_engagement_rate"] = _en["channel"].map(EN_RATE)
_en_tot = _en["reach"] * _en["paid_engagement_rate"]
for _k in ["likes", "comments", "shares"]:
    _en[_k] = _ennp.round(_en_tot * _en["channel"].map(lambda c: EN_MIX.get(c, {}).get(_k, _ennp.nan)))
_en["engagements"] = _en[["likes", "comments", "shares"]].sum(axis=1, min_count=3)
_en["engagement_rate_reach"] = (_en["engagements"] / _en["reach"]).round(6)
_en["engagement_rate_impr"] = (_en["engagements"] / _en["impressions"]).round(6)
for _k in EN_MISSING:
    _en[_k] = _ennp.nan
_en["missing_note"] = _ennp.where(_en["channel"].isin(list(EN_RATE)), "NO_PUBLIC_RATE: " + ", ".join(EN_MISSING),
                                  "NO_PUBLIC_RATE: all engagement (YouTube)")
_en["is_imputed"] = 1
engagement_daily_df = _en.sort_values(["date", "channel"]).reset_index(drop=True)

print("สัดส่วน likes / comments / shares:", {p: {k: round(float(v), 3) for k, v in m.items()} for p, m in EN_MIX.items()})
print("engagement_daily_df:", engagement_daily_df.shape, engagement_daily_df["date"].min().date(), "->", engagement_daily_df["date"].max().date())
engagement_daily_df.to_csv("engagement_daily.csv", index=False)
engagement_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _en_fields(df):
    return _enpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = engagement_daily_df
print(f"=== engagement_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel): {_d.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())}")
display(_en_fields(_d))
print("ที่มาของ null (ตั้งใจ):")
display(_d.isna().groupby(_d["channel"]).sum().loc[:, lambda x: x.sum() > 0])

_k = _d[_d["channel"].isin(list(EN_RATE))]
print("ตรวจ: engagements = likes + comments + shares:", bool((_k["engagements"] == _k[["likes", "comments", "shares"]].sum(axis=1)).all()))
print("ตรวจ: engagements <= reach <= impressions:", bool(((_k["engagements"] <= _k["reach"]) & (_k["reach"] <= _k["impressions"])).all()))

print("\nค่ากลาง (median) รายช่องทาง:")
display(_k.groupby("channel")[["engagements", "likes", "comments", "shares", "engagement_rate_reach", "engagement_rate_impr"]].median().round(5))
print("engagements รวมรายปี (ล้าน):")
display((_k.assign(year=_k["date"].dt.year).pivot_table(index="year", columns="channel", values="engagements", aggfunc="sum") / 1e6).round(2))

_enfig, _enax = plt.subplots(1, 2, figsize=(15, 3.6))
(_k.set_index("date").groupby("channel")["engagements"].resample("MS").sum().unstack(0) / 1e6).plot(ax=_enax[0], lw=1.2)
_enax[0].set_title("Monthly engagements (million)", loc="left")
_mix = _enpd.DataFrame(EN_MIX).T * 100
_mix.plot(kind="barh", stacked=True, ax=_enax[1]); _enax[1].set_title("Mix of likes / comments / shares (%)", loc="left")
for _ax in _enax:
    _ax.set_xlabel(""); _ax.legend(fontsize=8, frameon=False); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
