import numpy as _omnp
import pandas as _ompd

OM_START, OM_END = "2015-01-01", "2025-12-31"
OM_POST_RULES = {
    "facebook":  {"weekdays": [0, 2, 4],             "start_year": 2015},
    "instagram": {"weekdays": [1, 3, 5],             "start_year": 2015},
    "tiktok":    {"weekdays": [0, 1, 2, 3, 4, 5, 6], "start_year": 2019},
    "youtube":   {"weekdays": [5],                   "start_year": 2015},
}
OM_EMAIL_WEEKDAYS = [3]
OM_LINE_DAYS_OF_MONTH = [1, 15]
OM_MEGA_MONTHS = [9, 10, 11, 12]

owned_media_rule_df = _ompd.DataFrame(
    [("organic_post_" + k, "weekdays " + ",".join(map(str, v["weekdays"])) + f" (0=Mon) from {v['start_year']}", "assumption")
     for k, v in OM_POST_RULES.items()]
    + [("email_send", "every Thursday + day before 9.9/10.10/11.11/12.12", "assumption"),
       ("line_oa_broadcast", "day 1 and 15 of month + 9.9/10.10/11.11/12.12", "assumption"),
       ("sms_push", "9.9/10.10/11.11/12.12 only", "assumption")],
    columns=["feature", "rule", "status"])

_om = _ompd.DataFrame({"date": _ompd.date_range(OM_START, OM_END, freq="D")})
_omwd, _omy = _om["date"].dt.day_of_week, _om["date"].dt.year
_omm, _omd = _om["date"].dt.month, _om["date"].dt.day
_om_mega = _omm.isin(OM_MEGA_MONTHS) & (_omd == _omm)
_om_mega_eve = _om_mega.shift(-1, fill_value=False)
for _ch, _r in OM_POST_RULES.items():
    _om["organic_post_" + _ch] = (_omwd.isin(_r["weekdays"]) & (_omy >= _r["start_year"])).astype(int)
_post_cols = ["organic_post_" + c for c in OM_POST_RULES]
_om["n_organic_posts"] = _om[_post_cols].sum(axis=1)
_om["email_send_flag"] = (_omwd.isin(OM_EMAIL_WEEKDAYS) | _om_mega_eve).astype(int)
_om["line_oa_broadcast_flag"] = (_omd.isin(OM_LINE_DAYS_OF_MONTH) | _om_mega).astype(int)
_om["sms_push_flag"] = _om_mega.astype(int)
_om["is_mega_double_date"] = _om_mega.astype(int)
_om["n_owned_touchpoints"] = _om[["n_organic_posts", "email_send_flag", "line_oa_broadcast_flag", "sms_push_flag"]].sum(axis=1)
for _c in ["followers", "organic_reach", "email_opens", "email_clicks", "seo_direct_sessions",
           "influencer_posts", "pr_mentions", "social_mentions", "review_count"]:
    _om[_c] = _omnp.nan
_om["not_covered_note"] = "RULE_ONLY_NO_OUTCOME (user choice); performance needs a real account"
_om["is_imputed"] = 1
owned_media_calendar_daily_df = _om

print("owned_media_calendar_daily_df:", owned_media_calendar_daily_df.shape,
      owned_media_calendar_daily_df["date"].min().date(), "->", owned_media_calendar_daily_df["date"].max().date())
owned_media_calendar_daily_df.to_csv("owned_media_calendar_daily_2015_2025.csv", index=False)
owned_media_rule_df


import matplotlib.pyplot as plt
from IPython.display import display
def _om_fields(df):
    return _ompd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() if df[c].notna().any() else None for c in df.columns],
        "max": [df[c].max() if df[c].notna().any() else None for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_o = owned_media_calendar_daily_df
print(f"=== owned_media_calendar_daily_df: {_o.shape[0]:,} rows x {_o.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_o['date'].min().date()} -> {_o['date'].max().date()} | วันหาย: {len(_ompd.date_range(_o['date'].min(), _o['date'].max())) - _o['date'].nunique()}")
print(f"แถวซ้ำทั้งแถว: {_o.duplicated().sum()} | date ซ้ำ: {_o['date'].duplicated().sum()}")
_omnull = _o.isna().sum()
print("คอลัมน์ว่างทั้งหมด (ตั้งใจ):", _omnull[_omnull == len(_o)].index.tolist())
display(_om_fields(_o))

_flag_cols = ["organic_post_facebook", "organic_post_instagram", "organic_post_tiktok", "organic_post_youtube",
              "email_send_flag", "line_oa_broadcast_flag", "sms_push_flag"]
print("จำนวนครั้งต่อปี:")
_omyr = _o.assign(year=_o["date"].dt.year).groupby("year")[_flag_cols].sum()
display(_omyr)
print("จำนวนครั้งแยกวันในสัปดาห์ (0=จันทร์):")
display(_o.assign(weekday=_o["date"].dt.day_of_week).groupby("weekday")[_flag_cols].sum())
print("ตรวจ: n_organic_posts = ผลรวมธงโพสต์ ->",
      bool((_o["n_organic_posts"] == _o[_flag_cols[:4]].sum(axis=1)).all()))
print("ตรวจ: SMS = วันเลขเบิ้ลใหญ่ทุกวัน ->", bool((_o["sms_push_flag"] == _o["is_mega_double_date"]).all()),
      "| วันเลขเบิ้ลใหญ่ทั้งหมด:", int(_o["is_mega_double_date"].sum()))
print("touchpoints ต่อวัน:", _o["n_owned_touchpoints"].value_counts().sort_index().to_dict())

_omfig, _omax = plt.subplots(1, 2, figsize=(15, 3.6))
_omyr.plot(ax=_omax[0], marker="o")
_omax[0].set_title("Owned-media sends/posts per year (rule)", loc="left"); _omax[0].legend(fontsize=7, frameon=False)
_o.assign(month=_o["date"].dt.month).groupby("month")["n_owned_touchpoints"].mean().plot(kind="bar", ax=_omax[1], color="#4C72B0")
_omax[1].set_title("Mean touchpoints per day by calendar month", loc="left")
for _ax in _omax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
