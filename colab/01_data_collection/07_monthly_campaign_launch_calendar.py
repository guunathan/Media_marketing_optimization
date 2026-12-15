import datetime as _cldt
import numpy as _clnp
import pandas as _clpd

CL_START = _clpd.Timestamp("2015-01-01")
CL_END = _clpd.Timestamp(_cldt.date.today())

_cl_days = _clpd.DataFrame({"date": _clpd.date_range(CL_START, CL_END, freq="D")})
_cl_month = _cl_days["date"].dt.to_period("M")

campaign_launch_daily_df = _cl_days.assign(
    campaign_id=_cl_month.dt.strftime("M%Y-%m").values,
    launch_date=_cl_month.dt.start_time.values,
    end_date=_cl_month.dt.end_time.dt.normalize().values,
)
_cl = campaign_launch_daily_df
_cl["campaign_length_days"] = (_cl["end_date"] - _cl["launch_date"]).dt.days + 1
_cl["days_since_launch"] = (_cl["date"] - _cl["launch_date"]).dt.days
_cl["campaign_day"] = _cl["days_since_launch"] + 1
_cl["days_to_campaign_end"] = (_cl["end_date"] - _cl["date"]).dt.days
_cl["campaign_progress"] = (_cl["days_since_launch"] / (_cl["campaign_length_days"] - 1)).round(4)
_cl["is_launch_day"] = (_cl["days_since_launch"] == 0).astype(int)
_cl["is_first_week"] = (_cl["days_since_launch"] <= 6).astype(int)
_cl["is_last_week"] = (_cl["days_to_campaign_end"] <= 6).astype(int)
_cl["is_imputed"] = 1

campaign_launch_events_df = (_cl.groupby("campaign_id", as_index=False)
    .agg(launch_date=("launch_date", "first"), end_date=("end_date", "first"),
         campaign_length_days=("campaign_length_days", "first"), days_observed=("date", "size")))
campaign_launch_events_df["is_complete"] = (campaign_launch_events_df["days_observed"]
                                            == campaign_launch_events_df["campaign_length_days"]).astype(int)

_cl_w = _cl.assign(week_start=_cl["date"] - _clpd.to_timedelta(_cl["date"].dt.day_of_week, unit="D"))
campaign_launch_weekly_df = (_cl_w.groupby("week_start", as_index=False)
    .agg(n_days=("date", "size"),
         n_launches=("is_launch_day", "sum"),
         n_campaigns_in_week=("campaign_id", "nunique"),
         min_days_since_launch=("days_since_launch", "min"),
         max_days_since_launch=("days_since_launch", "max"),
         mean_days_since_launch=("days_since_launch", "mean"),
         first_week_days=("is_first_week", "sum"),
         last_week_days=("is_last_week", "sum")))
campaign_launch_weekly_df["mean_days_since_launch"] = campaign_launch_weekly_df["mean_days_since_launch"].round(2)
campaign_launch_weekly_df["has_launch"] = (campaign_launch_weekly_df["n_launches"] > 0).astype(int)
campaign_launch_weekly_df["is_imputed"] = 1

campaign_launch_daily_df.to_csv("campaign_launch_monthly_daily_2015_today.csv", index=False)
campaign_launch_weekly_df.to_csv("campaign_launch_monthly_weekly_2015_today.csv", index=False)
print("campaign_launch_events_df :", campaign_launch_events_df.shape)
print("campaign_launch_daily_df  :", campaign_launch_daily_df.shape,
      campaign_launch_daily_df["date"].min().date(), "->", campaign_launch_daily_df["date"].max().date())
print("campaign_launch_weekly_df :", campaign_launch_weekly_df.shape,
      campaign_launch_weekly_df["week_start"].min().date(), "->", campaign_launch_weekly_df["week_start"].max().date())
campaign_launch_daily_df.head(10)


import matplotlib.pyplot as plt
from IPython.display import display
def _cl_fields(df):
    return _clpd.DataFrame({
        "field_name": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values,
        "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns],
        "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns],
    })

for _name, _df, _key in [("campaign_launch_events_df", campaign_launch_events_df, "campaign_id"),
                         ("campaign_launch_daily_df", campaign_launch_daily_df, "date"),
                         ("campaign_launch_weekly_df", campaign_launch_weekly_df, "week_start")]:
    _dcol = {"campaign_id": "launch_date"}.get(_key, _key)
    print(f"\n=== {_name}: {_df.shape[0]:,} rows x {_df.shape[1]} columns ===")
    print(f"ช่วงวันที่ : {_df[_dcol].min().date()} -> {_df[_dcol].max().date()}")
    print(f"แถวซ้ำทั้งแถว: {_df.duplicated().sum()} | key ซ้ำ ({_key}): {_df.duplicated(_key).sum()}")
    print(f"null รวม  : {int(_df.isna().sum().sum())}")
    display(_cl_fields(_df))

_cl_ok = (campaign_launch_daily_df["days_since_launch"] == campaign_launch_daily_df["date"].dt.day - 1).all()
print("ตรวจกฎ days_since_launch = วันที่ของเดือน - 1 ทุกแถว:", bool(_cl_ok))

print("\nจำนวนแคมเปญต่อปี และแคมเปญที่ยังไม่จบ:")
display(campaign_launch_events_df.groupby(campaign_launch_events_df["launch_date"].dt.year)
        .agg(n_campaigns=("campaign_id", "size"), incomplete=("is_complete", lambda s: int((s == 0).sum()))))
print("ความยาวแคมเปญ (วัน):")
display(campaign_launch_events_df["campaign_length_days"].value_counts().sort_index().rename("n_campaigns").to_frame())
print("รายสัปดาห์: จำนวนสัปดาห์ที่มีวันเปิดแคมเปญ / ที่คร่อม 2 แคมเปญ")
display(_clpd.DataFrame({"has_launch": campaign_launch_weekly_df["has_launch"].value_counts().sort_index(),
                         "n_campaigns_in_week": campaign_launch_weekly_df["n_campaigns_in_week"].value_counts().sort_index()}).fillna(0).astype(int))

_clfig, _clax = plt.subplots(1, 3, figsize=(16, 3.6))
campaign_launch_daily_df["days_since_launch"].value_counts().sort_index().plot.bar(ax=_clax[0], color="#257de0", width=0.8)
_clax[0].set_title("days_since_launch (count of days)", loc="left"); _clax[0].set_xlabel("days")
campaign_launch_events_df["campaign_length_days"].value_counts().sort_index().plot.bar(ax=_clax[1], color="#f47230", width=0.6)
_clax[1].set_title("campaign length (count of campaigns)", loc="left"); _clax[1].set_xlabel("days")
campaign_launch_weekly_df["mean_days_since_launch"].plot.hist(ax=_clax[2], bins=30, color="#2e9e5b")
_clax[2].set_title("weekly mean days_since_launch", loc="left"); _clax[2].set_xlabel("days")
for _a in _clax:
    _a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
