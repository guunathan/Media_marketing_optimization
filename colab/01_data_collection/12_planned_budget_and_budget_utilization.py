import datetime as _pbdt
import numpy as _pbnp
import pandas as _pbpd

PB_START_MONTH = "2015-01"
PB_END_MONTH = _pbpd.Timestamp(_pbdt.date.today()).strftime("%Y-%m")
PB_CODE = {"Facebook": "FB", "Instagram": "IG", "Google_Search": "GS", "YouTube": "YT", "TikTok": "TT"}
PB_TOLERANCE = 0.05

_pb_sim = result.df.copy()
if _pb_sim.index.name in ("date", "week_start"):
    _pb_sim = _pb_sim.reset_index()
_pb_sim = _pb_sim.rename(columns={_pb_sim.columns[0]: "date"})
_pb_sim["date"] = _pbpd.to_datetime(_pb_sim["date"])
_pb_spend = (_pb_sim.melt(id_vars="date", value_vars=[f"{ch}_spend" for ch in PB_CODE], var_name="channel", value_name="spend")
             .dropna(subset=["spend"]))
_pb_spend["channel"] = _pb_spend["channel"].str.replace("_spend", "", regex=False)
_pb_spend["month"] = _pb_spend["date"].dt.to_period("M").astype(str)
_pb_spend["year"] = _pb_spend["date"].dt.year

_pb_year = _pb_spend.groupby(["channel", "year"]).agg(year_spend=("spend", "sum"), year_sim_days=("spend", "size")).reset_index()
_pb_months = _pbpd.period_range(PB_START_MONTH, PB_END_MONTH, freq="M")
_pb = _pbpd.MultiIndex.from_product([list(PB_CODE), _pb_months], names=["channel", "month"]).to_frame(index=False)
_pb["campaign_id"] = "CMP_" + _pb["channel"].map(PB_CODE) + "_" + _pb["month"].dt.strftime("%Y%m")
_pb["year"] = _pb["month"].dt.year
_pb["days_in_month"] = _pb["month"].dt.days_in_month
_pb["month"] = _pb["month"].astype(str)
_pb = _pb.merge(_pb_year, on=["channel", "year"], how="left")
_pb = _pb.merge(_pb_spend.groupby(["channel", "month"]).agg(actual_spend=("spend", "sum"), sim_days=("spend", "size")).reset_index(),
                on=["channel", "month"], how="left")
_pb["sim_days"] = _pb["sim_days"].fillna(0).astype(int)
_pb["planned_budget"] = (_pb["year_spend"] / 12).round(2)
_pb["budget_utilization"] = (_pb["actual_spend"] / _pb["planned_budget"]).round(4)
_pb["budget_variance"] = (_pb["actual_spend"] - _pb["planned_budget"]).round(2)
_pb["plan_status"] = _pbnp.select(
    [_pb["budget_utilization"].isna(), _pb["budget_utilization"] > 1 + PB_TOLERANCE, _pb["budget_utilization"] < 1 - PB_TOLERANCE],
    ["NO_SIM_DATA", "OVER", "UNDER"], default="ON_PLAN")
_pb["is_partial_year"] = (_pb["year_sim_days"].fillna(0) < _pbpd.to_datetime(_pb["year"].astype(str) + "-12-31").dt.day_of_year).astype(int)
_pb["actual_spend"] = _pb["actual_spend"].round(2)
_pb["is_imputed"] = 1
planned_budget_monthly_df = _pb[["campaign_id", "channel", "month", "year", "days_in_month", "sim_days", "planned_budget",
                                 "actual_spend", "budget_utilization", "budget_variance", "plan_status", "is_partial_year",
                                 "is_imputed"]]

_pbd = _pb_spend.merge(planned_budget_monthly_df[["channel", "month", "campaign_id", "planned_budget", "days_in_month"]],
                       on=["channel", "month"], how="left").sort_values(["channel", "date"]).reset_index(drop=True)
_pbd["planned_daily"] = (_pbd["planned_budget"] / _pbd["days_in_month"]).round(2)
_pbd["spend_to_date"] = _pbd.groupby("campaign_id")["spend"].cumsum()
_pbd["plan_to_date"] = _pbd["planned_daily"] * _pbd["date"].dt.day
_pbd["pacing_vs_plan"] = (_pbd["spend_to_date"] / _pbd["plan_to_date"]).round(4)
_pbd["is_imputed"] = 1
planned_budget_daily_df = _pbd[["date", "channel", "campaign_id", "spend", "planned_daily", "spend_to_date", "plan_to_date",
                                "pacing_vs_plan", "is_imputed"]]

planned_budget_monthly_df.to_csv("planned_budget_monthly_flat_plan.csv", index=False)
planned_budget_daily_df.to_csv("planned_budget_daily_flat_plan.csv", index=False)
print("planned_budget_monthly_df:", planned_budget_monthly_df.shape, planned_budget_monthly_df["month"].min(), "->", planned_budget_monthly_df["month"].max())
print("planned_budget_daily_df  :", planned_budget_daily_df.shape,
      planned_budget_daily_df["date"].min().date(), "->", planned_budget_daily_df["date"].max().date())
planned_budget_monthly_df.head(12)


import matplotlib.pyplot as plt
from IPython.display import display
def _pb_fields(df):
    return _pbpd.DataFrame({
        "field_name": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values,
        "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns],
        "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns],
    })

for _name, _df, _key, _rng in [("planned_budget_monthly_df", planned_budget_monthly_df, ["campaign_id"], "month"),
                               ("planned_budget_daily_df", planned_budget_daily_df, ["date", "channel"], "date")]:
    print(f"\n=== {_name}: {_df.shape[0]:,} rows x {_df.shape[1]} columns ===")
    print(f"ช่วงวันที่ : {_df[_rng].min()} -> {_df[_rng].max()}")
    print(f"แถวซ้ำทั้งแถว: {_df.duplicated().sum()} | key ซ้ำ ({' + '.join(_key)}): {_df.duplicated(_key).sum()}")
    print(f"null รวม  : {int(_df.isna().sum().sum())}")
    display(_pb_fields(_df))

_m = planned_budget_monthly_df
_has = _m["plan_status"].ne("NO_SIM_DATA")
print("\nnull มาจากเดือนที่ไม่มี sim เท่านั้น:", bool(_m.loc[_has].isna().sum().sum() == 0),
      f"| เดือนไม่มี sim: {(~_has).sum() // len(PB_CODE)} เดือน x {len(PB_CODE)} ช่องทาง")
print("ตรวจ: แผนรวมทั้งปี = spend ทั้งปี (ปีที่มี sim):",
      bool(_pbnp.allclose(_m[_has].groupby(["channel", "year"])["planned_budget"].sum(),
                          _m[_has].groupby(["channel", "year"])["actual_spend"].sum(), rtol=1e-6)))
print("ปีที่ sim ไม่ครบปี (แผนของปีนั้นหารจาก spend ไม่ครบปี):", sorted(_m.loc[_has & _m["is_partial_year"].eq(1), "year"].unique().tolist()))
print("\nplan_status แยกช่องทาง:")
display(_pbpd.crosstab(_m["channel"], _m["plan_status"], margins=True))
print("budget_utilization สถิติแยกช่องทาง:")
display(_m[_has].groupby("channel")["budget_utilization"].describe().round(3))
print("utilization เฉลี่ยตามเดือนของปี (ฤดูกาลของ sim):")
display(_m[_has].assign(mon=_m["month"].str[5:]).pivot_table(index="mon", columns="channel", values="budget_utilization", aggfunc="mean").round(3))

_pbfig, _pbax = plt.subplots(1, 3, figsize=(16, 3.6))
for _ch, _g in _m[_has].groupby("channel"):
    _pbax[0].plot(_pbpd.to_datetime(_g["month"]), _g["budget_utilization"], lw=1, label=_ch)
_pbax[0].axhline(1, color="black", lw=0.8)
_pbax[0].set_title("budget_utilization by month", loc="left"); _pbax[0].legend(fontsize=7)
_m[_has]["budget_utilization"].plot.hist(ax=_pbax[1], bins=40, color="#257de0")
_pbax[1].axvspan(1 - PB_TOLERANCE, 1 + PB_TOLERANCE, color="#2e9e5b", alpha=0.2)
_pbax[1].set_title("utilization distribution (green = ON_PLAN)", loc="left")
planned_budget_daily_df["pacing_vs_plan"].clip(upper=3).plot.hist(ax=_pbax[2], bins=40, color="#f47230")
_pbax[2].set_title("daily pacing_vs_plan (clipped at 3)", loc="left")
for _a in _pbax:
    _a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
