import datetime as _bgdt
import numpy as _bgnp
import pandas as _bgpd

BG_START_MONTH = "2015-01"
BG_TODAY = _bgpd.Timestamp(_bgdt.date.today())
BG_END_MONTH = BG_TODAY.strftime("%Y-%m")
BG_CODE = {"Facebook": "FB", "Instagram": "IG", "Google_Search": "GS", "YouTube": "YT", "TikTok": "TT"}
BG_ATTRIBUTION = "7D_CLICK_1D_VIEW"
BG_CURRENCY, BG_TIMEZONE = "THB", "Asia/Bangkok"

_bg_sim = result.df.copy()
if _bg_sim.index.name in ("date", "week_start"):
    _bg_sim = _bg_sim.reset_index()
_bg_sim = _bg_sim.rename(columns={_bg_sim.columns[0]: "date"})
_bg_sim["date"] = _bgpd.to_datetime(_bg_sim["date"])
_bg_spend = (_bg_sim.melt(id_vars="date", value_vars=[f"{ch}_spend" for ch in BG_CODE], var_name="channel", value_name="spend")
             .dropna(subset=["spend"]))
_bg_spend["channel"] = _bg_spend["channel"].str.replace("_spend", "", regex=False)
_bg_spend["month"] = _bg_spend["date"].dt.to_period("M").astype(str)
print("spend จาก sim:", _bg_spend["date"].min().date(), "->", _bg_spend["date"].max().date(),
      f"| ตัดแถว spend ว่าง {len(_bg_sim) * len(BG_CODE) - len(_bg_spend)} แถว")

_bg_months = _bgpd.period_range(BG_START_MONTH, BG_END_MONTH, freq="M")
_bg = _bgpd.MultiIndex.from_product([list(BG_CODE), _bg_months], names=["channel", "month"]).to_frame(index=False)
_bg["campaign_id"] = "CMP_" + _bg["channel"].map(BG_CODE) + "_" + _bg["month"].dt.strftime("%Y%m")
_bg["launch_date"] = _bg["month"].dt.start_time
_bg["end_date"] = _bg["month"].dt.end_time.dt.normalize()
_bg["campaign_length_days"] = (_bg["end_date"] - _bg["launch_date"]).dt.days + 1
_bg["month"] = _bg["month"].astype(str)
_bg_m = (_bg_spend.groupby(["channel", "month"])
         .agg(lifetime_budget=("spend", "sum"), n_sim_days=("spend", "size"), max_daily_spend=("spend", "max")).reset_index())
_bg = _bg.merge(_bg_m, on=["channel", "month"], how="left")
_bg["n_sim_days"] = _bg["n_sim_days"].fillna(0).astype(int)
_bg["sim_coverage"] = (_bg["n_sim_days"] / _bg["campaign_length_days"]).round(4)
_bg["daily_budget"] = (_bg["lifetime_budget"] / _bg["n_sim_days"].replace(0, _bgnp.nan)).round(2)
_bg["lifetime_budget"] = _bg["lifetime_budget"].round(2)
_bg["budget_source"] = _bgnp.where(_bg["n_sim_days"] > 0, "PYSIMMMULATOR_SPEND", "NO_SIM_DATA")
_bg["budget_level"] = "CAMPAIGN"
_bg["budget_type"] = "LIFETIME"
_bg["status"] = _bgnp.where(_bg["end_date"] < BG_TODAY.normalize(), "COMPLETED", "ACTIVE")
_bg["attribution_setting"] = BG_ATTRIBUTION
_bg["currency"] = BG_CURRENCY
_bg["timezone"] = BG_TIMEZONE
_bg["is_test_campaign"] = 0
_bg["is_imputed"] = 1
campaign_budget_df = _bg[["campaign_id", "channel", "month", "launch_date", "end_date", "campaign_length_days",
                          "budget_level", "budget_type", "lifetime_budget", "daily_budget", "max_daily_spend",
                          "n_sim_days", "sim_coverage", "budget_source", "status", "attribution_setting",
                          "currency", "timezone", "is_test_campaign", "is_imputed"]]

campaign_budget_daily_df = (_bg_spend.merge(campaign_budget_df[["channel", "month", "campaign_id", "lifetime_budget", "daily_budget"]],
                                            on=["channel", "month"], how="left")
                            .sort_values(["channel", "date"]).reset_index(drop=True))
campaign_budget_daily_df["spend_to_date"] = campaign_budget_daily_df.groupby("campaign_id")["spend"].cumsum()
campaign_budget_daily_df["budget_pacing"] = (campaign_budget_daily_df["spend_to_date"] / campaign_budget_daily_df["lifetime_budget"]).round(4)
campaign_budget_daily_df["spend_vs_daily_budget"] = (campaign_budget_daily_df["spend"] / campaign_budget_daily_df["daily_budget"]).round(4)
campaign_budget_daily_df["is_imputed"] = 1
campaign_budget_daily_df = campaign_budget_daily_df[["date", "channel", "campaign_id", "spend", "daily_budget", "lifetime_budget",
                                                     "spend_to_date", "budget_pacing", "spend_vs_daily_budget", "is_imputed"]]

campaign_budget_df.to_csv("campaign_budget_from_sim_spend.csv", index=False)
campaign_budget_daily_df.to_csv("campaign_budget_from_sim_spend_daily.csv", index=False)
print("campaign_budget_df       :", campaign_budget_df.shape, campaign_budget_df["month"].min(), "->", campaign_budget_df["month"].max())
print("campaign_budget_daily_df :", campaign_budget_daily_df.shape,
      campaign_budget_daily_df["date"].min().date(), "->", campaign_budget_daily_df["date"].max().date())
campaign_budget_df.head(10)


import matplotlib.pyplot as plt
from IPython.display import display
def _bg_fields(df):
    return _bgpd.DataFrame({
        "field_name": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values,
        "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns],
        "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns],
    })

for _name, _df, _key, _dcol in [("campaign_budget_df", campaign_budget_df, ["campaign_id"], "launch_date"),
                                ("campaign_budget_daily_df", campaign_budget_daily_df, ["date", "channel"], "date")]:
    print(f"\n=== {_name}: {_df.shape[0]:,} rows x {_df.shape[1]} columns ===")
    print(f"ช่วงวันที่ : {_df[_dcol].min().date()} -> {_df[_dcol].max().date()}")
    print(f"แถวซ้ำทั้งแถว: {_df.duplicated().sum()} | key ซ้ำ ({' + '.join(_key)}): {_df.duplicated(_key).sum()}")
    print(f"null รวม  : {int(_df.isna().sum().sum())}")
    display(_bg_fields(_df))

_bg_nodata = campaign_budget_df["budget_source"].eq("NO_SIM_DATA")
print("\nnull ในงบมาจากเดือนที่ไม่มี sim เท่านั้น:",
      bool(campaign_budget_df.loc[~_bg_nodata, ["lifetime_budget", "daily_budget", "max_daily_spend"]].notna().all().all()),
      f"| เดือนไม่มี sim: {_bg_nodata.sum() // len(BG_CODE)} เดือน x {len(BG_CODE)} ช่องทาง")
print("เดือนที่ sim ไม่เต็มเดือน:")
display(campaign_budget_df.loc[(campaign_budget_df["sim_coverage"] > 0) & (campaign_budget_df["sim_coverage"] < 1),
                               ["campaign_id", "n_sim_days", "campaign_length_days", "sim_coverage"]])
print("ตรวจ: งบรวมทั้งหมด = spend รวมของ sim:",
      bool(_bgnp.isclose(campaign_budget_df["lifetime_budget"].sum(), _bg_spend["spend"].sum(), rtol=1e-6)))
print("ตรวจ: budget_pacing วันสุดท้ายของทุกแคมเปญ = 1:",
      bool(_bgnp.allclose(campaign_budget_daily_df.groupby("campaign_id")["budget_pacing"].last(), 1.0)))
print("status:"); display(campaign_budget_df["status"].value_counts().to_frame())

print("lifetime_budget ต่อปี แยกช่องทาง (หน่วยตาม sim, ติดป้าย THB เป็นสมมติฐาน):")
_bg_year = (campaign_budget_df.assign(year=campaign_budget_df["launch_date"].dt.year)
            .pivot_table(index="year", columns="channel", values="lifetime_budget", aggfunc=lambda s: s.sum(min_count=1)).round(0))
display(_bg_year)
print("daily_budget สถิติแยกช่องทาง:")
display(campaign_budget_df.groupby("channel")["daily_budget"].describe().round(0))

_bgfig, _bgax = plt.subplots(1, 3, figsize=(16, 3.6))
(campaign_budget_df.pivot(index="launch_date", columns="channel", values="lifetime_budget") / 1e6).plot(ax=_bgax[0], lw=1)
_bgax[0].set_title("lifetime_budget per month (millions)", loc="left"); _bgax[0].set_xlabel(""); _bgax[0].legend(fontsize=7)
(campaign_budget_df.groupby("launch_date")["lifetime_budget"].sum(min_count=1)
 .pipe(lambda s: campaign_budget_df.assign(share=campaign_budget_df["lifetime_budget"] / campaign_budget_df["launch_date"].map(s)))
 .pivot(index="launch_date", columns="channel", values="share")
 .plot.area(ax=_bgax[1], lw=0))
_bgax[1].set_title("budget share by channel", loc="left"); _bgax[1].set_xlabel(""); _bgax[1].legend(fontsize=7)
campaign_budget_daily_df["spend_vs_daily_budget"].clip(upper=4).plot.hist(ax=_bgax[2], bins=40, color="#2e9e5b")
_bgax[2].set_title("daily spend / daily_budget (clipped at 4)", loc="left")
for _a in _bgax:
    _a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
