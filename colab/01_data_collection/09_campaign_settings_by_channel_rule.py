import datetime as _csdt
import numpy as _csnp
import pandas as _cspd

CS_START_MONTH = "2015-01"
CS_END_MONTH = _cspd.Timestamp(_csdt.date.today()).strftime("%Y-%m")
CS_CODE = {"Facebook": "FB", "Instagram": "IG", "Google_Search": "GS", "YouTube": "YT", "TikTok": "TT"}
CS_FIXED = {"YouTube": "AWARENESS", "Google_Search": "CONVERSIONS"}
CS_CYCLE = ["AWARENESS", "CONSIDERATION", "CONVERSIONS"]
CS_CYCLE_OFFSET = {"Facebook": 0, "Instagram": 1, "TikTok": 2}
CS_OBJECTIVE_MAP = {
    "AWARENESS": ("TOFU", "REACH"),
    "CONSIDERATION": ("MOFU", "LINK_CLICKS"),
    "CONVERSIONS": ("BOFU", "CONVERSIONS"),
}

_cs_months = _cspd.period_range(CS_START_MONTH, CS_END_MONTH, freq="M")
_cs = _cspd.MultiIndex.from_product([list(CS_CODE), _cs_months], names=["channel", "month"]).to_frame(index=False)
_cs_mi = (_cs["month"].dt.year - 2015) * 12 + _cs["month"].dt.month - 1
_cs["campaign_id"] = "CMP_" + _cs["channel"].map(CS_CODE) + "_" + _cs["month"].dt.strftime("%Y%m")
_cs["campaign_objective"] = [
    CS_FIXED[ch] if ch in CS_FIXED else CS_CYCLE[(m + CS_CYCLE_OFFSET[ch]) % len(CS_CYCLE)]
    for ch, m in zip(_cs["channel"], _cs_mi)
]
_cs["funnel_stage"] = _cs["campaign_objective"].map(lambda o: CS_OBJECTIVE_MAP[o][0])
_cs["optimization_goal"] = _cs["campaign_objective"].map(lambda o: CS_OBJECTIVE_MAP[o][1])
_cs["buying_type"] = "AUCTION"
_cs["bid_strategy"] = "AUTO_LOWEST_COST"
_cs["bid_amount"] = _csnp.nan
_cs["launch_date"] = _cs["month"].dt.start_time
_cs["end_date"] = _cs["month"].dt.end_time.dt.normalize()
_cs["is_imputed"] = 1
campaign_setting_df = _cs.assign(month=_cs["month"].astype(str))[
    ["campaign_id", "channel", "month", "launch_date", "end_date", "campaign_objective", "funnel_stage",
     "optimization_goal", "buying_type", "bid_strategy", "bid_amount", "is_imputed"]]

_cs_days = _cspd.DataFrame({"date": _cspd.date_range(CS_START_MONTH + "-01", _cspd.Timestamp(_csdt.date.today()), freq="D")})
_cs_days["month"] = _cs_days["date"].dt.to_period("M").astype(str)
campaign_setting_daily_df = (_cs_days.merge(campaign_setting_df[["campaign_id", "channel", "month", "campaign_objective",
                                                                  "funnel_stage", "optimization_goal", "bid_strategy"]],
                                            on="month", how="left")
                             .drop(columns="month").sort_values(["date", "channel"]).reset_index(drop=True))
campaign_setting_daily_df["is_imputed"] = 1

campaign_setting_df.to_csv("campaign_setting_channel_rule.csv", index=False)
campaign_setting_daily_df.to_csv("campaign_setting_channel_rule_daily.csv", index=False)
print("campaign_setting_df       :", campaign_setting_df.shape, campaign_setting_df["month"].min(), "->", campaign_setting_df["month"].max())
print("campaign_setting_daily_df :", campaign_setting_daily_df.shape,
      campaign_setting_daily_df["date"].min().date(), "->", campaign_setting_daily_df["date"].max().date())
campaign_setting_df.head(10)


import matplotlib.pyplot as plt
from IPython.display import display
def _cs_fields(df):
    return _cspd.DataFrame({
        "field_name": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values,
        "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns],
        "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns],
    })

for _name, _df, _key, _dcol in [("campaign_setting_df", campaign_setting_df, ["campaign_id"], "launch_date"),
                                ("campaign_setting_daily_df", campaign_setting_daily_df, ["date", "channel"], "date")]:
    print(f"\n=== {_name}: {_df.shape[0]:,} rows x {_df.shape[1]} columns ===")
    print(f"ช่วงวันที่ : {_df[_dcol].min().date()} -> {_df[_dcol].max().date()}")
    print(f"แถวซ้ำทั้งแถว: {_df.duplicated().sum()} | key ซ้ำ ({' + '.join(_key)}): {_df.duplicated(_key).sum()}")
    _nn = _df.isna().sum()
    print(f"null รวม  : {int(_nn.sum())}" + (" (ทั้งหมดอยู่ที่ bid_amount เพราะ bid อัตโนมัติ ตั้งใจให้ว่าง)"
                                            if _nn.drop(labels=["bid_amount"], errors="ignore").sum() == 0 and _nn.sum() > 0 else ""))
    display(_cs_fields(_df))

print("\nจำนวนแคมเปญ: ช่องทาง x objective")
display(_cspd.crosstab(campaign_setting_df["channel"], campaign_setting_df["campaign_objective"], margins=True))
print("objective -> funnel_stage -> optimization_goal (ต้องเป็น 1 ต่อ 1):")
display(campaign_setting_df.groupby(["campaign_objective", "funnel_stage", "optimization_goal"]).size().rename("n_campaigns").to_frame())
_cs_m = campaign_setting_df.groupby("month")["funnel_stage"].nunique()
print("ทุกเดือนมีครบ 3 ชั้นของ funnel:", bool((_cs_m == 3).all()), f"({len(_cs_m)} เดือน)")
print("ตัวอย่าง 6 เดือนแรก (objective ของแต่ละช่องทาง):")
display(campaign_setting_df.pivot(index="month", columns="channel", values="campaign_objective").head(6))
try:
    print("campaign_id ตรงกับ ad_campaign_df ทุกตัว:",
          bool(set(campaign_setting_df["campaign_id"]) == set(ad_campaign_df["campaign_id"])))
except NameError:
    print("ยังไม่มี ad_campaign_df ในรอบนี้ -> ข้ามการเทียบ campaign_id")

_csfig, _csax = plt.subplots(1, 2, figsize=(14, 3.6))
campaign_setting_df["campaign_objective"].value_counts().reindex(CS_CYCLE).plot.bar(ax=_csax[0], color="#257de0", width=0.6)
_csax[0].set_title("campaigns by objective (all channels)", loc="left"); _csax[0].set_xlabel("")
(campaign_setting_daily_df.groupby(["channel", "funnel_stage"]).size().unstack(fill_value=0)
 .reindex(columns=["TOFU", "MOFU", "BOFU"], fill_value=0)
 .plot.barh(ax=_csax[1], stacked=True, color=["#257de0", "#f47230", "#2e9e5b"]))
_csax[1].set_title("days by funnel stage per channel", loc="left"); _csax[1].set_ylabel("")
for _a in _csax:
    _a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
