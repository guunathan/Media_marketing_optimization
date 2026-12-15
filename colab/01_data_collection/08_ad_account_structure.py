import datetime as _astdt
import glob as _astglob
import os as _astos
import numpy as _astnp
import pandas as _astpd

AST_START_MONTH = "2015-01"
AST_END_MONTH = _astpd.Timestamp(_astdt.date.today()).strftime("%Y-%m")
AST_SEED = 20261212
AST_ADSET_SCALE = 1.0
AST_CHANNELS = {
    "Facebook": ("META", "FB"), "Instagram": ("META", "IG"),
    "Google_Search": ("GOOGLE", "GS"), "YouTube": ("GOOGLE", "YT"),
    "TikTok": ("TIKTOK", "TT"),
}

try:
    _ast_lv = ds7["KAG_conversion_data.csv"].copy()
except (NameError, KeyError, TypeError):
    import kagglehub as _astkh
    _ast_path = _astkh.dataset_download("loveall/clicks-conversion-tracking")
    _ast_lv = _astpd.read_csv(_astglob.glob(_astos.path.join(_ast_path, "**", "KAG_conversion_data.csv"), recursive=True)[0])

lv_adset_template_df = (_ast_lv.groupby("fb_campaign_id", as_index=False)
    .agg(lv_campaign_id=("xyz_campaign_id", "first"), age=("age", "first"), gender=("gender", "first"),
         interest=("interest", "first"), n_ads=("ad_id", "size")))
_ast_tmpl_ids = sorted(lv_adset_template_df["lv_campaign_id"].unique())
_ast_rng = _astnp.random.default_rng(AST_SEED)

_ast_fam = _astpd.Series({ch: fam for ch, (fam, _) in AST_CHANNELS.items()})
ad_account_df = (_ast_fam.rename("platform_family").rename_axis("channel").reset_index()
    .groupby("platform_family", as_index=False).agg(channels=("channel", lambda s: ", ".join(s))))
ad_account_df.insert(0, "account_id", "ACT_" + ad_account_df["platform_family"] + "_001")
ad_account_df["is_imputed"] = 1

_ast_months = _astpd.period_range(AST_START_MONTH, AST_END_MONTH, freq="M")
_ast_c = _astpd.MultiIndex.from_product([list(AST_CHANNELS), _ast_months], names=["channel", "month"]).to_frame(index=False)
_ast_c["code"] = _ast_c["channel"].map({k: v[1] for k, v in AST_CHANNELS.items()})
_ast_c["account_id"] = "ACT_" + _ast_c["channel"].map(_ast_fam) + "_001"
_ast_c["lv_template_campaign_id"] = _ast_rng.choice(_ast_tmpl_ids, size=len(_ast_c))
_ast_c["campaign_id"] = "CMP_" + _ast_c["code"] + "_" + _ast_c["month"].dt.strftime("%Y%m")
_ast_c["campaign_name"] = (_ast_c["code"] + "_" + _ast_c["month"].dt.strftime("%Y-%m")
                           + "_T" + _ast_c["lv_template_campaign_id"].astype(str))
_ast_c["launch_date"] = _ast_c["month"].dt.start_time
_ast_c["end_date"] = _ast_c["month"].dt.end_time.dt.normalize()

_ast_pool = {t: g.reset_index(drop=True) for t, g in lv_adset_template_df.groupby("lv_campaign_id")}
_ast_parts = []
for _r in _ast_c.itertuples(index=False):
    _pool = _ast_pool[_r.lv_template_campaign_id]
    _k = max(1, int(round(len(_pool) * AST_ADSET_SCALE)))
    _idx = _ast_rng.choice(len(_pool), size=_k, replace=_k > len(_pool))
    _p = _pool.iloc[_idx].reset_index(drop=True)
    _p.insert(0, "campaign_id", _r.campaign_id)
    _p["adset_seq"] = _astnp.arange(1, _k + 1)
    _ast_parts.append(_p)
ad_adset_df = _astpd.concat(_ast_parts, ignore_index=True).rename(columns={"fb_campaign_id": "lv_fb_campaign_id"})
ad_adset_df = ad_adset_df.merge(_ast_c[["campaign_id", "channel", "code", "account_id", "month"]], on="campaign_id", how="left")
ad_adset_df["adset_id"] = ad_adset_df["campaign_id"].str.replace("CMP_", "AS_", regex=False) + "_" + ad_adset_df["adset_seq"].map("{:03d}".format)
ad_adset_df["adset_name"] = (ad_adset_df["code"] + "_" + ad_adset_df["month"].dt.strftime("%Y-%m") + "_"
                             + ad_adset_df["age"].astype(str) + "_" + ad_adset_df["gender"].astype(str)
                             + "_INT" + ad_adset_df["interest"].astype(str))
ad_adset_df["is_imputed"] = 1
ad_adset_df = ad_adset_df[["adset_id", "adset_name", "campaign_id", "account_id", "channel", "age", "gender",
                           "interest", "n_ads", "lv_fb_campaign_id", "lv_campaign_id", "is_imputed"]]

ad_ad_df = ad_adset_df.loc[ad_adset_df.index.repeat(ad_adset_df["n_ads"]),
                           ["adset_id", "campaign_id", "account_id", "channel"]].reset_index(drop=True)
ad_ad_df.insert(1, "ad_seq", ad_ad_df.groupby("adset_id").cumcount() + 1)
ad_ad_df.insert(0, "ad_id", ad_ad_df["adset_id"].str.replace("AS_", "AD_", regex=False) + "_" + ad_ad_df["ad_seq"].astype(str))
ad_ad_df["is_imputed"] = 1

_ast_c = _ast_c.merge(ad_adset_df.groupby("campaign_id").agg(n_adsets=("adset_id", "size"), n_ads=("n_ads", "sum")).reset_index(),
                      on="campaign_id", how="left")
ad_campaign_df = _ast_c.assign(month=_ast_c["month"].astype(str), is_imputed=1)[
    ["campaign_id", "campaign_name", "account_id", "channel", "month", "launch_date", "end_date",
     "lv_template_campaign_id", "n_adsets", "n_ads", "is_imputed"]]

for _n, _d in [("ad_account_df", ad_account_df), ("ad_campaign_df", ad_campaign_df),
               ("ad_adset_df", ad_adset_df), ("ad_ad_df", ad_ad_df)]:
    _d.to_csv(f"{_n.replace('_df', '')}_structure_sim.csv", index=False)
    print(f"{_n:15s}: {_d.shape}")
ad_adset_df.head(10)


import matplotlib.pyplot as plt
from IPython.display import display
def _ast_fields(df):
    return _astpd.DataFrame({
        "field_name": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values,
        "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns],
        "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns],
    })

for _name, _df, _key in [("ad_account_df", ad_account_df, "account_id"), ("ad_campaign_df", ad_campaign_df, "campaign_id"),
                         ("ad_adset_df", ad_adset_df, "adset_id"), ("ad_ad_df", ad_ad_df, "ad_id")]:
    print(f"\n=== {_name}: {_df.shape[0]:,} rows x {_df.shape[1]} columns ===")
    if "launch_date" in _df:
        print(f"ช่วงวันที่ : {_df['launch_date'].min().date()} -> {_df['end_date'].max().date()}")
    print(f"แถวซ้ำทั้งแถว: {_df.duplicated().sum()} | key ซ้ำ ({_key}): {_df.duplicated(_key).sum()}")
    print(f"null รวม  : {int(_df.isna().sum().sum())}")
    display(_ast_fields(_df))

_ast_chk = {
    "campaign -> account มีครบ": ad_campaign_df["account_id"].isin(ad_account_df["account_id"]).all(),
    "adset -> campaign มีครบ": ad_adset_df["campaign_id"].isin(ad_campaign_df["campaign_id"]).all(),
    "ad -> adset มีครบ": ad_ad_df["adset_id"].isin(ad_adset_df["adset_id"]).all(),
    "n_ads ใน adset = จำนวน ad จริง": (ad_ad_df.groupby("adset_id").size().reindex(ad_adset_df["adset_id"]).values
                                      == ad_adset_df["n_ads"].values).all(),
}
print("\nตรวจลำดับชั้น:"); [print(f"  {k}: {bool(v)}") for k, v in _ast_chk.items()]
print("adset ที่ targeting (age x gender x interest) ซ้ำกับ adset อื่นในแคมเปญเดียวกัน (% ของ adset): sim",
      round(ad_adset_df.duplicated(["campaign_id", "age", "gender", "interest"]).mean() * 100, 1),
      "| loveall", round(lv_adset_template_df.duplicated(["lv_campaign_id", "age", "gender", "interest"]).mean() * 100, 1))

print("\nจำนวนแคมเปญ / adset / ad แยกบัญชีและช่องทาง:")
display(ad_campaign_df.groupby(["account_id", "channel"]).agg(n_campaigns=("campaign_id", "size"),
        n_adsets=("n_adsets", "sum"), n_ads=("n_ads", "sum")))
print("แม่แบบ loveall ที่ถูกสุ่ม และจำนวน adset ต่อแคมเปญ:")
display(ad_campaign_df.groupby("lv_template_campaign_id").agg(n_campaigns=("campaign_id", "size"),
        adsets_per_campaign=("n_adsets", "first")))

def _ast_share(s):
    return (s.value_counts(normalize=True).sort_index() * 100).round(1)
for _col in ["n_ads", "age", "gender"]:
    print(f"สัดส่วน {_col} (% ของ adset): sim vs loveall")
    display(_astpd.DataFrame({"sim_%": _ast_share(ad_adset_df[_col]), "loveall_%": _ast_share(lv_adset_template_df[_col])}))
print("จำนวน interest ที่ไม่ซ้ำ: sim", ad_adset_df["interest"].nunique(), "| loveall", lv_adset_template_df["interest"].nunique())

_astfig, _astax = plt.subplots(1, 3, figsize=(16, 3.6))
ad_campaign_df.groupby(ad_campaign_df["launch_date"].dt.year)["n_adsets"].sum().plot.bar(ax=_astax[0], color="#257de0", width=0.8)
_astax[0].set_title("adsets per year (all channels)", loc="left"); _astax[0].set_xlabel("year")
_astpd.DataFrame({"sim": _ast_share(ad_adset_df["n_ads"]), "loveall": _ast_share(lv_adset_template_df["n_ads"])}).plot.bar(
    ax=_astax[1], color=["#257de0", "#f47230"], width=0.8)
_astax[1].set_title("ads per adset (% of adsets)", loc="left"); _astax[1].set_xlabel("ads")
ad_adset_df["interest"].value_counts().sort_index().plot.bar(ax=_astax[2], color="#2e9e5b", width=0.8)
_astax[2].set_title("adsets by interest code", loc="left"); _astax[2].set_xlabel("interest"); _astax[2].tick_params(axis="x", labelsize=6)
for _a in _astax:
    _a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
