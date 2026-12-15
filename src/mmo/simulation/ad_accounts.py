from __future__ import annotations

import datetime
import glob
import os

import kagglehub
import numpy as np
import pandas as pd

AST_START_MONTH = "2015-01"


AST_SEED = 20261212

AST_ADSET_SCALE = 1.0

AST_CHANNELS = {
    "Facebook": ("META", "FB"),
    "Instagram": ("META", "IG"),
    "Google_Search": ("GOOGLE", "GS"),
    "YouTube": ("GOOGLE", "YT"),
    "TikTok": ("TIKTOK", "TT"),
}


def build(ns: dict) -> dict:
    AST_END_MONTH = pd.Timestamp(datetime.date.today()).strftime("%Y-%m")
    ds7 = ns["ds7"]
    try:
        _ast_lv = ds7["KAG_conversion_data.csv"].copy()
    except (NameError, KeyError, TypeError):
        _ast_path = kagglehub.dataset_download("loveall/clicks-conversion-tracking")
        _ast_lv = pd.read_csv(glob.glob(os.path.join(_ast_path, "**", "KAG_conversion_data.csv"), recursive=True)[0])
    lv_adset_template_df = _ast_lv.groupby("fb_campaign_id", as_index=False).agg(
        lv_campaign_id=("xyz_campaign_id", "first"),
        age=("age", "first"),
        gender=("gender", "first"),
        interest=("interest", "first"),
        n_ads=("ad_id", "size"),
    )
    _ast_tmpl_ids = sorted(lv_adset_template_df["lv_campaign_id"].unique())
    _ast_rng = np.random.default_rng(AST_SEED)
    _ast_fam = pd.Series({ch: fam for ch, (fam, _) in AST_CHANNELS.items()})
    ad_account_df = (
        _ast_fam.rename("platform_family")
        .rename_axis("channel")
        .reset_index()
        .groupby("platform_family", as_index=False)
        .agg(channels=("channel", lambda s: ", ".join(s)))
    )
    ad_account_df.insert(0, "account_id", "ACT_" + ad_account_df["platform_family"] + "_001")
    ad_account_df["is_imputed"] = 1
    _ast_months = pd.period_range(AST_START_MONTH, AST_END_MONTH, freq="M")
    _ast_c = pd.MultiIndex.from_product([list(AST_CHANNELS), _ast_months], names=["channel", "month"]).to_frame(
        index=False
    )
    _ast_c["code"] = _ast_c["channel"].map({k: v[1] for k, v in AST_CHANNELS.items()})
    _ast_c["account_id"] = "ACT_" + _ast_c["channel"].map(_ast_fam) + "_001"
    _ast_c["lv_template_campaign_id"] = _ast_rng.choice(_ast_tmpl_ids, size=len(_ast_c))
    _ast_c["campaign_id"] = "CMP_" + _ast_c["code"] + "_" + _ast_c["month"].dt.strftime("%Y%m")
    _ast_c["campaign_name"] = (
        _ast_c["code"]
        + "_"
        + _ast_c["month"].dt.strftime("%Y-%m")
        + "_T"
        + _ast_c["lv_template_campaign_id"].astype(str)
    )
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
        _p["adset_seq"] = np.arange(1, _k + 1)
        _ast_parts.append(_p)
    ad_adset_df = pd.concat(_ast_parts, ignore_index=True).rename(columns={"fb_campaign_id": "lv_fb_campaign_id"})
    ad_adset_df = ad_adset_df.merge(
        _ast_c[["campaign_id", "channel", "code", "account_id", "month"]], on="campaign_id", how="left"
    )
    ad_adset_df["adset_id"] = (
        ad_adset_df["campaign_id"].str.replace("CMP_", "AS_", regex=False)
        + "_"
        + ad_adset_df["adset_seq"].map("{:03d}".format)
    )
    ad_adset_df["adset_name"] = (
        ad_adset_df["code"]
        + "_"
        + ad_adset_df["month"].dt.strftime("%Y-%m")
        + "_"
        + ad_adset_df["age"].astype(str)
        + "_"
        + ad_adset_df["gender"].astype(str)
        + "_INT"
        + ad_adset_df["interest"].astype(str)
    )
    ad_adset_df["is_imputed"] = 1
    ad_adset_df = ad_adset_df[
        [
            "adset_id",
            "adset_name",
            "campaign_id",
            "account_id",
            "channel",
            "age",
            "gender",
            "interest",
            "n_ads",
            "lv_fb_campaign_id",
            "lv_campaign_id",
            "is_imputed",
        ]
    ]
    ad_ad_df = ad_adset_df.loc[
        ad_adset_df.index.repeat(ad_adset_df["n_ads"]), ["adset_id", "campaign_id", "account_id", "channel"]
    ].reset_index(drop=True)
    ad_ad_df.insert(1, "ad_seq", ad_ad_df.groupby("adset_id").cumcount() + 1)
    ad_ad_df.insert(
        0, "ad_id", ad_ad_df["adset_id"].str.replace("AS_", "AD_", regex=False) + "_" + ad_ad_df["ad_seq"].astype(str)
    )
    ad_ad_df["is_imputed"] = 1
    _ast_c = _ast_c.merge(
        ad_adset_df.groupby("campaign_id").agg(n_adsets=("adset_id", "size"), n_ads=("n_ads", "sum")).reset_index(),
        on="campaign_id",
        how="left",
    )
    ad_campaign_df = _ast_c.assign(month=_ast_c["month"].astype(str), is_imputed=1)[
        [
            "campaign_id",
            "campaign_name",
            "account_id",
            "channel",
            "month",
            "launch_date",
            "end_date",
            "lv_template_campaign_id",
            "n_adsets",
            "n_ads",
            "is_imputed",
        ]
    ]
    for _n, _d in [
        ("ad_account_df", ad_account_df),
        ("ad_campaign_df", ad_campaign_df),
        ("ad_adset_df", ad_adset_df),
        ("ad_ad_df", ad_ad_df),
    ]:
        pass
    ad_adset_df.head(10)
    return {
        "AST_START_MONTH": AST_START_MONTH,
        "AST_END_MONTH": AST_END_MONTH,
        "AST_SEED": AST_SEED,
        "AST_ADSET_SCALE": AST_ADSET_SCALE,
        "AST_CHANNELS": AST_CHANNELS,
        "lv_adset_template_df": lv_adset_template_df,
        "ad_account_df": ad_account_df,
        "ad_adset_df": ad_adset_df,
        "ad_ad_df": ad_ad_df,
        "ad_campaign_df": ad_campaign_df,
    }
