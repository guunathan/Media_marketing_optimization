from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pysimmmulator import Simulate

from mmo.config import get_secret
from mmo.simulation.config import CONFIG, param_source_df
from mmo.simulation.market_cost import meta_daily_cpm_multiplier, search_daily_cpc_multiplier

log = logging.getLogger(__name__)

SEED = 42
META_CHANNELS = ("Facebook", "Instagram")
SEARCH_CHANNELS = ("Google_Search",)


def _date_span(config: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    bp = config["basic_params"]
    if bp.get("frequency_of_campaigns", 1) != 1:
        raise ValueError("market cost scalers need frequency_of_campaigns = 1 (one campaign per day)")
    start = pd.Timestamp(bp["start_date"].replace("/", "-"))
    return start, start + pd.Timedelta(days=int(bp["years"]) * 365 + 1)


def _campaign_dates(sim, spend_df: pd.DataFrame) -> pd.Series:
    d0 = pd.Timestamp(sim.basic_params.start_date)
    return pd.Series(d0 + pd.to_timedelta(spend_df["campaign_id"].astype(int), unit="D"))


def make_simulator(
    cpm_multiplier: pd.Series | None = None,
    cpc_multiplier: pd.Series | None = None,
    meta_channels=META_CHANNELS,
    search_channels=SEARCH_CHANNELS,
    fix_click_bug: bool = True,
) -> type[Simulate]:
    meta_chs, search_chs = list(meta_channels), list(search_channels)

    class MarketSimulate(Simulate):
        def simulate_media(self, spend_df, params):
            spend_df = super().simulate_media(spend_df=spend_df, params=params)
            freq = self.basic_params.frequency_of_campaigns
            if fix_click_bug:
                m = spend_df["channel"].isin(self.basic_params.channels_clicks)
                spend_df.loc[m, "lifetime_clicks"] = np.round(
                    spend_df.loc[m, "spend_channel"] / spend_df.loc[m, "noisy_cpc"], 0
                )
                spend_df.loc[m, "daily_clicks"] = np.round(spend_df.loc[m, "lifetime_clicks"] / freq, 0)
            if cpm_multiplier is not None:
                k = _campaign_dates(self, spend_df).map(cpm_multiplier).fillna(1.0).to_numpy()
                m = spend_df["channel"].isin(meta_chs).to_numpy()
                spend_df.loc[m, "true_cpm"] = spend_df.loc[m, "true_cpm"].to_numpy() * k[m]
                spend_df.loc[m, "noisy_cpm"] = spend_df.loc[m, "noisy_cpm"].to_numpy() * k[m]
                spend_df.loc[m, "lifetime_impressions"] = np.round(
                    spend_df.loc[m, "spend_channel"] / spend_df.loc[m, "noisy_cpm"] * 1000, 0
                )
                spend_df.loc[m, "daily_impressions"] = np.round(spend_df.loc[m, "lifetime_impressions"] / freq, 0)
            if cpc_multiplier is not None:
                k = _campaign_dates(self, spend_df).map(cpc_multiplier).fillna(1.0).to_numpy()
                m = spend_df["channel"].isin(search_chs).to_numpy()
                spend_df.loc[m, "true_cpc"] = spend_df.loc[m, "true_cpc"].to_numpy() * k[m]
                spend_df.loc[m, "noisy_cpc"] = spend_df.loc[m, "noisy_cpc"].to_numpy() * k[m]
                spend_df.loc[m, "lifetime_clicks"] = np.round(
                    spend_df.loc[m, "spend_channel"] / spend_df.loc[m, "noisy_cpc"], 0
                )
                spend_df.loc[m, "daily_clicks"] = np.round(spend_df.loc[m, "lifetime_clicks"] / freq, 0)
            return spend_df

    MarketSimulate.__name__ = "MarketSimulate"
    return MarketSimulate


@dataclass
class SimulationOptions:
    seed: int = SEED
    config: dict = field(default_factory=lambda: CONFIG)
    contact_email: str | None = None
    use_sec: bool = True
    meta_cpm_scaler: bool = True
    search_cpc_scaler: bool = True
    search_cpc_mode: str = "as_reported"
    drop_empty_reach_frequency: bool = True
    sec_kwargs: dict = field(default_factory=dict)


def market_multipliers(opts: SimulationOptions) -> tuple[pd.Series | None, pd.Series | None]:
    start, end = _date_span(opts.config)
    cpm = cpc = None
    if opts.meta_cpm_scaler:
        email = opts.contact_email or get_secret("META_CONTACT_EMAIL")
        cpm = meta_daily_cpm_multiplier(email, start, end, use_sec=opts.use_sec, **opts.sec_kwargs)
    if opts.search_cpc_scaler:
        cpc = search_daily_cpc_multiplier(start, end, mode=opts.search_cpc_mode)
    return cpm, cpc


def clean(df_raw: pd.DataFrame, drop_empty_reach_frequency: bool = True) -> pd.DataFrame:
    df = df_raw[df_raw.notna().all(axis=1)].copy()
    rf_cols = [c for c in df.columns if c.endswith(("_reach", "_frequency"))]
    empty = [c for c in rf_cols if (df[c] == 0).all()]
    return df.drop(columns=empty) if drop_empty_reach_frequency else df


def run(opts: SimulationOptions | None = None) -> dict:
    opts = opts or SimulationOptions()
    cpm, cpc = market_multipliers(opts)
    sim_cls = make_simulator(cpm, cpc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sim_cls(random_seed=opts.seed).run_with_config(config=opts.config)

    df = result.df.copy()
    if df.index.name in ("date", "week_start"):
        df = df.reset_index()
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    roi = pd.Series(result.channel_roi, name="true_roi").sort_values(ascending=False)
    log.info("simulated %s rows, true ROI %s", len(df), roi.round(3).to_dict())
    return {
        "Simulate": sim_cls,
        "CONFIG": opts.config,
        "SEED": opts.seed,
        "result": result,
        "df_raw": df,
        "df": clean(df, opts.drop_empty_reach_frequency),
        "date_col": date_col,
        "roi": roi,
        "cpm_mult": cpm,
        "gs_cpc_mult": cpc,
        "param_source_df": param_source_df.copy(),
    }
