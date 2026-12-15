import sys, logging, warnings, os, re, time, json, html, glob
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import holidays
import kagglehub
import pysimmmulator
from pysimmmulator import Simulate
from IPython.display import display


_META_SEED_ROWS = [
    ("2015Q3", "Worldwide", -10, 61, "2015-11-04"),
    ("2016Q3", "Worldwide",  50,  6, "2016-11-02"),
    ("2026Q3", "Worldwide",  10, 14, "2026-10-21"),
    ("2025Q3", "Asia-Pacific", 23,  1, None),
    ("2025Q4", "Asia-Pacific", 24, -2, None),
    ("2026Q1", "Asia-Pacific", 23,  5, None),
    ("2026Q2", "Asia-Pacific", 17,  1, None),
    ("2026Q3", "Asia-Pacific", 14,  1, "2026-10-21"),
]
_META_CIK = "0001326801"
_NUM = r"(increased|decreased|grew|declined|rose|fell)\s+(?:by\s+)?(?:approximately\s+)?(\d+(?:\.\d+)?)\s?%"
_META_RX = {"impressions_yoy": re.compile(r"ad impressions[^.%]{0,160}?" + _NUM, re.I),
            "price_yoy": re.compile(r"(?:average )?price per ad[^.%]{0,160}?" + _NUM, re.I)}


def _meta_quarterly_from_sec(contact_email, cache_dir="sec_cache", start="2014-01-01"):
    if not contact_email or "example.com" in contact_email or "@" not in contact_email:
        raise ValueError("ใส่อีเมลจริงใน contact_email (SEC บังคับให้มีใน User-Agent)")
    headers = {"User-Agent": f"personal-mmm-research {contact_email}", "Accept-Encoding": "gzip, deflate"}
    cache = Path(cache_dir); cache.mkdir(exist_ok=True)

    def get(url):
        p = cache / re.sub(r"[^A-Za-z0-9._-]", "_", url)[-180:]
        if p.exists():
            return p.read_text(encoding="utf-8", errors="ignore")
        time.sleep(0.25)
        r = requests.get(url, headers=headers, timeout=60); r.raise_for_status()
        p.write_bytes(r.content)
        return r.content.decode("utf-8", errors="ignore")

    def to_text(s):
        s = re.sub(r"(?is)<(script|style).*?</\1>", " ", s)
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s)).replace("\xa0", " "))

    def extract(text):
        out = {}
        for k, rx in _META_RX.items():
            m = rx.search(text)
            out[k] = ((-1.0 if m.group(1).lower() in ("decreased", "declined", "fell") else 1.0) * float(m.group(2))) if m else np.nan
        return out

    def base(acc):
        return f"https://www.sec.gov/Archives/edgar/data/{int(_META_CIK)}/{acc.replace('-', '')}/"

    sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{_META_CIK}.json"))
    parts = [pd.DataFrame(sub["filings"]["recent"])]
    parts += [pd.DataFrame(json.loads(get(f"https://data.sec.gov/submissions/{f['name']}"))) for f in sub["filings"].get("files", [])]
    fl = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    fl["filingDate"] = pd.to_datetime(fl["filingDate"])
    fl["reportDate"] = pd.to_datetime(fl["reportDate"], errors="coerce")
    fl = fl[fl["filingDate"] >= start]

    k8 = fl[(fl["form"] == "8-K") & fl["items"].fillna("").str.contains("2.02", regex=False)].copy()
    k8["quarter"] = k8["filingDate"].dt.to_period("Q") - 1
    release = k8.groupby("quarter")["filingDate"].min()

    rows = []
    for _, r in k8.iterrows():
        items = json.loads(get(base(r["accessionNumber"]) + "index.json"))["directory"]["item"]
        ex = sorted(i["name"] for i in items
                    if re.search(r"ex-?99|exhibit99|ex991", i["name"], re.I) and i["name"].lower().endswith((".htm", ".html")))
        if ex:
            rows.append({"quarter": r["quarter"], "region": "Worldwide", "prio": 1,
                         **extract(to_text(get(base(r["accessionNumber"]) + ex[0])))})
    for _, r in fl[(fl["form"] == "10-Q") & fl["reportDate"].notna()].iterrows():
        rows.append({"quarter": r["reportDate"].to_period("Q"), "region": "Worldwide", "prio": 2,
                     **extract(to_text(get(base(r["accessionNumber"]) + r["primaryDocument"])))})
    return pd.DataFrame(rows), release

def build_meta_market_cost_quarterly(contact_email, region="Asia-Pacific", use_sec=True):
    seed = pd.DataFrame(list(_META_SEED_ROWS),
                        columns=["quarter", "region", "impressions_yoy", "price_yoy", "release_date"])
    seed["quarter"] = pd.PeriodIndex(seed["quarter"], freq="Q")
    seed["release_date"] = pd.to_datetime(seed["release_date"])
    seed["prio"] = 0
    if use_sec:
        sec_rows, release = _meta_quarterly_from_sec(contact_email)
    else:
        sec_rows, release = pd.DataFrame(), pd.Series(dtype="datetime64[ns]")
    frames = [seed.drop(columns="release_date")] + ([sec_rows] if not sec_rows.empty else [])
    q = pd.concat(frames, ignore_index=True).dropna(subset=["price_yoy"])
    q = q.sort_values("prio").groupby(["region", "quarter"], as_index=False).first()

    qs = pd.period_range("2014Q1", q["quarter"].max(), freq="Q")
    ww = q[q["region"] == "Worldwide"].set_index("quarter").reindex(qs)
    rg = q[q["region"] == region].set_index("quarter").reindex(qs)
    f = pd.DataFrame(index=qs)
    f["is_proxy"] = (rg["price_yoy"].isna() & ww["price_yoy"].notna()).astype(bool)
    for c in ["price_yoy", "impressions_yoy"]:
        f[c] = rg[c].astype(float).fillna(ww[c].astype(float))

    def chain(g):
        idx = pd.Series(np.nan, index=qs)
        idx[qs.year == 2014] = 100.0
        for t in qs[4:]:
            idx[t] = idx[t - 4] * (1 + g[t] / 100)
        return idx
    for c, name in [("price_yoy", "price_index"), ("impressions_yoy", "impressions_index")]:
        f[name] = np.exp(np.log(chain(f[c])).rolling(4).mean())

    rel = pd.Series(pd.NaT, index=qs, dtype="datetime64[ns]")
    rel = rel.fillna(pd.Series(release, dtype="datetime64[ns]").reindex(qs))
    rel = rel.fillna(seed.dropna(subset=["release_date"]).groupby("quarter")["release_date"].min()
                     .astype("datetime64[ns]").reindex(qs))
    fallback = pd.Series(qs.end_time.normalize() + pd.Timedelta(days=35), index=qs).astype("datetime64[ns]")
    f["available_from"] = rel.fillna(fallback) + pd.Timedelta(days=1)
    f = f.reset_index(names="source_quarter")
    f["source_quarter"] = f["source_quarter"].astype(str)
    return f.sort_values("available_from").reset_index(drop=True)

def meta_daily_cpm_multiplier(contact_email, start, end, region="Asia-Pacific", use_sec=True):
    f = build_meta_market_cost_quarterly(contact_email, region=region, use_sec=use_sec)
    q = pd.PeriodIndex(f["source_quarter"], freq="Q")
    mid = pd.Series(f["price_index"].values, index=q.start_time + (q.end_time - q.start_time) / 2).dropna().sort_index()
    if len(mid) < 2:
        raise ValueError("ข้อมูล price index ไม่พอ (ต้องมีอย่างน้อย 2 ไตรมาส)")
    days = pd.date_range(start, end, freq="D")
    x = mid.index.values.astype("datetime64[D]").astype(np.int64)
    v = np.interp(days.values.astype("datetime64[D]").astype(np.int64), x, mid.values)
    m = pd.Series(v, index=days, name="cpm_multiplier")
    return m / m.mean()

def uninstall_cpm_scaler(Simulate):
    if hasattr(Simulate, "_pre_cpm_simulate_media"):
        Simulate.simulate_media = Simulate._pre_cpm_simulate_media
        del Simulate._pre_cpm_simulate_media

def install_cpm_scaler(Simulate, config, contact_email, channels=("Facebook", "Instagram"),
                       region="Asia-Pacific", use_sec=True):
    bp = config["basic_params"]
    missing = [c for c in channels if c not in bp["channels_impressions"]]
    if missing:
        raise ValueError(f"ช่องทาง {missing} ไม่อยู่ใน channels_impressions ของ CONFIG")
    if bp.get("frequency_of_campaigns", 1) != 1:
        raise ValueError("ใช้ได้กับ frequency_of_campaigns = 1 เท่านั้น (1 แคมเปญ = 1 วัน)")
    start = pd.Timestamp(bp["start_date"].replace("/", "-"))
    end = start + pd.Timedelta(days=int(bp["years"]) * 365 + 1)
    mult = meta_daily_cpm_multiplier(contact_email, start, end, region=region, use_sec=use_sec)

    uninstall_cpm_scaler(Simulate)
    prev = Simulate.simulate_media
    Simulate._pre_cpm_simulate_media = prev
    chs = list(channels)

    def simulate_media_market_cpm(self, spend_df, params):
        spend_df = prev(self, spend_df=spend_df, params=params)
        d0 = pd.Timestamp(self.basic_params.start_date)
        dates = d0 + pd.to_timedelta(spend_df["campaign_id"].astype(int), unit="D")
        k = pd.Series(dates).map(mult).fillna(1.0).to_numpy()
        m = spend_df["channel"].isin(chs).to_numpy()
        spend_df.loc[m, "true_cpm"] = spend_df.loc[m, "true_cpm"].to_numpy() * k[m]
        spend_df.loc[m, "noisy_cpm"] = spend_df.loc[m, "noisy_cpm"].to_numpy() * k[m]
        spend_df.loc[m, "lifetime_impressions"] = np.round(
            spend_df.loc[m, "spend_channel"] / spend_df.loc[m, "noisy_cpm"] * 1000, 0)
        f = self.basic_params.frequency_of_campaigns
        spend_df.loc[m, "daily_impressions"] = np.round(spend_df.loc[m, "lifetime_impressions"] / f, 0)
        return spend_df

    Simulate.simulate_media = simulate_media_market_cpm
    print(f"CPM scaler ON: {chs} | multiplier {mult.min():.2f}-{mult.max():.2f} "
          f"({mult.index.min().date()} ถึง {mult.index.max().date()})")
    return mult


_GS_CPC_ROWS = [
    ("2015Q1", -13, "10-Q", "Google websites"), ("2015Q2", -16, "10-Q", "Google websites"),
    ("2015Q3", -16, "10-Q", "Google websites"), ("2015Q4", -16, "8-K",  "Q4'15 press release"),
    ("2016Q1", -11, "10-Q", "recast in 2017 10-Q"), ("2016Q2", -8, "10-Q", "recast in 2017 10-Q"),
    ("2016Q3", -12, "10-Q", "recast in 2017 10-Q"), ("2016Q4", -18, "10-Q", "recast in 2017 10-Q"),
    ("2017Q1", -21, "10-Q", "Google properties"), ("2017Q2", -26, "10-Q", "Google properties"),
    ("2017Q3", -21, "10-Q", "Google properties"), ("2017Q4", -16, "8-K",  "Q4'17 press release"),
    ("2018Q1", -19, "10-Q", "Google properties"), ("2018Q2", -22, "10-Q", "Google properties"),
    ("2018Q3", -28, "10-Q", "Google properties"), ("2018Q4", -29, "8-K",  "Q4'18 press release"),
    ("2019Q1", -19, "10-Q", "Google properties"), ("2019Q2", -11, "10-Q", "Google properties"),
    ("2019Q3",  -2, "10-Q", "Google properties"), ("2019Q4",   3, "derived", "FY -7, 9M -11"),
    ("2020Q1",  -4, "10-Q", "Google properties"), ("2020Q2", -15, "10-Q", "Google properties"),
    ("2020Q3", -15, "10-Q", "Google properties"), ("2020Q4", -15, "derived", "FY -10 (ไม่รวม YouTube), 9M -8"),
    ("2021Q1",   3, "10-Q", "Search & other"), ("2021Q2",  31, "10-Q", "Search & other"),
    ("2021Q3",  18, "10-Q", "Search & other"), ("2021Q4",  10, "derived", "FY 15, 9M 17"),
    ("2022Q1",   8, "10-Q", "Search & other"), ("2022Q2",   0, "10-Q", "Search & other"),
    ("2022Q3",  -5, "10-Q", "Search & other"), ("2022Q4",  -6, "derived", "FY -1, 9M 1"),
    ("2023Q1",  -7, "10-Q", "Search & other"), ("2023Q2",  -3, "10-Q", "Search & other"),
    ("2023Q3",   4, "10-Q", "Search & other"), ("2023Q4",   9, "derived", "FY 1, 9M -2"),
    ("2024Q1",   8, "10-Q", "Search & other"), ("2024Q2",   7, "10-Q", "Search & other"),
    ("2024Q3",   8, "10-Q", "Search & other"), ("2024Q4",   4, "derived", "FY 7, 9M 8"),
    ("2025Q1",   7, "10-Q", "Search & other"), ("2025Q2",   8, "10-Q", "Search & other"),
    ("2025Q3",   7, "10-Q", "Search & other"), ("2025Q4",   7, "derived", "FY 7, 9M 7"),
    ("2026Q1",   5, "10-Q", "Search & other"), ("2026Q2",   3, "10-Q", "Search & other"),
    ("2026Q3",   4, "10-Q", "Search & other"),
]

def build_search_cpc_quarterly(mode="as_reported"):
    if mode not in ("as_reported", "post2020_only"):
        raise ValueError("mode ต้องเป็น 'as_reported' หรือ 'post2020_only'")
    gs_q = pd.DataFrame(_GS_CPC_ROWS, columns=["quarter", "cpc_yoy", "source_type", "note"])
    gs_q["quarter"] = pd.PeriodIndex(gs_q["quarter"], freq="Q")
    gs_q = gs_q.set_index("quarter")
    if mode == "post2020_only":
        gs_q.loc[gs_q.index < pd.Period("2020Q4", freq="Q"), "cpc_yoy"] = 0.0
    qs = pd.period_range("2014Q1", gs_q.index.max(), freq="Q")
    g = gs_q["cpc_yoy"].reindex(qs).astype(float)
    lvl = pd.Series(np.nan, index=qs)
    lvl[qs.year == 2014] = 100.0
    for t in qs[4:]:
        lvl[t] = lvl[t - 4] * (1 + g[t] / 100)
    out = gs_q.reindex(qs)
    out["cpc_level"] = lvl
    out["cpc_index"] = np.exp(np.log(lvl).rolling(4).mean())
    return out.reset_index(names="source_quarter")

def search_daily_cpc_multiplier(start, end, mode="as_reported"):
    gs_f = build_search_cpc_quarterly(mode).dropna(subset=["cpc_index"])
    q = pd.PeriodIndex(gs_f["source_quarter"], freq="Q")
    mid = pd.Series(gs_f["cpc_index"].values, index=q.start_time + (q.end_time - q.start_time) / 2).sort_index()
    days = pd.date_range(start, end, freq="D")
    x = mid.index.values.astype("datetime64[D]").astype(np.int64)
    v = np.interp(days.values.astype("datetime64[D]").astype(np.int64), x, mid.values)
    m = pd.Series(v, index=days, name="cpc_multiplier")
    return m / m.mean()

def uninstall_search_cpc_scaler(Simulate):
    cur = Simulate.simulate_media
    if getattr(cur, "_is_search_cpc_scaler", False):
        Simulate.simulate_media = cur._gs_prev
    if hasattr(Simulate, "_pre_cpc_simulate_media"):
        del Simulate._pre_cpc_simulate_media

def install_search_cpc_scaler(Simulate, config, channels=("Google_Search",), mode="as_reported"):
    bp = config["basic_params"]
    missing = [c for c in channels if c not in bp["channels_clicks"]]
    if missing:
        raise ValueError(f"ช่องทาง {missing} ไม่อยู่ใน channels_clicks ของ CONFIG")
    if bp.get("frequency_of_campaigns", 1) != 1:
        raise ValueError("ใช้ได้กับ frequency_of_campaigns = 1 เท่านั้น")
    start = pd.Timestamp(bp["start_date"].replace("/", "-"))
    end = start + pd.Timedelta(days=int(bp["years"]) * 365 + 1)
    gs_mult = search_daily_cpc_multiplier(start, end, mode=mode)

    uninstall_search_cpc_scaler(Simulate)
    prev = Simulate.simulate_media
    Simulate._pre_cpc_simulate_media = prev
    gs_chs = list(channels)

    def simulate_media_market_cpc(self, spend_df, params):
        spend_df = prev(self, spend_df=spend_df, params=params)
        d0 = pd.Timestamp(self.basic_params.start_date)
        dates = d0 + pd.to_timedelta(spend_df["campaign_id"].astype(int), unit="D")
        k = pd.Series(dates).map(gs_mult).fillna(1.0).to_numpy()
        m = spend_df["channel"].isin(gs_chs).to_numpy()
        spend_df.loc[m, "true_cpc"] = spend_df.loc[m, "true_cpc"].to_numpy() * k[m]
        spend_df.loc[m, "noisy_cpc"] = spend_df.loc[m, "noisy_cpc"].to_numpy() * k[m]
        spend_df.loc[m, "lifetime_clicks"] = np.round(spend_df.loc[m, "spend_channel"] / spend_df.loc[m, "noisy_cpc"], 0)
        spend_df.loc[m, "daily_clicks"] = np.round(spend_df.loc[m, "lifetime_clicks"] / self.basic_params.frequency_of_campaigns, 0)
        return spend_df

    simulate_media_market_cpc._is_search_cpc_scaler = True
    simulate_media_market_cpc._gs_prev = prev
    Simulate.simulate_media = simulate_media_market_cpc
    print(f"Search CPC scaler ON ({mode}): {gs_chs} | multiplier {gs_mult.min():.2f}-{gs_mult.max():.2f} "
          f"({gs_mult.index.min().date()} ถึง {gs_mult.index.max().date()}) | YouTube/TikTok: CPM คงที่")
    return gs_mult


TH_USD_THB = 33.0
TH_AOV_THB = 500
_FB_CPM_THB = round((1.20 + 3.20) / 2 * TH_USD_THB, 1)

CONFIG = {
    "basic_params": {
        "years": 11,
        "channels_impressions": ["Facebook", "Instagram", "TikTok", "YouTube"],
        "channels_clicks": ["Google_Search"],
        "frequency_of_campaigns": 1,
        "start_date": "2015/1/1",
        "true_cvr": {"Facebook": 0.0003682, "Instagram": 0.0004832, "TikTok": 0.0001692,
                     "YouTube": 0.001626, "Google_Search": 0.0818},
        "revenue_per_conv": TH_AOV_THB,
    },
    "baseline_params": {
        "base_p": 100000, "trend_p": 100000, "temp_var": 8,
        "temp_coef_mean": 20, "temp_coef_sd": 3, "error_std": 90,
    },
    "ad_spend_params": {
        "campaign_spend_mean": 329000,
        "campaign_spend_std": 100000,
        "max_min_proportion_on_each_channel": {
            "Facebook":  {"min": 0.10, "max": 0.35},
            "Instagram": {"min": 0.05, "max": 0.25},
            "TikTok":    {"min": 0.05, "max": 0.20},
            "YouTube":   {"min": 0.01, "max": 0.10},
        },
    },
    "media_params": {
        "true_cpm": {"Facebook": _FB_CPM_THB, "Instagram": round(_FB_CPM_THB * 5.00 / 3.50, 1),
                     "TikTok": round(_FB_CPM_THB * 6.0 / 13.65, 1), "YouTube": round(_FB_CPM_THB * 12.50 / 3.50, 1)},
        "true_cpc": {"Google_Search": 6.7},
        "noisy_cpm_cpc": {
            "Facebook": {"loc": 0.0, "scale": round(_FB_CPM_THB * 0.25 / 3.50, 3)},
            "Instagram": {"loc": 0.0, "scale": round(_FB_CPM_THB * 5.00 / 3.50 * 0.5 / 5.00, 3)},
            "TikTok": {"loc": 0.0, "scale": round(_FB_CPM_THB * 6.0 / 13.65 * 1.0 / 6.50, 3)},
            "YouTube": {"loc": 0.0, "scale": round(_FB_CPM_THB * 12.50 / 3.50 * 1.0 / 12.50, 3)},
            "Google_Search": {"loc": 0.0, "scale": round(6.7 * 0.25 / 2.60, 3)},
        },
    },
    "cvr_params": {
        "noisy_cvr": {
            "Facebook": {"loc": 0.0, "scale": 0.01}, "Instagram": {"loc": 0.0, "scale": 0.01},
            "TikTok": {"loc": 0.0, "scale": 0.005}, "YouTube": {"loc": 0.0, "scale": 0.0025},
            "Google_Search": {"loc": 0.0, "scale": 0.01},
        },
    },
    "adstock_params": {
        "adstock": {
            "Facebook": {"type": "geometric", "params": {"lambda": 0.10}},
            "Instagram": {"type": "geometric", "params": {"lambda": 0.12}},
            "TikTok": {"type": "geometric", "params": {"lambda": 0.15}},
            "YouTube": {"type": "geometric", "params": {"lambda": 0.20}},
            "Google_Search": {"type": "geometric", "params": {"lambda": 0.08}},
        },
        "saturation": {
            "Facebook": {"type": "scurve", "params": {"alpha": 4.0, "gamma": 0.20}},
            "Instagram": {"type": "scurve", "params": {"alpha": 3.0, "gamma": 0.25}},
            "TikTok": {"type": "scurve", "params": {"alpha": 2.0, "gamma": 0.40}},
            "YouTube": {"type": "scurve", "params": {"alpha": 3.0, "gamma": 0.30}},
            "Google_Search": {"type": "scurve", "params": {"alpha": 1.0, "gamma": 0.50}},
        },
    },
    "output_params": {"aggregation_level": "daily"},
}

CFG_TARGET_CVR = {"Facebook": 0.845 * 0.152 * 0.422 * 0.468, "Instagram": 0.845 * 0.152 * 0.422 * 0.468,
                  "TikTok": 0.845 * 0.152 * 0.422 * 0.468, "Google_Search": 0.0818}
CFG_TARGET_ROAS = {"Facebook": 1.88, "Instagram": 1.52, "TikTok": 1.47, "YouTube": 2.04, "Google_Search": 3.18}
_mp = CONFIG["media_params"]
param_source_df = pd.DataFrame([
    ("Facebook", "CPM", _mp["true_cpm"]["Facebook"], "Stackmatix FB CPM by country 2026: ไทย $1.20-3.20 x 33", "https://stackmatix.com/blog/facebook-ads-cpm-by-country-2026"),
    ("Instagram", "CPM", _mp["true_cpm"]["Instagram"], "FB x 1.43 (ไม่พบค่าไทย)", ""),
    ("TikTok", "CPM", _mp["true_cpm"]["TikTok"], "FB ไทย x WordStream TikTok $6 / Stackmatix FB สหรัฐฯ $13.65", "https://www.wordstream.com/blog/tiktok-ads-cost"),
    ("YouTube", "CPM", _mp["true_cpm"]["YouTube"], "FB x 3.57 (ไม่พบค่าไทย)", ""),
    ("Google_Search", "CPC", _mp["true_cpc"]["Google_Search"], "Relevant Audience ค่ามัธยฐาน CPC ไทย", "https://www.relevantaudience.com"),
    ("all", "AOV", TH_AOV_THB, "ค่าสมมติ (ไม่พบ AOV ไทยทางการ); สนค. ส่วนใหญ่ < 1,000 บาท/ครั้ง", "https://www.thairath.co.th/money/economics/thailand_econ/2767158"),
    ("Facebook/Instagram/TikTok", "CVR click->purchase", CFG_TARGET_CVR["Facebook"], "MHI Meta funnel 2026 (LPV x ATC x checkout x purchase)", ""),
    ("Google_Search", "CVR click->conv", 0.0818, "WordStream Google Ads benchmarks 2026", "https://www.wordstream.com"),
    ("YouTube", "ROAS target", 2.04, "Common Thread Q1 2026 iROAS (ข้อยกเว้น: ปรับ true_cvr ให้ตรง)", ""),
], columns=["channel", "parameter", "value", "source", "url"])
print("CONFIG (บาท):", _mp["true_cpm"], _mp["true_cpc"], "| AOV", TH_AOV_THB, "| true_cvr", CONFIG["basic_params"]["true_cvr"])
param_source_df


FIX_CLICK_BUG = True

if not hasattr(Simulate, "_orig_simulate_media"):
    Simulate._orig_simulate_media = Simulate.simulate_media

def _simulate_media_fixed(self, spend_df, params):
    spend_df = Simulate._orig_simulate_media(self, spend_df=spend_df, params=params)
    m = spend_df["channel"].isin(self.basic_params.channels_clicks)
    spend_df.loc[m, "lifetime_clicks"] = np.round(spend_df.loc[m, "spend_channel"] / spend_df.loc[m, "noisy_cpc"], 0)
    spend_df.loc[m, "daily_clicks"] = np.round(spend_df.loc[m, "lifetime_clicks"] / self.basic_params.frequency_of_campaigns, 0)
    return spend_df

Simulate.simulate_media = _simulate_media_fixed if FIX_CLICK_BUG else Simulate._orig_simulate_media
print("click-channel fix:", "ON" if FIX_CLICK_BUG else "OFF")

META_CONTACT_EMAIL = ""
cpm_mult = install_cpm_scaler(Simulate, CONFIG, contact_email=META_CONTACT_EMAIL)

gs_cpc_mult = install_search_cpc_scaler(Simulate, CONFIG)


SEED = 42
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    result = Simulate(random_seed=SEED).run_with_config(config=CONFIG)

df = result.df.copy()
if df.index.name in ("date", "week_start"):
    df = df.reset_index()
date_col = df.columns[0]
df[date_col] = pd.to_datetime(df[date_col])

print(result)
print("CPM scaler:", "ON" if hasattr(Simulate, "_pre_cpm_simulate_media") else "OFF (ROI นี้ยังไม่สะท้อนราคาตลาด Meta)")
print("\nTrue ROI (ground truth) ต่อช่องทาง:")
roi = pd.Series(result.channel_roi, name="true_roi").sort_values(ascending=False)
print(roi.round(4).to_string())
df.head()


CMP_SEED = 42
CMP_META = ["Facebook", "Instagram"]

def _cmp_run(seed):
    sim = Simulate(random_seed=seed)
    keep = {}
    orig_roi = sim.calculate_channel_roi
    def _keep_roi(mmm_df):
        keep["mmm"] = mmm_df.copy()
        return orig_roi(mmm_df=mmm_df)
    sim.calculate_channel_roi = _keep_roi
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sim.run_with_config(config=CONFIG)
    return res, keep["mmm"]

def _cmp_yearly(mmm, channels, rpc):
    y = pd.to_datetime(mmm["date"]).dt.year
    out = {}
    for ch in channels:
        g = pd.DataFrame({"spend": mmm[f"{ch}_spend"], "conv": mmm[f"{ch}_conversions"],
                          "impr": mmm[f"{ch}_impressions"]}).groupby(y.values).sum()
        out[(ch, "roi")] = rpc * g["conv"] / g["spend"] - 1
        out[(ch, "cpm")] = g["spend"] / g["impr"] * 1000
    return pd.DataFrame(out)

uninstall_cpm_scaler(Simulate)
print("baseline simulate_media =", Simulate.simulate_media.__name__)
cmp_base, cmp_base_mmm = _cmp_run(CMP_SEED)

cmp_mult = install_cpm_scaler(Simulate, CONFIG, contact_email=META_CONTACT_EMAIL, channels=CMP_META)
print("scaled   simulate_media =", Simulate.simulate_media.__name__)
cmp_scaled, cmp_scaled_mmm = _cmp_run(CMP_SEED)

spend_cols = [c for c in cmp_base.df.columns if c.endswith("_spend")]
print("spend เท่ากันทุกวัน:", np.allclose(cmp_base.df[spend_cols].values, cmp_scaled.df[spend_cols].values, equal_nan=True))

roi_cmp = pd.DataFrame({"roi_baseline": pd.Series(cmp_base.channel_roi),
                        "roi_with_scaler": pd.Series(cmp_scaled.channel_roi)})
roi_cmp["diff"] = roi_cmp["roi_with_scaler"] - roi_cmp["roi_baseline"]
roi_cmp["diff_%"] = roi_cmp["diff"] / roi_cmp["roi_baseline"].abs() * 100
print("\nTrue ROI ทั้งช่วง (ช่องทางที่ไม่ใช่ Meta ต้อง diff = 0):")
display(roi_cmp.round(4))

impr = pd.DataFrame({
    "impressions_baseline": cmp_base.df[[f"{c}_impressions" for c in CMP_META]].sum().values,
    "impressions_with_scaler": cmp_scaled.df[[f"{c}_impressions" for c in CMP_META]].sum().values}, index=CMP_META)
impr["diff_%"] = (impr["impressions_with_scaler"] / impr["impressions_baseline"] - 1) * 100
display(impr.round(2))
rev_b, rev_s = cmp_base.df["total_revenue"].sum(), cmp_scaled.df["total_revenue"].sum()
print(f"total_revenue: baseline {rev_b:,.0f} | with scaler {rev_s:,.0f} | diff {(rev_s / rev_b - 1) * 100:+.3f}%")

rpc = CONFIG["basic_params"]["revenue_per_conv"]
yb = _cmp_yearly(cmp_base_mmm, CMP_META, rpc)
ys = _cmp_yearly(cmp_scaled_mmm, CMP_META, rpc)
yearly = pd.concat({"baseline": yb, "with_scaler": ys}, axis=1)
yearly.insert(0, ("multiplier", "mean", ""), cmp_mult.groupby(cmp_mult.index.year).mean().reindex(yearly.index))
print("\nROI และ CPM รายปี (Meta):")
display(yearly.round(3))

fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
cmp_mult.plot(ax=axes[0], color="#257de0", lw=2, title="Daily CPM multiplier (mean = 1)")
axes[0].axhline(1, color="#999999", lw=1, ls="--")
for ax, ch in zip(axes[1:], CMP_META):
    ax.plot(yb.index, yb[(ch, "roi")], marker="o", color="#999999", label="baseline")
    ax.plot(ys.index, ys[(ch, "roi")], marker="o", color="#f47230", label="with scaler")
    ax.set_title(f"{ch}: yearly ROI"); ax.legend(frameon=False)
plt.tight_layout(); plt.show()


GS_CMP_SEED = 42
GS_CMP_CH = ["Google_Search"]

def _gs_yearly(mmm, ch, rpc):
    y = pd.to_datetime(mmm["date"]).dt.year
    g = pd.DataFrame({"spend": mmm[f"{ch}_spend"], "conv": mmm[f"{ch}_conversions"],
                      "clicks": mmm[f"{ch}_clicks"]}).groupby(y.values).sum()
    return pd.DataFrame({"roi": rpc * g["conv"] / g["spend"] - 1, "cpc": g["spend"] / g["clicks"]})

uninstall_search_cpc_scaler(Simulate)
print("baseline simulate_media =", Simulate.simulate_media.__name__)
gs_base, gs_base_mmm = _cmp_run(GS_CMP_SEED)

gs_cmp_mult = install_search_cpc_scaler(Simulate, CONFIG)
print("scaled   simulate_media =", Simulate.simulate_media.__name__)
gs_scaled, gs_scaled_mmm = _cmp_run(GS_CMP_SEED)

gs_spend_cols = [c for c in gs_base.df.columns if c.endswith("_spend")]
print("spend เท่ากันทุกวัน:", np.allclose(gs_base.df[gs_spend_cols].values, gs_scaled.df[gs_spend_cols].values, equal_nan=True))

gs_roi_cmp = pd.DataFrame({"roi_baseline": pd.Series(gs_base.channel_roi),
                           "roi_with_cpc_scaler": pd.Series(gs_scaled.channel_roi)})
gs_roi_cmp["diff"] = gs_roi_cmp["roi_with_cpc_scaler"] - gs_roi_cmp["roi_baseline"]
print("\nTrue ROI ทั้งช่วง (ช่องทางอื่นนอกจาก Google_Search ต้อง diff = 0):")
display(gs_roi_cmp.round(4))
gs_rev_b, gs_rev_s = gs_base.df["total_revenue"].sum(), gs_scaled.df["total_revenue"].sum()
print(f"total_revenue: baseline {gs_rev_b:,.0f} | with CPC scaler {gs_rev_s:,.0f} | diff {(gs_rev_s / gs_rev_b - 1) * 100:+.3f}%")

gs_rpc = CONFIG["basic_params"]["revenue_per_conv"]
gs_yearly = pd.concat({"baseline": _gs_yearly(gs_base_mmm, "Google_Search", gs_rpc),
                       "with_cpc_scaler": _gs_yearly(gs_scaled_mmm, "Google_Search", gs_rpc)}, axis=1)
gs_yearly.insert(0, ("multiplier", "mean"), gs_cmp_mult.groupby(gs_cmp_mult.index.year).mean().reindex(gs_yearly.index))
print("\nGoogle_Search: ROI และ CPC รายปี")
display(gs_yearly.round(3))

gs_qtab = build_search_cpc_quarterly()
print("ไตรมาสที่ Q4 เป็นค่าประมาณ (derived):", ", ".join(gs_qtab.loc[gs_qtab["source_type"] == "derived", "source_quarter"].astype(str)))

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
gs_cmp_mult.plot(ax=axes[0], color="#f47230", lw=2, title="Google_Search daily CPC multiplier (mean = 1)")
axes[0].axhline(1, color="#999999", lw=1, ls="--")
axes[0].axvline(pd.Timestamp("2020-10-01"), color="#999999", lw=1, ls=":")
axes[0].text(pd.Timestamp("2020-10-01"), axes[0].get_ylim()[1], " excl. YouTube ->", va="top", fontsize=8)
yb_gs, ys_gs = gs_yearly["baseline"], gs_yearly["with_cpc_scaler"]
axes[1].plot(yb_gs.index, yb_gs["roi"], marker="o", color="#999999", label="baseline")
axes[1].plot(ys_gs.index, ys_gs["roi"], marker="o", color="#f47230", label="with CPC scaler")
axes[1].set_title("Google_Search: yearly ROI"); axes[1].legend(frameon=False)
plt.tight_layout(); plt.show()


def field_group(c):
    for suffix, g in [("_impressions", "impressions"), ("_clicks", "clicks"),
                      ("_reach", "reach"), ("_frequency", "frequency"), ("_spend", "spend")]:
        if c.endswith(suffix):
            return g
    if c == date_col:
        return "date"
    return "revenue (target)"

fields = pd.DataFrame({
    "field_name": df.columns,
    "group": [field_group(c) for c in df.columns],
    "dtype": df.dtypes.astype(str).values,
    "non_null": df.notna().sum().values,
    "null": df.isna().sum().values,
})
num = df.select_dtypes("number")
fields["min"] = fields["field_name"].map(num.min())
fields["max"] = fields["field_name"].map(num.max())
fields["mean"] = fields["field_name"].map(num.mean())
print(f"มีทั้งหมด {len(fields)} field")
fields


COLORS = {"date": "#666666", "impressions": "#257de0", "clicks": "#f47230",
          "spend": "#00b894", "revenue (target)": "#f2a600",
          "reach": "#ee7fac", "frequency": "#6a4ce2"}
plot_f = fields.iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 0.42 * len(plot_f) + 1.5))
ax.barh(plot_f["field_name"], plot_f["non_null"], height=0.6,
        color=[COLORS[g] for g in plot_f["group"]], edgecolor="white", linewidth=2)
for y, v in enumerate(plot_f["non_null"]):
    ax.text(v, y, f" {v:,}", va="center", fontsize=9, color="#191919")
ax.axvline(len(df), color="#999999", lw=1, ls="--")
ax.set_xlim(0, len(df) * 1.15)
ax.set_xlabel(f"non-null values (out of {len(df):,} rows)")
ax.set_title(f"PySiMMMulator: {len(fields)} field names (seed={SEED})", loc="left")
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[g]) for g in fields["group"].unique()]
ax.legend(handles, fields["group"].unique(), title="group", loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
plt.tight_layout(); plt.show()


n_rows, n_cols = df.shape
d0, d1 = df[date_col].min(), df[date_col].max()
expected = pd.date_range(d0, d1, freq="D" if CONFIG["output_params"]["aggregation_level"] == "daily" else "W-MON")
missing_dates = expected.difference(df[date_col])

col_nonnull = df.notna().sum()
row_nonnull = df.notna().sum(axis=1)
num_only = df.drop(columns=[date_col])
inf_count = int(np.isinf(num_only.to_numpy(dtype=float)).sum())
neg_count = int((num_only < 0).sum().sum())

print("=" * 60)
print("1) ขนาดข้อมูล")
print(f"   จำนวน row    : {n_rows:,}")
print(f"   จำนวน column : {n_cols} (รวม {date_col}) -> field ข้อมูล {n_cols - 1} + วันที่ 1")
print(f"   จำนวน cell   : {df.size:,}")
print("2) ช่วงเวลา")
print(f"   ตั้งแต่ {d0.date()} ถึง {d1.date()}  (ปี {d0.year} ถึงปี {d1.year}, {(d1 - d0).days + 1:,} วัน)")
print(f"   วันที่ซ้ำ        : {df[date_col].duplicated().sum()}")
print(f"   วันที่ขาดหาย     : {len(missing_dates)}")
print("3) แต่ละ column มีจำนวนข้อมูลเท่ากันไหม")
print(f"   non-null ต่อ column: min={col_nonnull.min():,}, max={col_nonnull.max():,} ->",
      "เท่ากันทุก column" if col_nonnull.nunique() == 1 else "ไม่เท่ากัน")
if col_nonnull.nunique() > 1:
    print(col_nonnull[col_nonnull < n_rows].to_string())
print("4) แต่ละ row มีจำนวนข้อมูลเท่ากันไหม")
print(f"   non-null ต่อ row: min={row_nonnull.min()}, max={row_nonnull.max()} ->",
      "เท่ากันทุก row" if row_nonnull.nunique() == 1 else "ไม่เท่ากัน")
if row_nonnull.nunique() > 1:
    print(df.loc[row_nonnull < n_cols, [date_col]].assign(non_null=row_nonnull).to_string())
print("5) คุณภาพข้อมูลอื่น ๆ")
print(f"   ค่า null ทั้งหมด : {int(df.isna().sum().sum())}")
print(f"   ค่า inf          : {inf_count}")
print(f"   ค่าติดลบ         : {neg_count}")
print("=" * 60)


per_year = df[date_col].dt.year.value_counts().sort_index()
print(per_year.rename("rows").to_string())
fig, ax = plt.subplots(figsize=(8, 3.5))
bars = ax.bar(per_year.index.astype(str), per_year.values, color="#257de0", width=0.6)
ax.bar_label(bars, fmt="{:,.0f}", padding=2, fontsize=9)
ax.set_title("Rows per year", loc="left")
ax.set_ylabel("rows")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.show()


fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(df[date_col], row_nonnull, color="#257de0", lw=2)
ax.set_ylim(0, n_cols + 1)
ax.axhline(n_cols, color="#999999", lw=1, ls="--")
ax.set_title(f"Non-null values per row (max possible = {n_cols})", loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.show()


DROP_EMPTY_RF = True
df_raw = df.copy()
df = df_raw[df_raw.notna().all(axis=1)].copy()
rf_cols = [c for c in df.columns if c.endswith(("_reach", "_frequency"))]
empty_rf = [c for c in rf_cols if (df[c] == 0).all()]
if DROP_EMPTY_RF:
    df = df.drop(columns=empty_rf)

print(f"ตัดแถวที่ไม่ครบ : {len(df_raw) - len(df)} แถว ->",
      df_raw.loc[~df_raw.index.isin(df.index), date_col].dt.date.tolist())
print(f"ตัดคอลัมน์ว่าง  : {len(empty_rf) if DROP_EMPTY_RF else 0} คอลัมน์")
print(f"หลังทำความสะอาด: {df.shape[0]:,} rows x {df.shape[1]} columns, "
      f"{df[date_col].min().date()} ถึง {df[date_col].max().date()}")
print("non-null ต่อ column เท่ากันทุก column:", df.notna().sum().nunique() == 1)
print("non-null ต่อ row เท่ากันทุก row      :", df.notna().sum(axis=1).nunique() == 1)
print("rows ต่อปี:", df[date_col].dt.year.value_counts().sort_index().to_dict())
print("field_name ที่เหลือ:", list(df.columns))
