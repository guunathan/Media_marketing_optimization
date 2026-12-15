import os as _caos
import re as _care
import time as _catime
import datetime as _cadt
import importlib.metadata as _cameta
import numpy as _canp
import pandas as _capd

DC_RESEARCHED_AT = "2026-12-12"
LA_WINDOW, LA_MIN_PERIODS, LA_Z_THRESHOLD = 29, 15, 5.0
LA_MAD_FLOOR_PCT = 0.01
LA_MAX_ROWS = 300_000
LA_MAX_GROUPS = 500
LA_SKIP_TABLES = {"experiment_unit_daily_df", "hourly", "hourly_raw", "daily_raw"}

_W = "https://www.wordstream.com/blog/"
_DC_REGISTRY = [
    ("df", "PySiMMMulator simulate", "PySiMMMulator simulation (+ Meta CPM scaler from SEC filings, Google Search CPC scaler from Alphabet 10-Q/10-K)", "https://pypi.org/project/pysimmmulator/", "SIMULATION", "pkg:pysimmmulator", 1),
    ("hol_df", "Holiday data", "Python holidays library (TH)", "https://pypi.org/project/holidays/", "PACKAGE", "pkg:holidays", 0),
    ("hol_daily", "Holiday data", "Python holidays library (TH), daily expansion", "https://pypi.org/project/holidays/", "PACKAGE", "pkg:holidays", 0),
    ("daily_raw", "Data weather", "Open-Meteo Historical Weather API (Bangkok 13.75,100.50)", "https://archive-api.open-meteo.com/v1/archive", "API_LIVE", "Open-Meteo archive v1", 0),
    ("hourly_raw", "Data weather", "Open-Meteo Historical Weather API (Bangkok 13.75,100.50)", "https://archive-api.open-meteo.com/v1/archive", "API_LIVE", "Open-Meteo archive v1", 0),
    ("daily", "Data weather", "Open-Meteo Historical Weather API (Bangkok), typed", "https://archive-api.open-meteo.com/v1/archive", "API_LIVE", "Open-Meteo archive v1", 0),
    ("hourly", "Data weather", "Open-Meteo Historical Weather API (Bangkok), typed", "https://archive-api.open-meteo.com/v1/archive", "API_LIVE", "Open-Meteo archive v1", 0),
    ("festival_weekly_df", "Thai festival calendar (weekly)", "Rule + public dates (CNY travelchinaguide, Loy Krathong Wikipedia, TMD seasons); payday = assumption", "https://www.travelchinaguide.com/essential/holidays/new-year/dates.htm", "RULE_AND_PUBLIC_DATES", "inline", 0),
    ("school_terms_df", "Thai school term calendar", "OBEC (สพฐ.) term open/close dates from news/announcements", "https://www.obec.go.th/", "MANUAL_PUBLIC_DATES", "inline", 0),
    ("school_term_weekly_df", "Thai school term calendar", "OBEC (สพฐ.) term dates, weekly", "https://www.obec.go.th/", "MANUAL_PUBLIC_DATES", "inline", 0),
    ("payday_events_df", "Thai payday calendar", "Rule: 25th + last day of month, moved to previous Thai business day", "", "RULE", "inline", 1),
    ("payday_daily_df", "Thai payday calendar", "Rule (payday)", "", "RULE", "inline", 1),
    ("payday_weekly_df", "Thai payday calendar", "Rule (payday)", "", "RULE", "inline", 1),
    ("campaign_launch_events_df", "Monthly campaign launch calendar", "Rule: new campaign every month", "", "RULE", "inline", 1),
    ("campaign_launch_daily_df", "Monthly campaign launch calendar", "Rule: new campaign every month", "", "RULE", "inline", 1),
    ("campaign_launch_weekly_df", "Monthly campaign launch calendar", "Rule: new campaign every month", "", "RULE", "inline", 1),
    ("lv_adset_template_df", "Ad account structure", "Kaggle loveall/clicks-conversion-tracking (adset templates)", "https://www.kaggle.com/datasets/loveall/clicks-conversion-tracking", "FILE_DOWNLOAD", "pkg:kagglehub", 0),
    ("ad_account_df", "Ad account structure", "Simulated, mimics Kaggle loveall structure", "", "SIMULATION", "inline", 1),
    ("ad_campaign_df", "Ad account structure", "Simulated, mimics Kaggle loveall structure", "", "SIMULATION", "inline", 1),
    ("ad_adset_df", "Ad account structure", "Simulated, mimics Kaggle loveall structure", "", "SIMULATION", "inline", 1),
    ("ad_ad_df", "Ad account structure", "Simulated, mimics Kaggle loveall structure", "", "SIMULATION", "inline", 1),
    ("campaign_setting_df", "Campaign settings by channel rule", "Rule by channel (objective / funnel / bidding)", "", "RULE", "inline", 1),
    ("campaign_setting_daily_df", "Campaign settings by channel rule", "Rule by channel", "", "RULE", "inline", 1),
    ("campaign_budget_df", "Campaign budget & settings", "Derived from PySiMMMulator spend", "", "SIM_DERIVED", "pkg:pysimmmulator", 1),
    ("campaign_budget_daily_df", "Campaign budget & settings", "Derived from PySiMMMulator spend", "", "SIM_DERIVED", "pkg:pysimmmulator", 1),
    ("wordstream_ctr_benchmark_df", "Clicks & CPC", "WordStream Facebook ads benchmarks (CTR) + TikTok/YouTube notes", _W + "facebook-ads-benchmarks-2026", "MANUAL_PUBLIC_BENCHMARK", "html tables (no API)", 0),
    ("channel_clicks_daily_df", "Clicks & CPC", "PySiMMMulator impressions x WordStream CTR", "", "SIM_DERIVED", "pkg:pysimmmulator", 1),
    ("planned_budget_monthly_df", "Planned budget & budget utilization", "Rule: flat plan = yearly sim spend / 12", "", "SIM_DERIVED", "inline", 1),
    ("planned_budget_daily_df", "Planned budget & budget utilization", "Rule: flat plan = yearly sim spend / 12", "", "SIM_DERIVED", "inline", 1),
    ("cost_benchmark_df", "Cost metrics", "WordStream lead CVR / video benchmarks", _W + "2026-google-ads-benchmarks", "MANUAL_PUBLIC_BENCHMARK", "html tables (no API)", 0),
    ("cost_metrics_daily_df", "Cost metrics", "PySiMMMulator conversions + WordStream rates", "", "SIM_DERIVED", "pkg:pysimmmulator", 1),
    ("vat_creative_benchmark_df", "VAT & fees + creative production cost", "Thai e-Service VAT law (KPMG) + Viget / Creativepool creative share", "https://kpmg.com/th/en/home/insights.html", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("vat_fees_daily_df", "VAT & fees + creative production cost", "Rule on sim spend", "", "SIM_DERIVED", "inline", 1),
    ("vat_fees_monthly_df", "VAT & fees + creative production cost", "Rule on sim spend", "", "SIM_DERIVED", "inline", 1),
    ("thai_ad_audience_df", "Reach & frequency", "DataReportal Digital Thailand (ad reach by platform)", "https://datareportal.com/reports/digital-2025-thailand", "MANUAL_PUBLIC_BENCHMARK", "html report (no API)", 0),
    ("reach_frequency_daily_df", "Reach & frequency", "Poisson reach curve on sim impressions", "", "SIM_DERIVED", "inline", 1),
    ("reach_frequency_weekly_df", "Reach & frequency", "Poisson reach curve on sim impressions", "", "SIM_DERIVED", "inline", 1),
    ("reach_frequency_monthly_df", "Reach & frequency", "Poisson reach curve on sim impressions", "", "SIM_DERIVED", "inline", 1),
    ("statcounter_th_monthly_df", "Viewable impressions, device type & OS", "StatCounter Global Stats Thailand (platform + OS)", "https://gs.statcounter.com/", "API_LIVE", "chart.php csv=1 (unversioned)", 0),
    ("viewability_benchmark_df", "Viewable impressions, device type & OS", "WordStream viewability + IAS Media Quality Report", _W + "display-video-ads-benchmarks", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("device_os_daily_df", "Viewable impressions, device type & OS", "StatCounter monthly shares spread to days", "https://gs.statcounter.com/", "PUBLIC_DERIVED", "chart.php csv=1 (unversioned)", 0),
    ("device_os_channel_daily_df", "Viewable impressions, device type & OS", "StatCounter shares x sim impressions", "", "SIM_DERIVED", "inline", 1),
    ("click_ratio_benchmark_df", "Link clicks, all clicks & LPV", "Databox / Coupler.io CTR benchmarks + MHI Meta funnel 2026", "https://databox.com/", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("click_types_daily_df", "Link clicks, all clicks & LPV", "Sim clicks x public ratios", "", "SIM_DERIVED", "inline", 1),
    ("engagement_benchmark_df", "Engagement", "Metricool paid engagement 2026H1 + Socialinsider 2025", "https://metricool.com/", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("engagement_daily_df", "Engagement", "Sim reach x public engagement rates", "", "SIM_DERIVED", "inline", 1),
    ("funnel_benchmark_df", "Funnel events", "MHI Growth Engine Meta DTC funnel 2026", "", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("funnel_events_daily_df", "Funnel events", "Sim LPV x MHI funnel rates", "", "SIM_DERIVED", "inline", 1),
    ("attribution_benchmark_df", "Conversion value, ROAS & click/view-through", "Thesis via BMG360 view-through share; Jon Loomer example", "", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("conversion_value_daily_df", "Conversion value, ROAS & click/view-through", "Sim conversions x revenue_per_conv", "", "SIM_DERIVED", "pkg:pysimmmulator", 1),
    ("orders_benchmark_df", "Orders, units, AOV, revenue_net", "Salesfire / topgrowthmarketing / Metorik ratios", "", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("orders_revenue_daily_df", "Orders, units, AOV, revenue_net", "Sim + public ratios", "", "SIM_DERIVED", "inline", 1),
    ("profit_benchmark_df", "COGS, gross margin, shipping, returns, profit & CLV", "NRF/Happy Returns, Damodaran, Shippo, Shopify (BS&Co)", "https://pages.stern.nyu.edu/~adamodar/", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("profit_daily_df", "COGS, gross margin, shipping, returns, profit & CLV", "Sim + public rates", "", "SIM_DERIVED", "inline", 1),
    ("thai_ecom_category_df", "Sales channel & product category mix", "ECDB Thailand eCommerce market 2025", "https://ecdb.com/resources/sample-data/market/th", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("product_category_daily_df", "Sales channel & product category mix", "Sim revenue x ECDB category share", "", "SIM_DERIVED", "inline", 1),
    ("province_population_df", "Population by province", "DOPA registered population (stat.bora.dopa.go.th)", "https://stat.bora.dopa.go.th/new_stat/webPage/statByYear.php", "API_LIVE_OR_SNAPSHOT", "stat_c<yy>.txt", 0),
    ("promo_benchmark_df", "Promotion calendar", "DataWeave Lazada 11.11 discount + launch-year sources", "", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("promo_calendar_daily_df", "Promotion calendar", "Rule: double dates / payday sale / Black Friday", "", "RULE", "inline", 1),
    ("wiki_pageviews_raw_df", "Branded search proxy", "Wikimedia Pageviews API (Shopee, Lazada articles)", "https://wikimedia.org/api/rest_v1/", "API_LIVE", "Wikimedia REST v1 metrics/pageviews", 0),
    ("branded_search_proxy_daily_df", "Branded search proxy", "Wikimedia Pageviews API (Shopee, Lazada)", "https://wikimedia.org/api/rest_v1/", "API_LIVE", "Wikimedia REST v1 metrics/pageviews", 0),
    ("owned_media_rule_df", "Owned media calendar", "Rule only", "", "RULE", "inline", 1),
    ("owned_media_calendar_daily_df", "Owned media calendar", "Rule only", "", "RULE", "inline", 1),
    ("cc_pageviews_raw_df", "Competitor & category interest", "Wikimedia Pageviews API (competitors + category articles)", "https://wikimedia.org/api/rest_v1/", "API_LIVE", "Wikimedia REST v1 metrics/pageviews", 0),
    ("competitor_category_interest_daily_df", "Competitor & category interest", "Wikimedia Pageviews API", "https://wikimedia.org/api/rest_v1/", "API_LIVE", "Wikimedia REST v1 metrics/pageviews", 0),
    ("daat_digital_spend_df", "Competitor promo, price & share of voice", "DAAT x Kantar Thai digital ad spend (via Relevant Audience)", "https://www.relevantaudience.com/", "MANUAL_PUBLIC_BENCHMARK", "inline", 0),
    ("share_of_voice_yearly_df", "Competitor promo, price & share of voice", "Sim spend / DAAT market spend", "", "SIM_DERIVED", "inline", 1),
    ("competitor_promo_sov_daily_df", "Competitor promo, price & share of voice", "Rule + sim spend / DAAT", "", "SIM_DERIVED", "inline", 1),
    ("fuel_price_monthly_df", "Fuel price", "EPPO Table 9 retail petroleum prices in Bangkok (P09.xls)", "https://www.eppo.go.th/", "FILE_DOWNLOAD", "P09.xls", 0),
    ("fuel_price_daily_df", "Fuel price", "EPPO Table 9, monthly stepped to days", "https://www.eppo.go.th/", "FILE_DOWNLOAD", "P09.xls", 0),
    ("pm25_pcd_snapshot_df", "PM2.5", "Pollution Control Department (คพ.) Bangkok-region stations CSV", "https://pcd.gdcatalog.go.th/dataset/air-quality-bangkok-metropolitan-region1", "API_LIVE_OR_SNAPSHOT", "CKAN dataset files", 0),
    ("pm25_openmeteo_daily_df", "PM2.5", "Open-Meteo Air Quality API (CAMS)", "https://air-quality-api.open-meteo.com/v1/air-quality", "API_LIVE", "Open-Meteo air-quality v1", 0),
    ("pm25_daily_df", "PM2.5", "PCD stations + Open-Meteo Air Quality", "https://pcd.gdcatalog.go.th/dataset/air-quality-bangkok-metropolitan-region1", "API_LIVE_OR_SNAPSHOT", "CKAN files + Open-Meteo v1", 0),
    ("general_interest_daily_df", "General online interest proxy", "Wikimedia Pageviews / Unique devices / legacy pagecounts (th.wikipedia)", "https://wikimedia.org/api/rest_v1/", "API_LIVE", "Wikimedia REST v1 metrics", 0),
    ("event_calendar_df", "Event flags", "News / official sources per event (source_url column)", "", "MANUAL_PUBLIC_DATES", "inline", 0),
    ("event_flags_daily_df", "Event flags", "Event calendar expanded to days", "", "MANUAL_PUBLIC_DATES", "inline", 0),
    ("experiment_design_df", "Lift experiments", "Simulated holdout on PySiMMMulator", "", "SIMULATION", "pkg:pysimmmulator", 1),
    ("experiment_assignment_df", "Lift experiments", "Simulated holdout on PySiMMMulator", "", "SIMULATION", "pkg:pysimmmulator", 1),
    ("experiment_unit_daily_df", "Lift experiments", "Simulated holdout on PySiMMMulator", "", "SIMULATION", "pkg:pysimmmulator", 1),
    ("experiment_results_df", "Lift experiments", "Simulated holdout on PySiMMMulator", "", "SIMULATION", "pkg:pysimmmulator", 1),
]
_DC_KAGGLE = {"ds1": "orosas/marketing-mix-dataset", "ds2": "muyiwawilliams/advertising-dataset",
              "ds3": "yugagrawal95/sample-media-spends-data", "ds4": "tohuangjia/advertising-simple-dataset",
              "ds5": "yasserh/advertising-sales-dataset", "ds6": "mediaearth/traditional-and-digital-media-impact-on-sales",
              "ds7": "loveall/clicks-conversion-tracking"}
_DC_REG = {r[0]: r for r in _DC_REGISTRY}

def _dc_version(spec):
    if isinstance(spec, str) and spec.startswith("pkg:"):
        try:
            return f"{spec[4:]}=={_cameta.version(spec[4:])}"
        except Exception:
            return f"{spec[4:]} (not installed)"
    return spec

def _dc_session_start():
    try:
        import psutil as _cps
        return _capd.Timestamp(_cps.Process(_caos.getpid()).create_time(), unit="s", tz="UTC")
    except Exception:
        return _capd.NaT

_DC_NOW = _capd.Timestamp.now(tz="UTC")
_DC_KSTART = _dc_session_start()
_DC_DATE_PREF = ["date", "week_start", "month", "month_start", "time", "as_of_date", "test_start", "start_date", "anchor_date"]

def _dc_date_col(d):
    _dt = [c for c in d.columns if _capd.api.types.is_datetime64_any_dtype(d[c])]
    for c in _DC_DATE_PREF:
        if c in _dt:
            return c
    return _dt[0] if _dt else None

def _dc_grain(s):
    _u = _capd.Series(s.dropna().unique()).sort_values()
    if len(_u) < 3:
        return "static" if len(_u) <= 1 else "irregular"
    _step = _u.diff().dropna().dt.days.median()
    for _lo, _hi, _g in [(1, 1, "daily"), (7, 7, "weekly"), (28, 31, "monthly"), (89, 92, "quarterly"), (365, 366, "yearly")]:
        if _lo <= _step <= _hi:
            return _g
    return "hourly" if _step < 1 else "irregular"

def _dc_naive(ts):
    ts = _capd.Timestamp(ts) if ts is not None and ts is not _capd.NaT else _capd.NaT
    return ts.tz_convert(None) if ts is not _capd.NaT and ts.tzinfo is not None else ts

def _dc_dups(d):
    try:
        return int(d.duplicated().sum())
    except TypeError:
        return _canp.nan

def _dc_tables():
    _out = {}
    for _n, _v in list(globals().items()):
        if _n.startswith("_") or _n in ("In", "Out"):
            continue
        if isinstance(_v, _capd.DataFrame):
            _out[_n] = _v
        elif _care.fullmatch(r"ds\d+", _n) and isinstance(_v, dict):
            for _k, _t in _v.items():
                if isinstance(_t, _capd.DataFrame):
                    _out[f"{_n}[{_k}]"] = _t
    return _out

_dc_all = _dc_tables()
_dc_rows = []
def _dc_row(_name, _d):
    _base = _name.split("[")[0]
    if _base in _DC_KAGGLE:
        _h = _DC_KAGGLE[_base]
        _reg = (_name, "Kaggle datasets", f"Kaggle {_h}", f"https://www.kaggle.com/datasets/{_h}", "FILE_DOWNLOAD", "pkg:kagglehub", 0)
    else:
        _reg = _DC_REG.get(_name)
    _dcol = _dc_date_col(_d)
    _lm = None
    if "load_mode" in _d.columns:
        _lm = ", ".join(sorted(map(str, _d["load_mode"].dropna().unique())))[:120]
    _method = _reg[4] if _reg else "UNREGISTERED"
    _snap = _care.search(r"snapshot_(\d{4}-\d{2}-\d{2})", _lm or "")
    if _snap:
        _ext, _basis = _capd.Timestamp(_snap.group(1), tz="UTC"), "SNAPSHOT_DATE"
    elif _method.startswith("API_LIVE") or _method in ("FILE_DOWNLOAD", "PACKAGE"):
        _ext, _basis = _DC_KSTART, "SESSION (kernel start <= fetch <= cataloged_at)"
    elif _method.startswith("MANUAL") or _method in ("RULE_AND_PUBLIC_DATES", "PUBLIC_DERIVED"):
        _ext, _basis = _capd.Timestamp(DC_RESEARCHED_AT, tz="UTC"), "RESEARCHED_DATE (values typed into code)"
    elif _method == "UNREGISTERED":
        _ext, _basis = _capd.NaT, "UNKNOWN"
    else:
        _ext, _basis = _capd.NaT, "GENERATED_IN_SESSION"
    _imp_share = float(_d["is_imputed"].mean()) if "is_imputed" in _d.columns and len(_d) else _canp.nan
    _n_cells = _d.shape[0] * _d.shape[1]
    return dict(
        table_name=_name, registered=int(_reg is not None), notebook_section=_reg[1] if _reg else _canp.nan,
        data_source=_reg[2] if _reg else _canp.nan, source_url=(_reg[3] or _canp.nan) if _reg else _canp.nan,
        method=_method, api_version=_dc_version(_reg[5]) if _reg else _canp.nan,
        is_synthetic=_reg[6] if _reg else _canp.nan,
        has_is_imputed_col=int("is_imputed" in _d.columns), is_imputed_share=_imp_share,
        load_mode=_lm, extracted_at=_ext, extracted_at_basis=_basis, cataloged_at=_DC_NOW,
        n_rows=int(_d.shape[0]), n_cols=int(_d.shape[1]),
        memory_mb=round(_d.memory_usage(deep=True).sum() / 2 ** 20, 2),
        date_col=_dcol, date_min=_dc_naive(_d[_dcol].min()) if _dcol else _capd.NaT,
        date_max=_dc_naive(_d[_dcol].max()) if _dcol else _capd.NaT,
        grain=_dc_grain(_d[_dcol]) if _dcol else "no_date",
        null_cells=int(_d.isna().sum().sum()), null_pct=round(100 * _d.isna().sum().sum() / _n_cells, 3) if _n_cells else _canp.nan,
        dup_rows=_dc_dups(_d) if len(_d) <= 2_000_000 else _canp.nan,
        columns=", ".join(map(str, _d.columns))[:500])
for _name, _d in sorted(_dc_all.items()):
    if _name in ("data_catalog_df", "anomaly_flags_df", "anomaly_summary_df"):
        continue
    try:
        _dc_rows.append(_dc_row(_name, _d))
    except Exception as _e:
        _dc_rows.append(dict(table_name=_name, registered=int(_name in _DC_REG), method="CATALOG_ERROR",
                             n_rows=int(_d.shape[0]), n_cols=int(_d.shape[1]), cataloged_at=_DC_NOW,
                             extracted_at_basis=f"{type(_e).__name__}: {_e}"[:200]))
data_catalog_df = _capd.DataFrame(_dc_rows)
for _c in ("date_min", "date_max"):
    data_catalog_df[_c] = _capd.to_datetime(data_catalog_df[_c], errors="coerce")
_dc_missing = sorted(set(_DC_REG) - set(data_catalog_df["table_name"]))
print(f"data_catalog_df: {data_catalog_df.shape} | registered {int(data_catalog_df['registered'].sum())} | "
      f"unregistered {int((data_catalog_df['registered'] == 0).sum())} | session start (UTC) {_DC_KSTART}")
print("ตารางใน registry ที่ยังไม่มีใน notebook ตอนนี้ (ยังไม่ได้รันเซลล์นั้น):", _dc_missing if _dc_missing else "ไม่มี")

_LA_EXCL = _care.compile(r"^(is_|has_)|_id$|^id$|_code$|^n_days$|^year|^month|^day|^dow|weekday|_flag$|^week|^quarter|_rank$|_index$|^index$|_\d+d$")
def _la_value_cols(d, date_col, group_cols):
    _out = []
    for c in d.columns:
        if c == date_col or c in group_cols or _LA_EXCL.search(str(c)):
            continue
        if _capd.api.types.is_bool_dtype(d[c]) or not _capd.api.types.is_numeric_dtype(d[c]):
            continue
        if d[c].nunique(dropna=True) <= 2:
            continue
        _out.append(c)
    return _out

_LA_PREF_GROUPS = ["channel", "entity", "brand", "platform", "device_type", "device", "os", "category", "product_category",
                   "access", "station", "fuel", "metric", "project", "test_type", "unit_id", "province_code", "group"]
def _la_group_cols(d, date_col):
    _g = []
    for c in sorted(d.columns, key=lambda c: (_LA_PREF_GROUPS.index(c) if c in _LA_PREF_GROUPS else 99)):
        if c == date_col or _capd.api.types.is_numeric_dtype(d[c]) or _capd.api.types.is_datetime64_any_dtype(d[c]):
            continue
        try:
            _nu = d[c].nunique(dropna=True)
        except TypeError:
            continue
        if 1 < _nu <= LA_MAX_GROUPS and not str(c).endswith(("_url", "_note", "note", "source", "_source", "label", "name_th")):
            _g.append(c)
    _keep = []
    for c in _g:
        if not d.duplicated(_keep + [date_col]).any():
            break
        _keep.append(c)
    return _keep if not d.duplicated(_keep + [date_col]).any() else None

_la_rows, _la_sum = [], []
_la_t0 = _catime.time()
for _r in data_catalog_df.itertuples():
    if _r.grain != "daily" or _r.table_name in LA_SKIP_TABLES or _r.n_rows > LA_MAX_ROWS or _r.registered == 0:
        continue
    _d = _dc_all[_r.table_name]
    _dcol = _r.date_col
    _gcols = _la_group_cols(_d, _dcol)
    if _gcols is None:
        print(f"  ข้าม {_r.table_name}: หาคีย์ (กลุ่ม, วันที่) ที่ไม่ซ้ำไม่ได้")
        continue
    _vcols = _la_value_cols(_d, _dcol, _gcols)
    if not _vcols:
        continue
    _s = _d[[_dcol] + _gcols + _vcols].sort_values(_gcols + [_dcol]).reset_index(drop=True)
    _key = _s[_gcols].astype(str).agg(" | ".join, axis=1) if _gcols else _capd.Series("all", index=_s.index)
    for _v in _vcols:
        _x = _s[_v].astype(float)
        _gb = _x.groupby(_key, sort=False)
        _med = _gb.transform(lambda z: z.rolling(LA_WINDOW, center=True, min_periods=LA_MIN_PERIODS).median())
        _mad = (_x - _med).abs().groupby(_key, sort=False).transform(
            lambda z: z.rolling(LA_WINDOW, center=True, min_periods=LA_MIN_PERIODS).median())
        _mad = _canp.maximum(_mad, LA_MAD_FLOOR_PCT * _med.abs()).where(_mad > 0)
        _z = (0.6745 * (_x - _med) / _mad.where(_mad > 0)).replace([_canp.inf, -_canp.inf], _canp.nan)
        _flag = _z.abs() > LA_Z_THRESHOLD
        _n_chk = int(_z.notna().sum())
        _la_sum.append(dict(table_name=_r.table_name, column=_v, group_cols=", ".join(_gcols) or "-",
                            n_groups=int(_key.nunique()), n_checked=_n_chk, n_flagged=int(_flag.sum()),
                            flagged_pct=round(100 * _flag.sum() / _n_chk, 3) if _n_chk else _canp.nan,
                            max_abs_z=round(float(_z.abs().max()), 2) if _n_chk else _canp.nan,
                            first_flag_date=_s.loc[_flag, _dcol].min() if _flag.any() else _capd.NaT,
                            last_flag_date=_s.loc[_flag, _dcol].max() if _flag.any() else _capd.NaT,
                            is_synthetic=_r.is_synthetic))
        if _flag.any():
            _la_rows.append(_capd.DataFrame({
                "table_name": _r.table_name, "date": _s.loc[_flag, _dcol].to_numpy(), "group_key": _key[_flag].to_numpy(),
                "column": _v, "value": _x[_flag].to_numpy(), "rolling_median": _med[_flag].to_numpy(),
                "rolling_mad": _mad[_flag].to_numpy(), "robust_z": _z[_flag].round(2).to_numpy(),
                "direction": _canp.where(_z[_flag] > 0, "high", "low"), "anomaly_flag": 1,
                "is_synthetic": _r.is_synthetic}))
_LA_COLS = ["table_name", "date", "group_key", "column", "value", "rolling_median", "rolling_mad", "robust_z", "direction", "anomaly_flag", "is_synthetic"]
anomaly_flags_df = (_capd.concat(_la_rows, ignore_index=True) if _la_rows else _capd.DataFrame(columns=_LA_COLS))
if len(anomaly_flags_df):
    anomaly_flags_df["date"] = _capd.to_datetime(anomaly_flags_df["date"])
    anomaly_flags_df = anomaly_flags_df.sort_values(["table_name", "column", "date"]).reset_index(drop=True)
anomaly_summary_df = _capd.DataFrame(_la_sum)
print(f"anomaly check: {anomaly_summary_df['table_name'].nunique() if len(anomaly_summary_df) else 0} ตาราง, "
      f"{len(anomaly_summary_df)} คอลัมน์, ใช้เวลา {_catime.time() - _la_t0:.1f} วินาที")
print("anomaly_flags_df  :", anomaly_flags_df.shape)
print("anomaly_summary_df:", anomaly_summary_df.shape)

data_catalog_df.to_csv("data_catalog.csv", index=False)
anomaly_summary_df.to_csv("anomaly_summary.csv", index=False)
anomaly_flags_df.to_csv("anomaly_flags.csv", index=False)
data_catalog_df[["table_name", "registered", "method", "is_synthetic", "n_rows", "n_cols", "grain", "date_min", "date_max", "extracted_at_basis"]]


import numpy as _csnp
import pandas as _cspd
import matplotlib.pyplot as _csplt

for _n, _d, _k in [("data_catalog_df", data_catalog_df, ["table_name"]),
                   ("anomaly_summary_df", anomaly_summary_df, ["table_name", "column"]),
                   ("anomaly_flags_df", anomaly_flags_df, ["table_name", "column", "group_key", "date"])]:
    _dup = int(_d.duplicated(_k).sum()) if len(_d) else 0
    print(f"=== {_n}: {_d.shape[0]:,} rows x {_d.shape[1]} columns | แถวซ้ำตามคีย์ {_k}: {_dup} ===")
    if len(_d):
        display(_cspd.DataFrame({"dtype": _d.dtypes.astype(str), "null": _d.isna().sum(), "null_pct": (_d.isna().mean() * 100).round(2)}).T)

_dc = data_catalog_df
print("\nจำนวนตารางตามวิธีได้ข้อมูล x is_synthetic (NaN = ตัวแปรชั่วคราวที่ไม่อยู่ใน registry):")
display(_cspd.crosstab(_dc["method"], _dc["is_synthetic"].fillna(-1).astype(int).map({0: "real/public", 1: "synthetic", -1: "unregistered"}), margins=True))
print("ความถี่ของตาราง (grain):")
display(_dc["grain"].value_counts(dropna=False).rename_axis("grain").to_frame("n_tables"))
print("api_version ที่ใช้:")
display(_dc.dropna(subset=["api_version"]).groupby("api_version")["table_name"].agg(["count", lambda s: ", ".join(s)[:150]])
        .rename(columns={"<lambda_0>": "tables"}))
print("extracted_at ตามหลักการบันทึก:")
display(_dc.groupby("extracted_at_basis", dropna=False).agg(n_tables=("table_name", "size"), extracted_at=("extracted_at", "min")))
print("ตารางที่มี null หรือแถวซ้ำ (เรียงตาม null_pct):")
display(_dc[(_dc["null_cells"] > 0) | (_dc["dup_rows"] > 0)].sort_values("null_pct", ascending=False)
        [["table_name", "n_rows", "n_cols", "null_pct", "dup_rows", "is_synthetic"]].head(25))
print("ตารางที่ไม่อยู่ใน registry (ตัวแปรชั่วคราว/ช่วยคำนวณ):")
display(_dc.loc[_dc["registered"] == 0, ["table_name", "n_rows", "n_cols", "date_col", "grain"]])

_as = anomaly_summary_df
if len(_as):
    print("\nanomaly ต่อตาราง (|robust z| > %.1f เทียบ median เคลื่อนที่ %d วัน):" % (LA_Z_THRESHOLD, LA_WINDOW))
    display(_as.groupby("table_name").agg(is_synthetic=("is_synthetic", "first"), n_columns=("column", "size"),
                                          n_checked=("n_checked", "sum"), n_flagged=("n_flagged", "sum"))
            .assign(flagged_pct=lambda x: (100 * x["n_flagged"] / x["n_checked"]).round(3))
            .sort_values("n_flagged", ascending=False))
    print("20 คอลัมน์ที่ติดธงมากที่สุด:")
    display(_as.sort_values("n_flagged", ascending=False).head(20))
if len(anomaly_flags_df):
    print("ค่าผิดปกติสูงสุด 15 อันดับ ในตารางข้อมูลจริง/สาธารณะ (is_synthetic = 0):")
    _real = anomaly_flags_df[anomaly_flags_df["is_synthetic"] == 0]
    display(_real.reindex(_real["robust_z"].abs().sort_values(ascending=False).index).head(15))
    _fig, _ax = _csplt.subplots(1, 2, figsize=(14, 4.5))
    _yr = anomaly_flags_df.assign(year=anomaly_flags_df["date"].dt.year,
                                  kind=_csnp.where(anomaly_flags_df["is_synthetic"] == 1, "synthetic", "real/public"))
    _yr.pivot_table(index="year", columns="kind", values="anomaly_flag", aggfunc="sum", fill_value=0).plot(kind="bar", stacked=True, ax=_ax[0])
    _ax[0].set_title("Anomaly flags per year"); _ax[0].set_xlabel("")
    _ax[1].hist(_csnp.clip(anomaly_flags_df["robust_z"].abs(), 0, 50), bins=40)
    _ax[1].set_title("|robust z| of flagged rows (clipped at 50)")
    for _a in _ax:
        _a.spines[["top", "right"]].set_visible(False)
    _csplt.tight_layout(); _csplt.show()
_cov = _dc.dropna(subset=["date_min", "date_max"]).query("registered == 1").sort_values("date_min")
if len(_cov):
    _fig, _ax = _csplt.subplots(figsize=(12, max(3, 0.22 * len(_cov))))
    for _i, _r in enumerate(_cov.itertuples()):
        _ax.plot([_r.date_min.to_pydatetime(), _r.date_max.to_pydatetime()], [_i, _i], lw=4,
                 color="#d62728" if _r.is_synthetic == 1 else "#1f77b4")
    _ax.set_yticks(range(len(_cov))); _ax.set_yticklabels(_cov["table_name"], fontsize=7)
    _ax.set_title("Date coverage per table (blue = real/public, red = synthetic)")
    _ax.spines[["top", "right"]].set_visible(False)
    _csplt.tight_layout(); _csplt.show()
