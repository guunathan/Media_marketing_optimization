from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

YC_SEED = 42

YC_MARKET_ELASTICITY = 1.0

YC_NOISE_SIGMA = 0.1

YC_USE_PROXY_SEASONALITY = False

YC_COVID_2021_VS_2020 = 0.5

YC_TARGET_ADS_SHARE = 0.15

_YC_ECONOMY = "https://www.nationthailand.com/business/30377944"

YC_GROWTH_ROWS = [
    (2016, 0.54, "e-Conomy SEA 2019: CAGR 54% 2015-2019 ($0.9B -> $5B), ใช้ค่าเท่ากันทุกปี", _YC_ECONOMY, 1),
    (2017, 0.54, "e-Conomy SEA 2019: CAGR 54% 2015-2019", _YC_ECONOMY, 1),
    (2018, 0.54, "e-Conomy SEA 2019: CAGR 54% 2015-2019", _YC_ECONOMY, 1),
    (2019, 0.54, "e-Conomy SEA 2019: CAGR 54% 2015-2019", _YC_ECONOMY, 1),
    (
        2020,
        0.81,
        "e-Conomy SEA 2020: e-commerce +81% (~$9B)",
        "https://blog.google/intl/th-th/company-news/inside-google/2020_11_google-temasek-bain-company-53-2568/",
        0,
    ),
    (
        2021,
        0.68,
        "e-Conomy SEA 2021 (Thailand): e-commerce +68%",
        "https://services.google.com/fh/files/misc/thailand_e_conomy_sea_2021_report.pdf",
        0,
    ),
    (
        2022,
        0.08,
        "e-Conomy SEA 2022: $22B +8% (ต่ำกว่า CAGR 99% ช่วง 2019-2021 เพราะคนกลับไปซื้อหน้าร้าน)",
        "https://www.bangkokpost.com/business/general/2425147/internet-economy-set-to-generate-35bn-in-2022",
        0,
    ),
    (
        2023,
        0.1,
        "e-Conomy SEA 2023: $22B +10% (รายงาน 2024 ปรับเป็น +9%)",
        "https://thailand.googleblog.com/2023_11_08_archive.html",
        0,
    ),
    (
        2024,
        0.19,
        "e-Conomy SEA 2024: $26B +19%",
        "https://www.bangkokpost.com/business/general/2897723/digital-economy-seen-growing-19-in-2024",
        0,
    ),
    (2025, 0.22, "e-Conomy SEA 2025: ~$33B +22% (ค่าคาดการณ์ทั้งปี)", "https://www.thestorythailand.com/en/?p=167996", 0),
]

YC_MEGA_ROWS = [
    (
        2020,
        4.05,
        "2020-10-01",
        "2020-10-28",
        "TH",
        "Criteo: Thailand 11.11 sales +305% vs avg Oct 1-28",
        "https://www.criteo.com/blog/double-11-double-12-trends-2020/",
        0,
    ),
    (
        2021,
        4.99,
        "2021-10-01",
        "2021-10-28",
        "SEA",
        "Criteo Double Dates digest H2 2021: SEA 11.11 +399% (9.9 +338%, 12.12 +453%); ไม่ระบุวันฐาน",
        "https://criteo.com/blog/double-dates-digest-2022",
        1,
    ),
    (
        2022,
        3.05,
        "2022-10-11",
        "2022-10-17",
        "SEA",
        "Criteo Singles' Day 2022 recap: SEA 11.11 +205% vs avg Oct 11-17",
        "https://criteo.com/blog/singles-day-2022-recap",
        0,
    ),
    (
        2023,
        2.82,
        "2023-10-01",
        "2023-10-07",
        "TH",
        "Criteo Double Dates 2023: Thailand 11.11 +182% vs avg Oct 1-7",
        "https://www.criteo.com/blog/double-dates-2023-spotlight-on-singles-day/",
        0,
    ),
    (
        2024,
        2.32,
        "2024-10-01",
        "2024-10-28",
        "SEA",
        "Criteo Double Date review 2024 (Tech Edition): SEA 11.11 sales +132%; ไม่ระบุวันฐาน",
        "https://www.techedt.com/double-day-sales-drive-growth-across-southeast-asia-in-q4-2024",
        1,
    ),
]

YC_LOCKDOWN_TARGET = (
    1.8,
    "2020-03-22",
    "2020-04-15",
    "2020-02-01",
    "2020-02-29",
    "Priceza (Bangkok Post 7 พ.ค. 2020): ธุรกรรม e-commerce ไทย +80% ในเดือน มี.ค. 2020; Lazada ไทย ยอดขาย +130% ต้น ก.พ. -> ต้น เม.ย. (ขอบบน)",
    "https://www.bangkokpost.com/business/1901425/lazada-pandemic-making-e-commerce-mainstream",
)

YC_PROMO_START = {
    "12.12": 2015,
    "11.11": 2015,
    "9.9": 2018,
    "10.10": 2018,
    "MONTHLY_DOUBLE_DATE": 2019,
    "PAYDAY_SALE": 2019,
    "BLACK_FRIDAY": 2019,
}

YC_PROMO_TYPES = ["MEGA_DOUBLE_DATE", "MONTHLY_DOUBLE_DATE", "BLACK_FRIDAY", "PAYDAY_SALE"]

YC_COVID = {
    "covid_lockdown_2020": (
        "2020-03-22",
        "2020-06-14",
        "ห้างปิด กทม. 22 มี.ค.-16 พ.ค. 2020 + เคอร์ฟิว 3 เม.ย.-14 มิ.ย. 2020",
    ),
    "covid_mall_closure_2021": ("2021-07-20", "2021-08-31", "ห้างใน 13 จังหวัดแดงเข้มปิด 20 ก.ค.-31 ส.ค. 2021"),
}


def _yc_black_friday(y):
    n1 = pd.Timestamp(y, 11, 1)
    return n1 + pd.Timedelta(days=int((3 - n1.weekday()) % 7 + 22))


def _yc_flags(dates):
    d = pd.DatetimeIndex(dates)
    y, m, dd = (d.year, d.month, d.day)
    mega = np.zeros(len(d), bool)
    for k in ["9.9", "10.10", "11.11", "12.12"]:
        mm = int(k.split(".")[0])
        mega |= (m == mm) & (dd == mm) & (y >= YC_PROMO_START[k])
    f = pd.DataFrame(index=d)
    f["MEGA_DOUBLE_DATE"] = mega
    f["MONTHLY_DOUBLE_DATE"] = (m <= 8) & (dd == m) & (y >= YC_PROMO_START["MONTHLY_DOUBLE_DATE"])
    f["BLACK_FRIDAY"] = d.isin([_yc_black_friday(v) for v in range(d.year.min(), d.year.max() + 1)]) & (
        y >= YC_PROMO_START["BLACK_FRIDAY"]
    )
    f["PAYDAY_SALE"] = (dd == 25) & (y >= YC_PROMO_START["PAYDAY_SALE"])
    taken = np.zeros(len(d), bool)
    for k in YC_PROMO_TYPES:
        f[k] = f[k].values & ~taken
        taken |= f[k].values
    for k, (s, e, _) in YC_COVID.items():
        f[k] = (d >= pd.Timestamp(s)) & (d <= pd.Timestamp(e))
    return f.astype(int)


def build(ns: dict) -> dict:
    CONFIG = ns["CONFIG"]
    result = ns.get("result")

    def _yc_capture(seed):
        sim = ns["Simulate"](random_seed=seed)
        keep = {}
        _orig_base, _orig_roi = (sim.simulate_baseline, sim.calculate_channel_roi)

        def _keep_base(params):
            out = _orig_base(params)
            keep["base"] = out.copy()
            return out

        def _keep_roi(mmm_df):
            keep["mmm"] = mmm_df.copy()
            return _orig_roi(mmm_df=mmm_df)

        sim.simulate_baseline, sim.calculate_channel_roi = (_keep_base, _keep_roi)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sim.run_with_config(config=ns["CONFIG"])
        return (res, keep["base"], keep["mmm"])

    _yc_res, _yc_base, _yc_mmm = _yc_capture(YC_SEED)
    _yc_rpc = CONFIG["basic_params"]["revenue_per_conv"]
    _yc = pd.DataFrame(
        {
            "date": pd.to_datetime(_yc_mmm["date"]).values,
            "ads_revenue": _yc_mmm["total_revenue_from_ads"].values,
            "baseline_revenue_sim": _yc_mmm["baseline_revenue"].values,
            "total_revenue_sim": _yc_mmm["total_revenue"].values,
        }
    )
    _yc = _yc.iloc[: len(_yc_base)].copy()
    _yc_level = (_yc_base["base"] + _yc_base["trend"]).values[: len(_yc)]
    _yc["sim_noise_rel"] = (
        _yc_base["error"].values[: len(_yc)] + _yc_base["seasonality"].values[: len(_yc)]
    ) / _yc_level
    _yc = _yc[_yc["total_revenue_sim"].notna() & (_yc["total_revenue_sim"] > 0)].reset_index(drop=True)
    _yc_roi = _yc_res.channel_roi
    if "result" in ns:
        _r = result.df["total_revenue"].copy()
        _r.index = pd.to_datetime(_r.index)
        _r_tot = _r.reindex(_yc["date"]).values
        _d_ads = _r_tot - _yc["baseline_revenue_sim"].values
        _yc["ads_revenue"], _yc["total_revenue_sim"] = (_d_ads, _r_tot)
        _yc = _yc[np.isfinite(_yc["ads_revenue"])].reset_index(drop=True)
        _yc_roi = result.channel_roi
    _yc_f = _yc_flags(_yc["date"])
    _yc_dates = pd.DatetimeIndex(_yc["date"])
    _yc_year, _yc_mon, _yc_dow = (_yc_dates.year.values, _yc_dates.month.values, _yc_dates.day_of_week.values)
    _yc_years = list(range(int(_yc_year.min()), int(_yc_year.max()) + 1))

    def _yc_proxy_effects():
        if "branded_search_proxy_daily_df" not in ns:
            return (None, "ไม่มี branded_search_proxy_daily_df (รันเซลล์ branded search ก่อน) -> ใช้ค่าสมมติ")
        p = ns["branded_search_proxy_daily_df"]
        p = p[p["article_exists"] == 1].copy()
        col = "views_th" if p["views_th"].fillna(0).groupby(p["brand"]).mean().min() >= 50 else "views_total"
        p = p[p[col].fillna(0) > 0]
        p["date"] = pd.to_datetime(p["date"])
        p = p[(p["date"] >= _yc["date"].min()) & (p["date"] <= _yc["date"].max())]
        f = _yc_flags(p["date"]).reset_index(drop=True)
        yv = np.log(p[col].values.astype(float))
        X, names = ([], [])
        for (b, yr), _ in p.groupby(["brand", p["date"].dt.year]):
            X.append(((p["brand"] == b) & (p["date"].dt.year == yr)).values.astype(float))
            names.append(f"fe_{b}_{yr}")
        for k in range(1, 7):
            X.append((p["date"].dt.day_of_week == k).values.astype(float))
            names.append(f"dow_{k}")
        for k in range(2, 13):
            X.append((p["date"].dt.month == k).values.astype(float))
            names.append(f"month_{k}")
        for k in YC_PROMO_TYPES + list(YC_COVID):
            X.append(f[k].values.astype(float))
            names.append(k)
        X = np.column_stack(X)
        keep = np.ones(len(yv), bool)
        for _ in range(3):
            beta, *_ = np.linalg.lstsq(X[keep], yv[keep], rcond=None)
            res = yv - X @ beta
            sd = np.std(res[keep])
            keep = np.abs(res) < 4 * sd
        out = pd.Series(beta, index=names)
        return (
            {
                "coef": out,
                "resid_sd": float(np.std(res[keep])),
                "n_days": int(keep.sum()),
                "column": col,
                "n_outliers": int((~keep).sum()),
            },
            f"ใช้ {col} ของ {p['brand'].nunique()} แบรนด์, {int(keep.sum()):,} แถว",
        )

    _yc_px, _yc_px_msg = _yc_proxy_effects()
    if _yc_px is not None:
        _c = _yc_px["coef"]
        _yc_dow_eff = np.r_[0.0, [_c[f"dow_{k}"] for k in range(1, 7)]] * float(YC_USE_PROXY_SEASONALITY)
        _yc_mon_eff = np.r_[0.0, [_c[f"month_{k}"] for k in range(2, 13)]] * float(YC_USE_PROXY_SEASONALITY)
        _yc_px_promo = {k: float(max(_c[k], 0.0)) for k in YC_PROMO_TYPES}
        _yc_px_covid = {k: float(max(_c[k], 0.0)) for k in YC_COVID}
        _yc_seas_assumed = 0
    else:
        _yc_dow_eff, _yc_mon_eff = (np.zeros(7), np.zeros(12))
        _yc_px_promo = {"MEGA_DOUBLE_DATE": 0.6, "MONTHLY_DOUBLE_DATE": 0.25, "BLACK_FRIDAY": 0.15, "PAYDAY_SALE": 0.05}
        _yc_px_covid = {"covid_lockdown_2020": 0.3, "covid_mall_closure_2021": 0.3}
        _yc_seas_assumed = 1
    _yc_sigma = YC_NOISE_SIGMA
    _yc_dow_eff = _yc_dow_eff - _yc_dow_eff.mean()
    _yc_mon_eff = _yc_mon_eff - _yc_mon_eff.mean()
    _yc_t = (_yc_dates - pd.Timestamp("1970-01-01")).days.values.astype(float)
    _yc_knot_t = np.array([(pd.Timestamp(y, 7, 2) - pd.Timestamp("1970-01-01")).days for y in _yc_years], float)
    _yc_growth = {y: g for y, g, *_ in YC_GROWTH_ROWS}
    _yc_rng = np.random.default_rng(YC_SEED)
    _yc_noise = _yc_rng.normal(0.0, _yc_sigma, len(_yc))
    _yc_mega_years = [r[0] for r in YC_MEGA_ROWS]

    def _yc_mega_by_year(u_fit):
        d = dict(zip(_yc_mega_years, u_fit, strict=False))
        return {y: d[min(_yc_mega_years, key=lambda a: abs(a - y))] for y in _yc_years}

    def _yc_components(x, k_px):
        n_lvl = len(_yc_years) - 1
        lvl = np.r_[0.0, np.cumsum(x[:n_lvl])]
        u_fit = x[n_lvl : n_lvl + len(_yc_mega_years)]
        kap20 = x[-1]
        kt = np.r_[_yc_knot_t[0] - 365.25, _yc_knot_t, _yc_knot_t[-1] + 365.25]
        kl = np.r_[lvl[0] - (lvl[1] - lvl[0]), lvl, lvl[-1] + (lvl[-1] - lvl[-2])]
        trend = np.interp(_yc_t, kt, kl)
        mega = _yc_mega_by_year(u_fit)
        promo = _yc_f["MEGA_DOUBLE_DATE"].values * np.array([mega[v] for v in _yc_year])
        for k in YC_PROMO_TYPES[1:]:
            promo = promo + _yc_f[k].values * k_px * _yc_px_promo[k]
        kap21 = kap20 * YC_COVID_2021_VS_2020
        covid = _yc_f["covid_lockdown_2020"].values * kap20 + _yc_f["covid_mall_closure_2021"].values * kap21
        seas = _yc_dow_eff[_yc_dow] + _yc_mon_eff[_yc_mon - 1]
        return {"trend": trend, "seasonality": seas, "promo": promo, "covid": covid, "kap21": kap21, "mega": mega}

    def _yc_baseline(x, k_px):
        c = _yc_components(x, k_px)
        return (
            np.exp(c["trend"] + c["seasonality"] + c["promo"] + c["covid"] + _yc_noise)
            * (1 + _yc["sim_noise_rel"].values),
            c,
        )

    def _yc_wmean(b, s, e):
        m = (_yc_dates >= pd.Timestamp(s)) & (_yc_dates <= pd.Timestamp(e))
        return b[m].mean()

    def _yc_achieved(b):
        ym = pd.Series(b).groupby(_yc_year).mean()
        out = {f"growth_{y}": ym[y] / ym[y - 1] for y in _yc_years[1:]}
        for y, _, s, e, *_ in YC_MEGA_ROWS:
            out[f"mega_11.11_{y}"] = b[_yc_dates == pd.Timestamp(y, 11, 11)][0] / _yc_wmean(b, s, e)
        t, s1, e1, s0, e0, *_ = YC_LOCKDOWN_TARGET
        out["lockdown_2020"] = _yc_wmean(b, s1, e1) / _yc_wmean(b, s0, e0)
        return out

    _yc_target = {f"growth_{y}": (1 + _yc_growth[y]) ** YC_MARKET_ELASTICITY for y in _yc_years[1:]}
    _yc_target.update({f"mega_11.11_{r[0]}": r[1] for r in YC_MEGA_ROWS})
    _yc_target["lockdown_2020"] = YC_LOCKDOWN_TARGET[0]

    def _yc_resid(x, k_px):
        b, _ = _yc_baseline(x, k_px)
        a = _yc_achieved(b)
        return np.array([np.log(a[k]) - np.log(v) for k, v in _yc_target.items()])

    _yc_x = np.r_[
        [np.log(_yc_target[f"growth_{y}"]) for y in _yc_years[1:]],
        [np.log(r[1]) for r in YC_MEGA_ROWS],
        np.log(YC_LOCKDOWN_TARGET[0]),
    ]
    _yc_k = 1.0
    for _it in range(6):
        _yc_fit = least_squares(_yc_resid, _yc_x, args=(_yc_k,), method="lm", xtol=1e-12, ftol=1e-12)
        _yc_x = _yc_fit.x
        _u = np.mean(_yc_x[len(_yc_years) - 1 : len(_yc_years) - 1 + len(_yc_mega_years)])
        _k_new = _u / _yc_px_promo["MEGA_DOUBLE_DATE"] if _yc_px_promo["MEGA_DOUBLE_DATE"] > 0.05 else 1.0
        _k_new = float(np.clip(_k_new, 0.5, 6.0))
        if abs(_k_new - _yc_k) < 1e-06:
            break
        _yc_k = _k_new
    _yc_b, _yc_c = _yc_baseline(_yc_x, _yc_k)
    if YC_TARGET_ADS_SHARE is None:
        _yc_scale = _yc["baseline_revenue_sim"].sum() / _yc_b.sum()
    else:
        _yc_scale = _yc["ads_revenue"].sum() * (1 / YC_TARGET_ADS_SHARE - 1) / _yc_b.sum()
    _yc["baseline_revenue_calibrated"] = _yc_b * _yc_scale
    _yc["total_revenue_calibrated"] = _yc["baseline_revenue_calibrated"] + _yc["ads_revenue"]
    for _k in ["trend", "seasonality", "promo", "covid"]:
        _yc[f"log_{_k}"] = _yc_c[_k]
    _yc["log_noise"] = _yc_noise
    for _k in YC_PROMO_TYPES + list(YC_COVID):
        _yc[f"flag_{_k.lower()}"] = _yc_f[_k].values
    _yc["baseline_multiplier"] = _yc["baseline_revenue_calibrated"] / _yc["baseline_revenue_sim"]
    _yc["is_synthetic"] = 1
    y_calibrated_daily_df = _yc
    _w = _yc.assign(week_start=_yc["date"] - pd.to_timedelta(_yc["date"].dt.day_of_week, unit="D"))
    y_calibrated_weekly_df = (
        _w.groupby("week_start")
        .agg(
            n_days=("date", "size"),
            ads_revenue=("ads_revenue", "sum"),
            baseline_revenue_sim=("baseline_revenue_sim", "sum"),
            baseline_revenue_calibrated=("baseline_revenue_calibrated", "sum"),
            total_revenue_sim=("total_revenue_sim", "sum"),
            total_revenue_calibrated=("total_revenue_calibrated", "sum"),
        )
        .reset_index()
    )
    _rows = []
    _mega_src = {r[0]: r for r in YC_MEGA_ROWS}
    for y in _yc_years:
        u = _yc_c["mega"][y]
        r = _mega_src.get(y)
        _rows.append(
            (
                "promo",
                f"MEGA_DOUBLE_DATE_{y}",
                "day",
                u,
                np.exp(u),
                r[5] if r else "ไม่มีตัวเลขปีนี้: ใช้ค่าปีที่มีเป้าใกล้ที่สุด",
                r[6] if r else "",
                0 if r else 1,
            )
        )
    for k in YC_PROMO_TYPES[1:]:
        u = _yc_k * _yc_px_promo[k]
        _rows.append(
            (
                "promo",
                k,
                "day",
                u,
                np.exp(u),
                f"Wikipedia proxy coef {_yc_px_promo[k]:.3f} x k {_yc_k:.3f} (ไม่มีตัวเลขยอดขายจากข่าว)",
                "https://wikimedia.org/api/rest_v1/",
                1,
            )
        )
    _rows.append(
        (
            "covid",
            "covid_lockdown_2020",
            "period",
            _yc_x[-1],
            np.exp(_yc_x[-1]),
            YC_LOCKDOWN_TARGET[5],
            YC_LOCKDOWN_TARGET[6],
            0,
        )
    )
    _rows.append(
        (
            "covid",
            "covid_mall_closure_2021",
            "period",
            _yc_c["kap21"],
            np.exp(_yc_c["kap21"]),
            f"= ผล 2020 x {YC_COVID_2021_VS_2020} (สมมติฐาน: ไม่พบตัวเลขยอดขายช่วงนี้; proxy Wikipedia ใช้ไม่ได้ ปี 2020 ยอดอ่านลดลง)",
            "",
            1,
        )
    )
    _lvl = np.r_[0.0, np.cumsum(_yc_x[: len(_yc_years) - 1])]
    for y, lvl in zip(_yc_years, _lvl, strict=False):
        g = next((r for r in YC_GROWTH_ROWS if r[0] == y), None)
        _rows.append(
            (
                "trend",
                f"level_mid_{y}",
                "year",
                lvl,
                np.exp(lvl),
                (g[2] if g else "ปีฐาน = 0") + f" ; elasticity {YC_MARKET_ELASTICITY}",
                g[3] if g else "",
                1 if g is None or g[4] == 1 or YC_MARKET_ELASTICITY != 1.0 else 0,
            )
        )
    _dn = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for i in range(7):
        _rows.append(
            (
                "seasonality",
                f"dow_{_dn[i]}",
                "day",
                _yc_dow_eff[i],
                np.exp(_yc_dow_eff[i]),
                "ไม่ใส่ (Could not find it. ตัวเลขยอดขายรายวันในสัปดาห์ของไทย)"
                if not YC_USE_PROXY_SEASONALITY
                else "Wikipedia proxy",
                "",
                1,
            )
        )
    for i in range(12):
        _rows.append(
            (
                "seasonality",
                f"month_{i + 1:02d}",
                "day",
                _yc_mon_eff[i],
                np.exp(_yc_mon_eff[i]),
                "ไม่ใส่ (Could not find it. ตัวเลขยอดขายรายเดือนของไทย)"
                if not YC_USE_PROXY_SEASONALITY
                else "Wikipedia proxy",
                "",
                1,
            )
        )
    _rows.append(
        ("noise", "daily_lognormal_sigma", "day", _yc_sigma, np.nan, "ค่าสมมติ (ไม่พบ noise รายวันของร้านออนไลน์ไทย)", "", 1)
    )
    for k in [
        "gov_stimulus (คนละครึ่ง/ชิมช้อปใช้/ช้อปดีมีคืน/Easy E-Receipt)",
        "ios_att",
        "school_terms",
        "fuel_price",
        "pm25",
        "weather",
    ]:
        _rows.append(
            (
                "not_applied",
                k,
                "",
                0.0,
                1.0,
                "ไม่ใส่ผลใน y: ไม่พบตัวเลขที่วัดผลต่อยอดขายออนไลน์ (Could not find it.) -> ผลจริง = 0",
                "",
                1,
            )
        )
    y_true_control_effects_df = pd.DataFrame(
        _rows, columns=["group", "effect", "unit", "log_effect", "multiplier", "source_or_note", "url", "is_assumed"]
    )
    _ach = _yc_achieved(_yc["baseline_revenue_calibrated"].values)
    _src = {f"growth_{r[0]}": (r[2], r[3]) for r in YC_GROWTH_ROWS}
    _src.update({f"mega_11.11_{r[0]}": (r[5], r[6]) for r in YC_MEGA_ROWS})
    _src["lockdown_2020"] = (YC_LOCKDOWN_TARGET[5], YC_LOCKDOWN_TARGET[6])
    y_calibration_targets_df = pd.DataFrame(
        [(k, v, _ach[k], _ach[k] / v - 1, *_src[k]) for k, v in _yc_target.items()],
        columns=["target", "target_ratio", "achieved_ratio", "rel_error", "source", "url"],
    )
    y_proxy_effects_df = (
        _yc_px["coef"].rename("log_coef").to_frame().reset_index().rename(columns={"index": "term"})
        if _yc_px is not None
        else pd.DataFrame(columns=["term", "log_coef"])
    )
    y_calibration_targets_df.round(4)
    return {
        "YC_SEED": YC_SEED,
        "YC_MARKET_ELASTICITY": YC_MARKET_ELASTICITY,
        "YC_NOISE_SIGMA": YC_NOISE_SIGMA,
        "YC_USE_PROXY_SEASONALITY": YC_USE_PROXY_SEASONALITY,
        "YC_COVID_2021_VS_2020": YC_COVID_2021_VS_2020,
        "YC_TARGET_ADS_SHARE": YC_TARGET_ADS_SHARE,
        "YC_GROWTH_ROWS": YC_GROWTH_ROWS,
        "YC_MEGA_ROWS": YC_MEGA_ROWS,
        "YC_LOCKDOWN_TARGET": YC_LOCKDOWN_TARGET,
        "YC_PROMO_START": YC_PROMO_START,
        "YC_PROMO_TYPES": YC_PROMO_TYPES,
        "YC_COVID": YC_COVID,
        "y_calibrated_daily_df": y_calibrated_daily_df,
        "y_calibrated_weekly_df": y_calibrated_weekly_df,
        "y_true_control_effects_df": y_true_control_effects_df,
        "y_calibration_targets_df": y_calibration_targets_df,
        "y_proxy_effects_df": y_proxy_effects_df,
    }
