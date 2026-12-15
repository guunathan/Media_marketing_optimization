from __future__ import annotations

import numpy as np
import pandas as pd

PR_START_YEAR = {
    "12.12": 2015,
    "11.11": 2015,
    "9.9": 2018,
    "10.10": 2018,
    "MONTHLY_DOUBLE_DATE": 2019,
    "PAYDAY_SALE": 2019,
    "BLACK_FRIDAY": 2019,
}

PR_DISCOUNT = {"MEGA_DOUBLE_DATE": 0.18, "MONTHLY_DOUBLE_DATE": 0.18, "PAYDAY_SALE": 0.1, "BLACK_FRIDAY": 0.1}

PR_PRIORITY = ["MEGA_DOUBLE_DATE", "MONTHLY_DOUBLE_DATE", "BLACK_FRIDAY", "PAYDAY_SALE"]


def _pr_black_friday(y):
    _n1 = pd.Timestamp(y, 11, 1)
    return _n1 + pd.Timedelta(days=int((3 - _n1.weekday()) % 7 + 22))


def build(ns: dict) -> dict:
    PR_START, PR_END = ("2015-01-01", "2025-12-31")
    promo_benchmark_df = pd.DataFrame(
        [
            (
                "12.12 start year",
                2015,
                "Lazada 'The Online Revolution' เริ่ม 2012 (Janio)",
                1,
                "https://www.janio.asia/resources/articles/major-e-commerce-shopping-events-thailand",
            ),
            (
                "11.11 start year",
                2015,
                "Janio เอ่ยถึง Lazada gala ในไทยปี 2018 เท่านั้น; 2015 เป็นสมมติฐาน",
                0,
                "https://www.janio.asia/resources/articles/major-e-commerce-shopping-events-thailand",
            ),
            (
                "9.9 / 10.10 start year",
                2018,
                "สมมติฐาน (Janio ไม่ระบุปีเริ่ม)",
                0,
                "https://www.janio.asia/resources/articles/major-e-commerce-shopping-events-thailand",
            ),
            ("monthly double date start year", 2019, "สมมติฐาน (ไม่พบแหล่งระบุปีเริ่ม)", 0, ""),
            ("payday sale (25th) start year", 2019, "สมมติฐาน (ไม่พบแหล่งระบุปีเริ่ม)", 0, ""),
            (
                "Black Friday start year",
                2019,
                "Amazon เปิดสำนักงานไทย 2019 (Janio)",
                1,
                "https://www.janio.asia/resources/articles/major-e-commerce-shopping-events-thailand",
            ),
            (
                "double date discount",
                0.18,
                "DataWeave: Lazada 11.11 ปี 2017 ส่วนลดเฉลี่ยแฟชั่น ~18% (ID), อิเล็กทรอนิกส์ 4.1%",
                1,
                "https://blog.dataweave.com/under-the-microscope-lazadas-11-11-online-revolution-sale-8e2313d8cbae",
            ),
            ("payday / Black Friday discount", 0.1, "สมมติฐาน (ไม่พบตัวเลข)", 0, ""),
        ],
        columns=["parameter", "value", "note", "verified", "source_url"],
    )
    _pr = pd.DataFrame({"date": pd.date_range(PR_START, PR_END, freq="D")})
    _y, _m, _dd = (_pr["date"].dt.year, _pr["date"].dt.month, _pr["date"].dt.day)
    _mega = pd.Series(False, index=_pr.index)
    for _k in ["9.9", "10.10", "11.11", "12.12"]:
        _mm = int(_k.split(".")[0])
        _mega |= (_m == _mm) & (_dd == _mm) & (_y >= PR_START_YEAR[_k])
    _monthly = (_m <= 8) & (_dd == _m) & (_y >= PR_START_YEAR["MONTHLY_DOUBLE_DATE"])
    _payday = (_dd == 25) & (_y >= PR_START_YEAR["PAYDAY_SALE"])
    _bf = _pr["date"].isin([_pr_black_friday(y) for y in range(2015, 2026)]) & (_y >= PR_START_YEAR["BLACK_FRIDAY"])
    _flags = {"MEGA_DOUBLE_DATE": _mega, "MONTHLY_DOUBLE_DATE": _monthly, "BLACK_FRIDAY": _bf, "PAYDAY_SALE": _payday}
    for _k, _v in _flags.items():
        _pr["is_" + _k.lower()] = _v.astype(int)
    _pr["promo_type"] = np.select([_flags[k] for k in PR_PRIORITY], PR_PRIORITY, default="NONE")
    _pr["promo_flag"] = (_pr["promo_type"] != "NONE").astype(int)
    _pr["n_promo_types"] = _pr[["is_" + k.lower() for k in PR_PRIORITY]].sum(axis=1)
    _pr["marketplace_campaign"] = np.where(
        _mega | _monthly,
        _m.astype(str) + "." + _m.astype(str),
        np.where(_pr["promo_type"] == "NONE", "", _pr["promo_type"]),
    )
    _pr["discount_pct"] = _pr["promo_type"].map(PR_DISCOUNT).fillna(0.0)
    _pr["effective_price_index"] = (1 - _pr["discount_pct"]).round(4)
    _pr["free_shipping_flag"] = (_mega | _monthly).astype(int)
    _pr["coupon_flag"] = (_mega | _monthly).astype(int)
    _pr["new_product_flag"] = np.nan
    _pr["assumption_note"] = (
        "start years partly assumed; payday/BF discount assumed; free shipping/coupon assumed on double dates"
    )
    _pr["is_imputed"] = 1
    promo_calendar_daily_df = _pr
    return {
        "PR_START_YEAR": PR_START_YEAR,
        "PR_DISCOUNT": PR_DISCOUNT,
        "PR_PRIORITY": PR_PRIORITY,
        "PR_START": PR_START,
        "PR_END": PR_END,
        "promo_benchmark_df": promo_benchmark_df,
        "promo_calendar_daily_df": promo_calendar_daily_df,
    }
