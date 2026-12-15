import numpy as np
import pandas as pd


def make_namespace(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2022-01-03", "2025-12-28", freq="D")
    n = len(days)
    fb = rng.gamma(5, 2000, n).round(2)
    tt = rng.gamma(4, 1500, n).round(2)
    sim = pd.DataFrame(
        {
            "date": days,
            "Facebook_spend": fb,
            "TikTok_spend": tt,
            "Facebook_impressions": (fb * 30).astype(int),
            "total_revenue": (50_000 + 2.1 * fb + 1.4 * tt + rng.normal(0, 3000, n)).round(2),
        }
    )
    holidays = pd.DataFrame(
        {
            "date": days,
            "is_holiday": (rng.random(n) < 0.05).astype(int),
            "holiday_name": np.where(rng.random(n) < 0.05, "Songkran", None),
        }
    )
    weeks = pd.date_range("2022-01-03", "2025-12-22", freq="W-MON")
    festival = pd.DataFrame(
        {
            "week_start": weeks,
            "payday_flag": (np.arange(len(weeks)) % 4 == 0).astype(int),
            "temperature_mean": rng.normal(29, 2, len(weeks)).round(2),
        }
    )
    months = pd.date_range("2022-01-01", "2025-12-01", freq="MS")
    fuel = pd.DataFrame(
        {
            "month": np.repeat(months, 2),
            "fuel_type": ["diesel", "gasohol95"] * len(months),
            "price_thb": rng.normal(35, 3, 2 * len(months)).round(2),
        }
    )
    planned = pd.DataFrame({"month": months.strftime("%Y-%m"), "planned_budget": rng.normal(9e5, 5e4, len(months))})
    benchmark = pd.DataFrame({"channel": ["Facebook", "TikTok"], "ctr_pct": [0.9, 0.8]})
    kaggle = {"mmm_data.csv": pd.DataFrame({"week": range(10), "sales": rng.normal(100, 5, 10)})}
    anomalies = pd.DataFrame({"table_name": ["df", "df"], "date": days[:2], "z": [5.5, 6.1]})
    ext = pd.Timestamp("2026-12-01T00:00:00Z")
    catalog = pd.DataFrame(
        [
            ("df", 1, 1, "PySiMMMulator 0.6.2", "SIM", "daily", "date"),
            ("hol_daily", 1, 0, "holidays 0.60", "LIB", "daily", "date"),
            ("festival_weekly_df", 1, 0, "rule calendar", "RULE", "weekly", "week_start"),
            ("fuel_price_monthly_df", 1, 0, "EPPO", "FILE", "monthly", "month"),
            ("planned_budget_monthly_df", 1, 1, "flat plan", "SIM", "monthly", "month"),
            ("ctr_benchmark_df", 1, 0, "WordStream", "HTML", "benchmark", None),
            ("ds1[mmm_data.csv]", 1, 0, "Kaggle someone/mmm-data", "API", None, None),
        ],
        columns=["table_name", "registered", "is_synthetic", "data_source", "method", "grain", "date_col"],
    )
    catalog["extracted_at"] = ext
    catalog["notebook_section"] = "test"
    return {
        "df": sim,
        "hol_daily": holidays,
        "festival_weekly_df": festival,
        "fuel_price_monthly_df": fuel,
        "planned_budget_monthly_df": planned,
        "ctr_benchmark_df": benchmark,
        "ds1": kaggle,
        "anomaly_flags_df": anomalies,
        "data_catalog_df": catalog,
    }
