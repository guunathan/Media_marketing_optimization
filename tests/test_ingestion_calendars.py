import pandas as pd

from mmo.ingestion import event_flags, festival, holidays_th, payday, school_terms


def test_holidays_daily_covers_every_day():
    out = holidays_th.build(years=range(2019, 2021))
    daily = out["hol_daily"]
    assert daily["date"].is_unique
    assert len(daily) == 731
    assert {"date", "is_public_holiday", "is_long_weekend"} <= set(daily.columns)
    assert not out["hol_df"].empty


def test_festival_weekly_is_monday_indexed():
    df = festival.build(start="2023-01-01", end="2024-12-31")["festival_weekly_df"]
    assert (pd.to_datetime(df["week_start"]).dt.day_of_week == 0).all()
    assert df["week_start"].is_unique


def test_school_terms_weekly_has_no_gaps():
    out = school_terms.build(end="2025-12-31")
    weekly = out["school_term_weekly_df"]
    steps = pd.to_datetime(weekly["week_start"]).diff().dropna().dt.days
    assert (steps == 7).all()
    assert not out["school_terms_df"].empty


def test_payday_daily_and_weekly_agree():
    out = payday.build(start="2024-01-01", end="2024-12-31")
    assert len(out["payday_daily_df"]) == 366
    assert len(out["payday_events_df"]) == 24
    assert (out["payday_events_df"]["pay_date"].dt.day_of_week < 5).all()
    assert out["payday_weekly_df"]["n_days"].sum() == 366


def test_event_flags_daily_range():
    out = event_flags.build(start="2020-01-01", end="2020-12-31")
    daily = out["event_flags_daily_df"]
    assert len(daily) == 366
    assert daily["date"].is_unique
    assert not out["event_calendar_df"].empty


def test_every_registered_source_resolves():
    from mmo import ingestion

    for name in ingestion.SOURCES:
        assert callable(ingestion.builder(name))


def test_collect_merges_outputs():
    from mmo import ingestion

    out = ingestion.collect(["holidays", "event_flags"])
    assert {"hol_df", "hol_daily", "event_calendar_df", "event_flags_daily_df"} <= set(out)
