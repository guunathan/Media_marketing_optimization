import pandas as pd
import pytest
from fakes import (
    FakeResponse,
    FakeSession,
    eppo_p09,
    open_meteo_air,
    open_meteo_archive,
    pcd_csv,
    wikimedia,
)

from mmo.ingestion import fuel_price, pm25, population, weather, wikipedia


def no_sleep(_seconds):
    return None


def failing(url, params):
    return FakeResponse(status_code=503)


def test_population_falls_back_to_bundled_snapshot():
    df = population.build(session=FakeSession(failing), delay=0)["province_population_df"]
    assert (df["load_mode"] == population.SNAPSHOT_MODE).all()
    assert df.groupby("year")["province_code"].nunique().eq(78).all()
    assert ((df["male"] + df["female"]) == df["total"]).all()
    assert df.loc[df["is_national"] == 1, "share_of_national"].eq(1.0).all()
    assert df["province_name_th"].notna().all()


def test_population_parses_live_files():
    def handler(url, p):
        yy = url.split("/")[-2]
        rows = [f"{yy}12|10|กรุงเทพมหานคร|||||||2,544,400|2,910,620|5,455,020|3,304,462|",
                f"{yy}12|00|ทั่วประเทศ|||||||32145282|33805928|65951210|29128519|", "|||||||||||||"]  # fmt: skip
        return FakeResponse("\n".join(rows).encode("utf-8-sig"))

    session = FakeSession(handler)
    df = population.build(session=session, delay=0)["province_population_df"]
    assert len(session.calls) == len(population.YEARS_BE)
    assert (df["load_mode"] == "LIVE").all()
    assert sorted(df["year"].unique()) == list(range(2015, 2026))
    bkk = df[df["province_code"] == 10].iloc[0]
    assert bkk["total"] == 5_455_020
    assert bkk["province_name_short_th"] == "กรุงเทพมหานคร"
    assert bkk["as_of_date"] == pd.Timestamp("2015-12-31")


def test_weather_chunks_by_year_and_types_times():
    session = FakeSession(lambda url, p: FakeResponse(payload=open_meteo_archive(p)))
    out = weather.build(start="2015-06-01", end="2017-02-10", session=session, sleep=no_sleep)
    assert [p["start_date"] for _, p in session.calls] == ["2015-06-01", "2016-01-01", "2017-01-01"]
    assert len(out["daily"]) == (pd.Timestamp("2017-02-10") - pd.Timestamp("2015-06-01")).days + 1
    assert out["daily"]["sunrise"].dtype.kind == "M"
    assert out["hourly"]["time"].is_unique


def test_weather_retries_rate_limit():
    replies = iter([FakeResponse(status_code=429), None])

    def handler(url, p):
        r = next(replies)
        return r or FakeResponse(payload=open_meteo_archive(p))

    waits = []
    out = weather.build(start="2020-01-01", end="2020-01-31", session=FakeSession(handler), sleep=waits.append)
    assert waits == [60]
    assert len(out["daily"]) == 31


def test_fuel_price_monthly_and_daily():
    out = fuel_price.build(raw=eppo_p09(), start="2015-01-01", end="2016-12-31")
    monthly, daily = out["fuel_price_monthly_df"], out["fuel_price_daily_df"]
    assert not monthly.duplicated(["month_start", "fuel"]).any()
    assert set(monthly["unit"]) == {"THB/kg", "THB/litre"}
    assert len(daily) == 731
    assert daily["gasohol95_e10"].notna().all()
    assert daily["is_imputed"].eq(1).all()


def test_pm25_live_parses_day_first_years():
    def handler(url, p):
        if "air-quality" in url:
            return FakeResponse(payload=open_meteo_air(p))
        year = next(y for y, f in pm25.PCD_FILES.items() if url.endswith(f))
        return FakeResponse(pcd_csv(year, day_first=year in pm25.PCD_DAY_FIRST))

    out = pm25.build(session=FakeSession(handler), sleep=no_sleep)
    pcd = out["pm25_pcd_snapshot_df"]
    assert (pcd["date"].dt.month <= 3).all()
    assert pcd["pm25_pcd_n_stations"].max() <= 5
    daily = out["pm25_daily_df"]
    assert (daily["pcd_load_mode"] == "live").all()
    assert daily.loc[daily["pm25_openmeteo_hours"] < pm25.OM_MIN_HOURS, "pm25_openmeteo_mean"].isna().all()


def test_pm25_snapshot_fallback_is_checksummed():
    def handler(url, p):
        return FakeResponse(payload=open_meteo_air(p)) if "air-quality" in url else FakeResponse(status_code=503)

    out = pm25.build(session=FakeSession(handler), sleep=no_sleep)
    daily = out["pm25_daily_df"]
    assert len(daily) == 4018
    assert (daily["pcd_load_mode"] == pm25.SNAPSHOT_MODE).all()
    assert daily.loc[daily["date"].dt.year == 2016, "has_pcd"].sum() > 300


@pytest.mark.parametrize(
    "fn, key",
    [
        (wikipedia.branded_search, "branded_search_proxy_daily_df"),
        (wikipedia.competitor_interest, "competitor_category_interest_daily_df"),
        (wikipedia.general_interest, "general_interest_daily_df"),
    ],
)
def test_wikipedia_builders(fn, key):
    out = fn(wikipedia.Client(FakeSession(wikimedia), sleep=no_sleep))
    df = out[key]
    assert not df.empty
    assert df["source"].str.startswith("Wikimedia").all()


def test_wikipedia_competitor_shares_sum_to_one():
    df = wikipedia.competitor_interest(wikipedia.Client(FakeSession(wikimedia), sleep=no_sleep))[
        "competitor_category_interest_daily_df"
    ]
    s = df.groupby("date")["share_total"].sum()
    assert ((s - 1).abs() < 0.01)[s > 0].all()
    assert df.loc[df["entity_type"] == "category", "share_total"].isna().all()


def test_wikipedia_rate_limit_gives_up():
    client = wikipedia.Client(FakeSession(lambda u, p: FakeResponse(status_code=429)), sleep=no_sleep)
    with pytest.raises(RuntimeError, match="rate-limited"):
        client.article_views("en.wikipedia", "Shopee")


def test_kaggle_reads_every_table_and_survives_failed_download(tmp_path):
    from mmo.ingestion import kaggle

    (tmp_path / "sub").mkdir()
    pd.DataFrame({"a": [1, 2], "b": ["x", ""]}).to_csv(tmp_path / "sub" / "one.csv", index=False)
    pd.DataFrame({"a": [3]}).to_csv(tmp_path / "two.tsv", sep="\t", index=False)
    (tmp_path / "readme.md").write_text("not a table")

    def downloader(handle):
        if handle == "bad/handle":
            raise RuntimeError("403")
        return str(tmp_path)

    out = kaggle.build({"ds1": "good/handle", "ds2": "bad/handle"}, downloader=downloader)
    assert out["ds2"] is None
    assert set(out["ds1"]) == {"one.csv", "two.tsv"}
    assert out["ds1"]["one.csv"]["b"].isna().sum() == 1
