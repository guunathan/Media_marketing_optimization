BASE_URL = "https://archive-api.open-meteo.com/v1/archive"


LATITUDE, LONGITUDE = 13.75, 100.50
START_DATE = "2015-01-01"
END_DATE = "2026-12-10"
TIMEZONE = "Asia/Bangkok"
DAILY_VARS = [
    "sunrise", "sunset", "daylight_duration", "sunshine_duration",
    "temperature_2m_mean", "temperature_2m_max", "apparent_temperature_mean", "temperature_2m_min",
    "precipitation_sum", "rain_sum", "precipitation_hours",
]
HOURLY_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature",
    "precipitation", "rain",
    "soil_temperature_0_to_7cm", "soil_temperature_7_to_28cm",
    "soil_temperature_28_to_100cm", "soil_temperature_100_to_255cm",
    "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm",
    "soil_moisture_28_to_100cm", "soil_moisture_100_to_255cm",
]

SLEEP_BETWEEN_YEARS = 8
MAX_RETRIES = 5


def year_chunks(start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    chunks = []
    for y in range(start.year, end.year + 1):
        s = max(start, pd.Timestamp(f"{y}-01-01"))
        e = min(end, pd.Timestamp(f"{y}-12-31"))
        chunks.append((s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")))
    return chunks

def call_archive(start, end):
    params = {
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "start_date": start, "end_date": end,
        "daily": ",".join(DAILY_VARS), "hourly": ",".join(HOURLY_VARS),
        "timezone": TIMEZONE,
    }
    for attempt in range(1, MAX_RETRIES + 1):
        r = requests.get(BASE_URL, params=params, timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            wait = 60 * attempt
            print(f"  HTTP {r.status_code} ช่วง {start}..{end} รอ {wait}s แล้วลองใหม่ ({attempt}/{MAX_RETRIES})")
            time.sleep(wait)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    raise RuntimeError(f"ดึง {start}..{end} ไม่สำเร็จหลัง retry {MAX_RETRIES} ครั้ง")

def fetch_all(start=START_DATE, end=END_DATE):
    daily_parts, hourly_parts, meta = [], [], None
    chunks = year_chunks(start, end)
    for i, (s, e) in enumerate(chunks, 1):
        print(f"[{i}/{len(chunks)}] ดึง {s} .. {e}")
        js = call_archive(s, e)
        if meta is None:
            meta = {k: v for k, v in js.items() if k not in ("daily", "hourly")}
        daily_parts.append(pd.DataFrame(js["daily"]))
        hourly_parts.append(pd.DataFrame(js["hourly"]))
        if i < len(chunks):
            time.sleep(SLEEP_BETWEEN_YEARS)
    return pd.concat(daily_parts, ignore_index=True), pd.concat(hourly_parts, ignore_index=True), meta


daily_raw, hourly_raw, meta = fetch_all()
print("metadata:", meta)
print("daily :", daily_raw.shape)
print("hourly:", hourly_raw.shape)

daily_raw.to_csv("open_meteo_daily_raw.csv", index=False)
hourly_raw.to_csv("open_meteo_hourly_raw.csv", index=False)


def to_typed(df, time_cols):
    out = df.copy()
    for c in time_cols:
        out[c] = pd.to_datetime(out[c], errors="coerce")
    return out

daily = to_typed(daily_raw, ["time", "sunrise", "sunset"])
hourly = to_typed(hourly_raw, ["time"])
daily.head()


def field_table(df, units):
    return pd.DataFrame({
        "field_name": df.columns,
        "unit": [units.get(c, "") for c in df.columns],
        "dtype": [str(t) for t in df.dtypes],
        "example": [df[c].dropna().iloc[0] if df[c].notna().any() else None for c in df.columns],
    })

print("=== DAILY fields ===")
display(field_table(daily, meta.get("daily_units", {})))
print("=== HOURLY fields ===")
display(field_table(hourly, meta.get("hourly_units", {})))


def null_summary(df):
    n = df.isna().sum()
    return pd.DataFrame({"null_count": n, "null_pct": (n / len(df) * 100).round(3)})

def null_by_year(df):
    return df.drop(columns="time").isna().groupby(df["time"].dt.year).sum()

print("=== DAILY null รวม ===");  display(null_summary(daily))
print("=== DAILY null รายปี ==="); display(null_by_year(daily))
print("=== HOURLY null รวม ===");  display(null_summary(hourly))
print("=== HOURLY null รายปี ==="); display(null_by_year(hourly))


def dup_by_year(df):
    tmp = pd.DataFrame({
        "year": df["time"].dt.year,
        "rows": 1,
        "dup_full_row": df.duplicated(keep="first"),
        "dup_time_key": df.duplicated(subset="time", keep="first"),
    })
    out = tmp.groupby("year").sum()
    out.loc["TOTAL"] = out.sum()
    return out

print("=== DAILY duplicate รายปี ===");  display(dup_by_year(daily))
print("=== HOURLY duplicate รายปี ==="); display(dup_by_year(hourly))


def coverage(df, freq):
    t = df["time"].dropna()
    expected = pd.date_range(t.min(), t.max(), freq=freq)
    missing = expected.difference(t)
    print(f"ตั้งแต่ {t.min()}  ถึง {t.max()}  (ปี {t.dt.year.min()} - {t.dt.year.max()})")
    print(f"จำนวนแถว {len(df):,}  | ควรมี {len(expected):,}  | timestamp ที่หายไป {len(missing):,}")
    if len(missing):
        print("ตัวอย่างที่หาย:", list(missing[:10]))
    per_year = t.dt.year.value_counts().sort_index().rename("rows")
    display(per_year.to_frame())

print("=== DAILY ===");  coverage(daily, "D")
print("=== HOURLY ==="); coverage(hourly, "h")


for name, wx_df in [("daily", daily), ("hourly", hourly)]:
    value_cols = [c for c in wx_df.columns if c != "time"]
    all_null = wx_df[wx_df[value_cols].isna().all(axis=1)]
    print(f"{name}: แถวที่ทุกค่าเป็น null = {len(all_null):,}",
          f"(ช่วง {all_null['time'].min()} .. {all_null['time'].max()})" if len(all_null) else "")


display(daily.describe().T)
display(hourly.describe().T)
