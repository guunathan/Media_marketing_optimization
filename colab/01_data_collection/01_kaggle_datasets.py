DATA_EXT = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet")
NULL_TEXT = {"none", "null", "nan", "na", "n/a", "nat", "-", "?"}
DATE_WORDS = ("date", "time", "week", "month", "day", "period", "วันที่")


def download(handle):
    try:
        path = kagglehub.dataset_download(handle)
        print("Path to dataset files:", path)
        return path
    except Exception as e:
        print(f"ดาวน์โหลด {handle} ไม่สำเร็จ: {type(e).__name__}: {e}")
        print("   → ลองตั้งค่า Kaggle Secrets ตามเซลล์ด้านบน แล้วรันใหม่")
        return None

def list_data_files(path):
    files = sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
                   if os.path.isfile(f))
    print(f"ไฟล์ทั้งหมดใน dataset: {len(files)} ไฟล์")
    for f in files:
        print(f"  - {os.path.relpath(f, path)}  ({os.path.getsize(f):,} bytes)")
    data = [f for f in files if f.lower().endswith(DATA_EXT)]
    if len(data) < len(files):
        print(f"→ ไฟล์ข้อมูลที่จะสำรวจ: {len(data)} ไฟล์ (ข้ามไฟล์ที่ไม่ใช่ตาราง)")
    return data

def read_table(f):
    low = f.lower()
    name = os.path.basename(f)
    if low.endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(f, sheet_name=None, keep_default_na=False, na_values=[""])
        return {f"{name} [sheet: {s}]": d for s, d in sheets.items()}
    if low.endswith(".json"):
        return {name: pd.read_json(f)}
    if low.endswith(".parquet"):
        return {name: pd.read_parquet(f)}
    sep = "\t" if low.endswith(".tsv") else None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return {name: pd.read_csv(f, sep=sep, engine="python", encoding=enc,
                                      keep_default_na=False, na_values=[""])}
        except UnicodeDecodeError:
            continue
    raise ValueError(f"อ่านไฟล์ {name} ไม่ได้")

def _parse_dates(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(s, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            return pd.to_datetime(s, errors="coerce")

def detect_year(df):
    for c in df.columns:
        if str(c).strip().lower() in ("year", "yr", "ปี"):
            y = pd.to_numeric(df[c], errors="coerce")
            if y.notna().mean() > 0.8 and y.dropna().between(1900, 2100).all():
                return c, y.astype("Int64")
    cands = [c for c in df.columns if any(w in str(c).lower() for w in DATE_WORDS)]
    cands += [c for c in df.columns if c not in cands and
              (pd.api.types.is_datetime64_any_dtype(df[c]) or df[c].dtype == object
               or pd.api.types.is_string_dtype(df[c]))]
    for c in cands:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            continue
        d = s if pd.api.types.is_datetime64_any_dtype(s) else _parse_dates(s.astype("string"))
        ok = d.notna().mean()
        if ok > 0.8 and d.dt.year.between(1900, 2100).mean() > 0.8:
            return c, d.dt.year.astype("Int64")
    return None, None

def per_year(mask, year):
    if year is None:
        return None
    t = year[mask].value_counts(dropna=False).sort_index()
    t.index = t.index.map(lambda v: "ไม่ทราบปี" if pd.isna(v) else int(v))
    return t

def print_by_year(title, mask, year):
    n = int(mask.sum())
    if n == 0:
        print(f"  {title}: ไม่พบ")
        return
    t = per_year(mask, year)
    if t is None:
        print(f"  {title}: พบทั้งหมด {n} เคส (ไม่มีคอลัมน์วันที่ จึงแยกรายปีไม่ได้)")
    else:
        parts = ", ".join(f"ปี {y}: {c} เคส" for y, c in t.items())
        print(f"  {title}: {parts}  → รวมทั้งหมด {n} เคส")

def survey(df, name):
    bar = "=" * 90
    print(f"\n{bar}\n ตาราง: {name}\n{bar}")

    print(f"\n[1] Field names: มีทั้งหมด {df.shape[1]} field")
    display(pd.DataFrame({"field_name": [str(c) for c in df.columns],
                          "dtype": [str(t) for t in df.dtypes]},
                         index=range(1, df.shape[1] + 1)))
    dup_cols = pd.Index(df.columns)[pd.Index(df.columns).duplicated()].tolist()
    if dup_cols:
        print(" ชื่อ field ซ้ำกัน:", dup_cols)
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed:
        print(" มี field ไม่มีชื่อ (มักเป็นเลข index ที่ติดมากับไฟล์):", unnamed)

    print(f"\n[2] ขนาด: {df.shape[0]:,} rows × {df.shape[1]} columns")

    isna = df.isna()
    is_txt = lambda s: s.dtype == object or pd.api.types.is_string_dtype(s)
    txt = df.apply(lambda s: s.astype("string").str.strip() if is_txt(s)
                   else pd.Series(pd.NA, index=s.index, dtype="string"))
    blank = txt.eq("").fillna(False)
    null_text = txt.apply(lambda s: s.str.lower().isin(NULL_TEXT)).fillna(False)
    any_empty = isna | blank | null_text

    print("\n[3] จำนวนค่าที่ไม่ว่าง (non-null) ต่อ column")
    display(pd.DataFrame({
        "non_null": (~any_empty).sum(),
        "empty_ทุกแบบ": any_empty.sum(),
        "NaN/None": isna.sum(),
        'ข้อความว่าง ""': blank.sum(),
        'ข้อความ "None"/"null"/"NA"': null_text.sum(),
        "%empty": (any_empty.mean() * 100).round(2),
    }))
    row_nn = (~any_empty).sum(axis=1)
    print(f"  จำนวนค่าที่ไม่ว่างต่อ row (เต็มคือ {df.shape[1]}): จำนวน row ในแต่ละระดับ")
    display(row_nn.value_counts().sort_index(ascending=False)
            .rename_axis("non_null_ต่อ_row").to_frame("จำนวน_row"))

    date_col, year = detect_year(df)
    print("\n[4] จำนวน row แยกรายปี")
    if date_col is None:
        print("ตารางนี้ไม่มีคอลัมน์วันที่/ปี → แยกรายปีไม่ได้")
        numeric_time = [c for c in df.columns if any(w in str(c).lower() for w in DATE_WORDS + ("year",))]
        if numeric_time:
            print(f"  ℹ มี field {numeric_time} แต่ค่าเป็นตัวเลขลำดับ/ไม่ใช่วันที่จริง จึงไม่ใช้แยกรายปี")
    else:
        print(f"  ใช้คอลัมน์วันที่: '{date_col}'")
        t = per_year(pd.Series(True, index=df.index), year)
        display(t.rename_axis("ปี").to_frame("จำนวน_row"))

    print("\n[5] ตรวจค่าว่าง (NaN, None, ข้อความว่าง, ข้อความ 'None'/'null'/'NA')")
    print_by_year("row ที่มีค่าว่างอย่างน้อย 1 ช่อง", any_empty.any(axis=1), year)
    for c in df.columns[any_empty.any()]:
        print_by_year(f"  - field '{c}'", any_empty[c], year)

    print("\n[6] ตรวจ duplicate")
    dup_extra = df.duplicated(keep="first")
    dup_all = df.duplicated(keep=False)
    print_by_year("row ซ้ำทั้งแถว (นับเฉพาะส่วนเกิน)", dup_extra, year)
    if dup_all.any():
        print(f"    (แถวที่เกี่ยวข้องกับการซ้ำทั้งหมด {int(dup_all.sum())} แถว ตัวอย่าง:)")
        display(df[dup_all].head(10))
    if unnamed:
        rest = [c for c in df.columns if c not in unnamed]
        print_by_year(f"row ซ้ำเมื่อไม่นับ field {unnamed}", df.duplicated(subset=rest, keep="first"), year)
    if date_col is not None:
        keys = [date_col] + [c for c in df.columns if c != date_col and
                             (df[c].dtype == object or pd.api.types.is_string_dtype(df[c]))]
        key_dup = df.duplicated(subset=keys, keep="first")
        print_by_year(f"คีย์ซ้ำ {keys} (นับเฉพาะส่วนเกิน)", key_dup, year)
        if key_dup.any() and not dup_extra.equals(key_dup):
            display(df[df.duplicated(subset=keys, keep=False)].sort_values(keys).head(10))
    print("\nตัวอย่างข้อมูล 5 แถวแรก:")
    display(df.head())

def survey_dataset(handle):
    path = download(handle)
    if path is None:
        return None
    tables = {}
    for f in list_data_files(path):
        try:
            tables.update(read_table(f))
        except Exception as e:
            print(f"อ่านไฟล์ {os.path.basename(f)} ไม่ได้: {e}")
    if not tables:
        print("ไม่พบไฟล์ตารางข้อมูลใน dataset นี้")
    for name, df in tables.items():
        survey(df, name)
    return tables


ds1 = survey_dataset("orosas/marketing-mix-dataset")


ds2 = survey_dataset("muyiwawilliams/advertising-dataset")


ds3 = survey_dataset("yugagrawal95/sample-media-spends-data")


ds4 = survey_dataset("tohuangjia/advertising-simple-dataset")


ds5 = survey_dataset("yasserh/advertising-sales-dataset")


ds6 = survey_dataset("mediaearth/traditional-and-digital-media-impact-on-sales")


ds7=survey_dataset("loveall/clicks-conversion-tracking")
