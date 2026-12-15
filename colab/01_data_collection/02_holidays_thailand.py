YEARS = range(2015, 2026)
COUNTRY = "TH"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


countries = holidays.list_supported_countries(include_aliases=False)
financial = holidays.list_supported_financial(include_aliases=False)
localized = holidays.list_localized_countries(include_aliases=False)

print("จำนวนประเทศที่รองรับ        :", len(countries))
print("จำนวนตลาดการเงินที่รองรับ    :", len(financial), "->", sorted(financial))
print("ประเทศที่มีหลายภาษา (แปลชื่อได้):", len(localized))
print("ประเทศที่มีเขต/รัฐย่อย        :", sum(1 for v in countries.values() if v))

asean = ["TH", "MY", "SG", "ID", "VN", "PH", "LA", "KH", "MM", "BN"]
print("\nASEAN ที่รองรับ:", [c for c in asean if c in countries])


TH = holidays.TH
print("หมวดหมู่ (categories):", TH.supported_categories)
print("ภาษา (languages)     :", TH.supported_languages, "| ค่าเริ่มต้น:", TH.default_language)
print("เขตย่อย (subdivisions):", TH.subdivisions or "ไม่มี (ไทยมีแค่ระดับประเทศ)")
print("ช่วงปีที่รองรับ       :", TH.start_year, "-", TH.end_year)


th_2025 = holidays.country_holidays(COUNTRY, years=2025)
th_2025_en = holidays.country_holidays(COUNTRY, years=2025, language="en_US")

print("จำนวนวันหยุด public ปี 2025:", len(th_2025))
print("2025-04-14 เป็นวันหยุด?   :", date(2025, 4, 14) in th_2025, "->", th_2025.get("2025-04-14"))
print("ชื่ออังกฤษ                 :", th_2025_en.get("2025-04-14"))
print("วันทำงานใน เม.ย. 2025      :", th_2025.get_working_days_count("2025-04-01", "2025-04-30"))

for d, name in sorted(th_2025_en.items())[:8]:
    print(d, name)


OBS_PREFIX = "ชดเชย"

def to_english(name_th, en):
    if name_th.startswith(OBS_PREFIX):
        return en.tr("ชดเชย%s") % en.tr(name_th[len(OBS_PREFIX):])
    return en.tr(name_th)

rows = []
for cat in TH.supported_categories:
    th_obj = holidays.country_holidays(COUNTRY, years=YEARS, categories=cat)
    en_obj = holidays.country_holidays(COUNTRY, years=YEARS, categories=cat, language="en_US")
    for d in sorted(th_obj):
        for name_th in th_obj.get_list(d):
            rows.append({
                "date": pd.Timestamp(d),
                "name_th": name_th,
                "name_en": to_english(name_th, en_obj),
                "category": cat,
                "is_observed": name_th.startswith(OBS_PREFIX),
                "is_day_off": cat != "workday",
            })

hol_df = pd.DataFrame(rows)
hol_df["year"] = hol_df["date"].dt.year
hol_df["month"] = hol_df["date"].dt.month
hol_df["day_of_week"] = hol_df["date"].dt.day_name()
hol_df["is_weekend"] = hol_df["date"].dt.dayofweek >= 5
hol_df = hol_df.sort_values(["date", "category", "name_th"]).reset_index(drop=True)
hol_df.head(10)


field_info = pd.DataFrame({
    "field_name": hol_df.columns,
    "dtype": hol_df.dtypes.astype(str).values,
    "n_unique": hol_df.nunique().values,
    "n_null": hol_df.isna().sum().values,
    "example": [hol_df[c].iloc[0] for c in hol_df.columns],
})
print("shape:", hol_df.shape)
field_info


print("จำนวนแถวทั้งหมด (holiday x category):", len(hol_df))
print("จำนวนวันที่ไม่ซ้ำ                    :", hol_df["date"].nunique())
print("จำนวนชื่อวันหยุดไม่ซ้ำ (ไทย)          :", hol_df["name_th"].nunique())
print("ช่วงวันที่:", hol_df["date"].min().date(), "ถึง", hol_df["date"].max().date())

by_year_cat = pd.crosstab(hol_df["year"], hol_df["category"], margins=True, margins_name="รวม")
by_year_cat


pub = hol_df[hol_df["category"] == "public"]
pub_summary = pub.groupby("year").agg(
    rows=("name_th", "size"),
    unique_dates=("date", "nunique"),
    observed=("is_observed", "sum"),
    on_weekend=("is_weekend", "sum"),
)
pub_summary["weekday_days_off"] = pub[~pub["is_weekend"]].groupby("year")["date"].nunique()
pub_summary


print("null ทุกคอลัมน์:\n", hol_df.isna().sum().to_string(), "\n")
print("แถวซ้ำทั้งแถว             :", hol_df.duplicated().sum())
print("ซ้ำ (date, name_th)        :", hol_df.duplicated(["date", "name_th"]).sum(), "<- ถ้า > 0 แปลว่าชื่อเดียวกันอยู่หลายหมวดหมู่")
dup_date = hol_df[hol_df.duplicated("date", keep=False)].groupby("date")["name_en"].apply(list)
print("วันที่มีมากกว่า 1 แถว       :", len(dup_date))
dup_date.head(10)


(pub[~pub["is_observed"]]
   .groupby(["name_en", "name_th"])["year"].agg(n_years="nunique", years=lambda s: sorted(s.unique()))
   .sort_values("n_years")
   .reset_index())


cats = list(TH.supported_categories)
cnt = pd.crosstab(hol_df["year"], hol_df["category"]).reindex(columns=cats, fill_value=0)

fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
for ax, cat, color in zip(axes.flat, cats, PALETTE):
    ax.bar(cnt.index, cnt[cat], color=color, width=0.6)
    ax.set_title(cat, loc="left", fontsize=11)
    for x, y in zip(cnt.index, cnt[cat]):
        ax.text(x, y, str(y), ha="center", va="bottom", fontsize=9, color="#333")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    ax.set_ylim(0, cnt[cat].max() * 1.25 + 1)
fig.suptitle("Thai holidays per year by category (holidays 0.110)", x=0.01, ha="left")
fig.tight_layout()
plt.show()


m = pub.assign(kind=pub["is_observed"].map({False: "regular", True: "observed (in lieu)"}))
mc = (pd.crosstab(m["month"], m["kind"])
        .reindex(index=range(1, 13), columns=["regular", "observed (in lieu)"], fill_value=0))

fig, ax = plt.subplots(figsize=(11, 4))
bottom = 0
for kind, color in zip(["regular", "observed (in lieu)"], PALETTE):
    ax.bar(mc.index, mc[kind], bottom=bottom, color=color, width=0.6, label=kind,
           edgecolor="white", linewidth=2)
    bottom = bottom + mc[kind]
ax.set_xticks(range(1, 13), ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
ax.set_title(f"Public holidays per month, {min(YEARS)}-{max(YEARS)} total", loc="left")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
plt.show()


pd_dates = pub.drop_duplicates("date")
fig, ax = plt.subplots(figsize=(13, 3.2))
for y, g in pd_dates.groupby("year"):
    doy = g["date"].dt.dayofyear
    ax.scatter(doy, [y] * len(g), s=60, marker="|", linewidths=2.5, color=PALETTE[0])
ax.set_yticks(list(YEARS))
ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335],
              ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
ax.set_title("Public holiday dates by year (day of year)", loc="left")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
plt.show()


hol_daily = pd.DataFrame({"date": pd.date_range(f"{min(YEARS)}-01-01", f"{max(YEARS)}-12-31", freq="D")})
pub_dates = set(pub["date"])
off_dates = set(hol_df.loc[hol_df["is_day_off"], "date"])

hol_daily["is_weekend"] = hol_daily["date"].dt.dayofweek >= 5
hol_daily["is_public_holiday"] = hol_daily["date"].isin(pub_dates)
hol_daily["is_any_day_off_category"] = hol_daily["date"].isin(off_dates)
hol_daily["is_off"] = hol_daily["is_weekend"] | hol_daily["is_public_holiday"]
grp = (hol_daily["is_off"] != hol_daily["is_off"].shift()).cumsum()
hol_daily["off_streak_len"] = hol_daily.groupby(grp)["is_off"].transform("size").where(hol_daily["is_off"], 0)
hol_daily["is_long_weekend"] = hol_daily["off_streak_len"] >= 3

print("จำนวนวันทั้งหมด     :", len(hol_daily))
print("วันหยุด public       :", hol_daily["is_public_holiday"].sum())
print("วันหยุดยาว (>=3 วัน) :", hol_daily["is_long_weekend"].sum())
print(hol_daily.groupby(hol_daily["date"].dt.year)[["is_public_holiday", "is_long_weekend", "is_off"]].sum())
hol_daily[hol_daily["date"].between("2025-04-10", "2025-04-20")]


compare = {c: len(holidays.country_holidays(c, years=2025)) for c in ["TH", "MY", "SG", "ID", "VN", "PH", "US", "GB", "JP", "CN"]}
pd.Series(compare, name="public_holidays_2025").sort_values(ascending=False)
