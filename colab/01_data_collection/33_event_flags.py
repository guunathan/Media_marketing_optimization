import numpy as _evnp
import pandas as _evpd

EV_START, EV_END = "2015-01-01", "2025-12-31"
_EV_PRA = "https://www.prachachat.net/?p=533926"
EV_ROWS = [
    ("gov_stimulus", "tax_deduction", "ช้อปช่วยชาติ 2558", "2015-12-25", "2015-12-31", _EV_PRA),
    ("gov_stimulus", "tax_deduction", "ช้อปช่วยชาติ 2559", "2016-12-14", "2016-12-31", _EV_PRA),
    ("gov_stimulus", "tax_deduction", "ช้อปช่วยชาติ 2560", "2017-11-11", "2017-12-03", _EV_PRA),
    ("gov_stimulus", "tax_deduction", "ช้อปช่วยชาติ 2561 (ยางรถ/หนังสือ/OTOP)", "2018-12-15", "2019-01-16", _EV_PRA),
    ("gov_stimulus", "tax_deduction", "ช้อปดีมีคืน 2563", "2020-10-23", "2020-12-31", _EV_PRA),
    ("gov_stimulus", "tax_deduction", "ช้อปดีมีคืน 2565", "2022-01-01", "2022-02-15", "https://www.samsung.com/th/offer/shop-dee-mee-kuen-2022"),
    ("gov_stimulus", "tax_deduction", "ช้อปดีมีคืน 2566", "2023-01-01", "2023-02-15", "https://www.thairath.co.th/money/economics/thai_economics/2617288"),
    ("gov_stimulus", "tax_deduction", "Easy E-Receipt 2567", "2024-01-01", "2024-02-15", "https://thestandard.co/easy-e-receipt-2567/"),
    ("gov_stimulus", "tax_deduction", "Easy E-Receipt 2.0", "2025-01-16", "2025-02-28", "https://www.matichon.co.th/economy/news_5001333"),
    ("gov_stimulus", "co_payment", "ชิมช้อปใช้ (เฟส 1-3)", "2019-09-27", "2020-01-31", "https://www.thairath.co.th/news/society/1720538"),
    ("gov_stimulus", "co_payment", "คนละครึ่ง เฟส 1", "2020-10-23", "2020-12-31", "https://www.bangkokbiznews.com/news/detail/909797"),
    ("gov_stimulus", "co_payment", "คนละครึ่ง เฟส 2", "2021-01-01", "2021-03-31", "https://www.thaipbs.or.th/now/content/3241"),
    ("gov_stimulus", "co_payment", "คนละครึ่ง เฟส 3", "2021-07-01", "2021-12-31", "https://www.thairath.co.th/money/economics/thai_economics/2295920"),
    ("gov_stimulus", "co_payment", "คนละครึ่ง เฟส 4", "2022-02-01", "2022-04-30", "https://www.thairath.co.th/money/economics/thai_economics/2295920"),
    ("gov_stimulus", "co_payment", "คนละครึ่ง เฟส 5", "2022-09-01", "2022-10-31", "https://thethaiger.com/th/news/630729/"),
    ("gov_stimulus", "co_payment", "คนละครึ่งพลัส", "2025-10-29", "2025-12-31", "https://www.thairath.co.th/news/society/2886801"),
    ("gov_stimulus", "cash_transfer", "เงิน 10,000 บาท เฟส 1 (บัตรสวัสดิการ/ผู้พิการ)", "2024-09-25", "2024-09-30", "https://www.pptvhd36.com/wealth/economic/233175"),
    ("gov_stimulus", "cash_transfer", "เงิน 10,000 บาท เฟส 2 (ผู้สูงอายุ)", "2025-01-27", "2025-01-27", "https://www.thairath.co.th/money/economics/thai_economics/2836561"),
    ("major_event", "covid_mall_closure", "กทม. ปิดห้าง (เปิดเฉพาะซูเปอร์/ร้านยา) 2020", "2020-03-22", "2020-05-16", "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Thailand"),
    ("major_event", "covid_curfew", "เคอร์ฟิวทั่วประเทศ", "2020-04-03", "2020-06-14", "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Thailand"),
    ("major_event", "covid_emergency", "พ.ร.ก.ฉุกเฉิน COVID", "2020-03-26", "2022-09-30", "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Thailand"),
    ("major_event", "covid_mall_closure", "ห้างใน 13 จังหวัดแดงเข้มปิด 2021", "2021-07-20", "2021-08-31", "https://www.nationthailand.com/in-focus/40003441"),
    ("major_event", "covid_reopen", "เปิดประเทศ Test & Go", "2021-11-01", "2021-12-21", "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Thailand"),
    ("major_event", "election", "เลือกตั้งทั่วไป 2562", "2019-03-24", "2019-03-24", "https://en.wikipedia.org/wiki/2019_Thai_general_election"),
    ("major_event", "election", "เลือกตั้งทั่วไป 2566", "2023-05-14", "2023-05-14", "https://en.wikipedia.org/wiki/2023_Thai_general_election"),
    ("major_event", "royal_event", "สวรรคต ร.9", "2016-10-13", "2016-10-13", "https://en.wikipedia.org/wiki/Death_and_funeral_of_Bhumibol_Adulyadej"),
    ("major_event", "royal_event", "พระราชพิธีถวายพระเพลิงพระบรมศพ ร.9", "2017-10-26", "2017-10-26", "https://en.wikipedia.org/wiki/Death_and_funeral_of_Bhumibol_Adulyadej"),
    ("major_event", "royal_event", "พระราชพิธีบรมราชาภิเษก ร.10", "2019-05-04", "2019-05-06", "https://en.wikipedia.org/wiki/Coronation_of_Vajiralongkorn"),
    ("platform_change", "fb_feed_friends_first", "Facebook News Feed meaningful interactions", "2018-01-11", None, "https://fortune.com/2018/01/11/mark-zuckerberg-facebook-meaningful/"),
    ("platform_change", "ios_att", "iOS 14.5 App Tracking Transparency", "2021-04-26", None, "https://www.macrumors.com/2021/04/20/app-tracking-transparency-april-26-enforcement"),
    ("platform_change", "meta_outage", "Facebook/Instagram/WhatsApp ล่มทั่วโลก", "2021-10-04", "2021-10-04", "https://en.wikipedia.org/wiki/2021_Facebook_outage"),
    ("platform_change", "pdpa", "PDPA บังคับใช้เต็ม", "2022-06-01", None, "https://www.trade.gov/market-intelligence/thailand-personal-data-protection-act"),
    ("platform_change", "ua_sunset", "Universal Analytics หยุดประมวลผล (GA4)", "2023-07-01", None, "https://support.google.com/analytics/answer/11583528"),
    ("platform_change", "chrome_3pc_1pct", "Chrome ปิด third-party cookies 1% ผู้ใช้", "2024-01-04", None, "https://developer.google.com/privacy-sandbox/3pcd/prepare/prepare-for-phaseout"),
]
event_calendar_df = _evpd.DataFrame(EV_ROWS, columns=["group", "category", "event", "start_date", "end_date", "source_url"])
event_calendar_df["is_step"] = event_calendar_df["end_date"].isna().astype(int)
event_calendar_df["start_date"] = _evpd.to_datetime(event_calendar_df["start_date"])
event_calendar_df["end_date"] = _evpd.to_datetime(event_calendar_df["end_date"])
event_calendar_df["n_days"] = ((event_calendar_df["end_date"] - event_calendar_df["start_date"]).dt.days + 1).astype("Int64")
event_calendar_df.insert(0, "event_id", range(1, len(event_calendar_df) + 1))

_ev_days = _evpd.date_range(EV_START, EV_END, freq="D")
event_flags_daily_df = _evpd.DataFrame({"date": _ev_days})
_ev_end_all = _evpd.Timestamp(EV_END)
for _cat, _g in event_calendar_df.groupby("category", sort=False):
    _f = _evnp.zeros(len(_ev_days), dtype=int)
    for _, _r in _g.iterrows():
        _e = _ev_end_all if _evpd.isna(_r["end_date"]) else _r["end_date"]
        _f |= ((_ev_days >= _r["start_date"]) & (_ev_days <= _e)).astype(int)
    _pre = "post_" if _g["is_step"].all() else ""
    event_flags_daily_df[f"{_pre}{_cat}"] = _f
for _grp in ["gov_stimulus", "major_event"]:
    _cols = [c for c in event_calendar_df.loc[event_calendar_df["group"] == _grp, "category"].unique()]
    event_flags_daily_df[f"{_grp}_any"] = event_flags_daily_df[_cols].max(axis=1)
event_flags_daily_df["active_events"] = [
    "; ".join(event_calendar_df.loc[(event_calendar_df["start_date"] <= d) &
                                    (event_calendar_df["end_date"].fillna(_ev_end_all) >= d) &
                                    (event_calendar_df["is_step"] == 0), "event"]) for d in _ev_days]
event_flags_daily_df["is_imputed"] = 0

print("event_calendar_df:", event_calendar_df.shape, "| event_flags_daily_df:", event_flags_daily_df.shape,
      event_flags_daily_df["date"].min().date(), "->", event_flags_daily_df["date"].max().date())
event_flags_daily_df.to_csv("event_flags_daily_2015_2025.csv", index=False)
event_calendar_df[["event_id", "group", "category", "event", "start_date", "end_date", "n_days"]]


from IPython.display import display
import matplotlib.pyplot as plt
_ec, _ef = event_calendar_df, event_flags_daily_df
print(f"=== event_calendar_df: {len(_ec)} เหตุการณ์ ===")
print("ต่อกลุ่ม:", _ec["group"].value_counts().to_dict())
print("ชื่อซ้ำ:", int(_ec["event"].duplicated().sum()), "| end < start:", int((_ec["end_date"] < _ec["start_date"]).sum()),
      "| ไม่มี source_url:", int(_ec["source_url"].isna().sum()), "| ไม่มี end (เปลี่ยนถาวร):", int(_ec["end_date"].isna().sum()))
print("ช่วงเหตุการณ์ที่ทับกัน (หมวดเดียวกัน):")
_ov = []
for _cat, _g in _ec[_ec["is_step"] == 0].sort_values("start_date").groupby("category"):
    _g = _g.reset_index(drop=True)
    for i in range(1, len(_g)):
        if _g.loc[i, "start_date"] <= _g.loc[i - 1, "end_date"]:
            _ov.append((_cat, _g.loc[i - 1, "event"], _g.loc[i, "event"]))
print(_ov if _ov else "ไม่มี")

_flag_cols = [c for c in _ef.columns if c not in ("date", "active_events", "is_imputed")]
print(f"=== event_flags_daily_df: {_ef.shape[0]:,} rows x {_ef.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_ef['date'].min().date()} -> {_ef['date'].max().date()} | วันหาย: "
      f"{len(_evpd.date_range(_ef['date'].min(), _ef['date'].max())) - _ef['date'].nunique()} | date ซ้ำ: {_ef['date'].duplicated().sum()}")
display(_evpd.DataFrame({"field_name": _flag_cols, "days_flag_1": [int(_ef[c].sum()) for c in _flag_cols],
                         "share": [round(_ef[c].mean(), 4) for c in _flag_cols],
                         "first_date": [_ef.loc[_ef[c] == 1, "date"].min().date() if _ef[c].any() else None for c in _flag_cols],
                         "last_date": [_ef.loc[_ef[c] == 1, "date"].max().date() if _ef[c].any() else None for c in _flag_cols],
                         "n_null": [int(_ef[c].isna().sum()) for c in _flag_cols]}))
print("จำนวนวันที่มีธงต่อปี:")
display(_ef.assign(year=_ef["date"].dt.year).groupby("year")[[c for c in _flag_cols if not c.startswith("post_")]].sum())
print("วันที่มีหลายเหตุการณ์พร้อมกัน (สูงสุด 5 วันแรก):")
_ef_n = _ef["active_events"].str.count("; ") + (_ef["active_events"] != "").astype(int)
display(_ef.assign(n_active=_ef_n).sort_values(["n_active", "date"], ascending=[False, True]).head(5)[["date", "n_active", "active_events"]])

_evfig, _evax = plt.subplots(figsize=(15, 3.2))
_gant = _ec.assign(end_plot=_ec["end_date"].fillna(_evpd.Timestamp(EV_END)))
_ycat = {c: i for i, c in enumerate(_gant["category"].unique())}
_colors = {"gov_stimulus": "tab:green", "major_event": "tab:red", "platform_change": "tab:blue"}
for _, _r in _gant.iterrows():
    _evax.barh(_ycat[_r["category"]], (_r["end_plot"] - _r["start_date"]).days + 1, left=_r["start_date"],
               color=_colors[_r["group"]], alpha=0.35 if _r["is_step"] else 0.9, height=0.6)
_evax.set_yticks(list(_ycat.values())); _evax.set_yticklabels(list(_ycat.keys()), fontsize=7)
_evax.set_title("Event calendar 2015-2025 (green = gov stimulus, red = major event, blue = platform change; light = permanent)", loc="left")
_evax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
