from __future__ import annotations

import numpy as np
import pandas as pd

PRACHACHAT = "https://www.prachachat.net/?p=533926"
EVENTS = [
    ("gov_stimulus", "tax_deduction", "ช้อปช่วยชาติ 2558", "2015-12-25", "2015-12-31", PRACHACHAT),
    ("gov_stimulus", "tax_deduction", "ช้อปช่วยชาติ 2559", "2016-12-14", "2016-12-31", PRACHACHAT),
    ("gov_stimulus", "tax_deduction", "ช้อปช่วยชาติ 2560", "2017-11-11", "2017-12-03", PRACHACHAT),
    ("gov_stimulus", "tax_deduction", "ช้อปช่วยชาติ 2561 (ยางรถ/หนังสือ/OTOP)", "2018-12-15", "2019-01-16", PRACHACHAT),
    ("gov_stimulus", "tax_deduction", "ช้อปดีมีคืน 2563", "2020-10-23", "2020-12-31", PRACHACHAT),
    (
        "gov_stimulus",
        "tax_deduction",
        "ช้อปดีมีคืน 2565",
        "2022-01-01",
        "2022-02-15",
        "https://www.samsung.com/th/offer/shop-dee-mee-kuen-2022",
    ),
    (
        "gov_stimulus",
        "tax_deduction",
        "ช้อปดีมีคืน 2566",
        "2023-01-01",
        "2023-02-15",
        "https://www.thairath.co.th/money/economics/thai_economics/2617288",
    ),
    (
        "gov_stimulus",
        "tax_deduction",
        "Easy E-Receipt 2567",
        "2024-01-01",
        "2024-02-15",
        "https://thestandard.co/easy-e-receipt-2567/",
    ),
    (
        "gov_stimulus",
        "tax_deduction",
        "Easy E-Receipt 2.0",
        "2025-01-16",
        "2025-02-28",
        "https://www.matichon.co.th/economy/news_5001333",
    ),
    (
        "gov_stimulus",
        "co_payment",
        "ชิมช้อปใช้ (เฟส 1-3)",
        "2019-09-27",
        "2020-01-31",
        "https://www.thairath.co.th/news/society/1720538",
    ),
    (
        "gov_stimulus",
        "co_payment",
        "คนละครึ่ง เฟส 1",
        "2020-10-23",
        "2020-12-31",
        "https://www.bangkokbiznews.com/news/detail/909797",
    ),
    (
        "gov_stimulus",
        "co_payment",
        "คนละครึ่ง เฟส 2",
        "2021-01-01",
        "2021-03-31",
        "https://www.thaipbs.or.th/now/content/3241",
    ),
    (
        "gov_stimulus",
        "co_payment",
        "คนละครึ่ง เฟส 3",
        "2021-07-01",
        "2021-12-31",
        "https://www.thairath.co.th/money/economics/thai_economics/2295920",
    ),
    (
        "gov_stimulus",
        "co_payment",
        "คนละครึ่ง เฟส 4",
        "2022-02-01",
        "2022-04-30",
        "https://www.thairath.co.th/money/economics/thai_economics/2295920",
    ),
    (
        "gov_stimulus",
        "co_payment",
        "คนละครึ่ง เฟส 5",
        "2022-09-01",
        "2022-10-31",
        "https://thethaiger.com/th/news/630729/",
    ),
    (
        "gov_stimulus",
        "co_payment",
        "คนละครึ่งพลัส",
        "2025-10-29",
        "2025-12-31",
        "https://www.thairath.co.th/news/society/2886801",
    ),
    (
        "gov_stimulus",
        "cash_transfer",
        "เงิน 10,000 บาท เฟส 1 (บัตรสวัสดิการ/ผู้พิการ)",
        "2024-09-25",
        "2024-09-30",
        "https://www.pptvhd36.com/wealth/economic/233175",
    ),
    (
        "gov_stimulus",
        "cash_transfer",
        "เงิน 10,000 บาท เฟส 2 (ผู้สูงอายุ)",
        "2025-01-27",
        "2025-01-27",
        "https://www.thairath.co.th/money/economics/thai_economics/2836561",
    ),
    (
        "major_event",
        "covid_mall_closure",
        "กทม. ปิดห้าง (เปิดเฉพาะซูเปอร์/ร้านยา) 2020",
        "2020-03-22",
        "2020-05-16",
        "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Thailand",
    ),
    (
        "major_event",
        "covid_curfew",
        "เคอร์ฟิวทั่วประเทศ",
        "2020-04-03",
        "2020-06-14",
        "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Thailand",
    ),
    (
        "major_event",
        "covid_emergency",
        "พ.ร.ก.ฉุกเฉิน COVID",
        "2020-03-26",
        "2022-09-30",
        "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Thailand",
    ),
    (
        "major_event",
        "covid_mall_closure",
        "ห้างใน 13 จังหวัดแดงเข้มปิด 2021",
        "2021-07-20",
        "2021-08-31",
        "https://www.nationthailand.com/in-focus/40003441",
    ),
    (
        "major_event",
        "covid_reopen",
        "เปิดประเทศ Test & Go",
        "2021-11-01",
        "2021-12-21",
        "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Thailand",
    ),
    (
        "major_event",
        "election",
        "เลือกตั้งทั่วไป 2562",
        "2019-03-24",
        "2019-03-24",
        "https://en.wikipedia.org/wiki/2019_Thai_general_election",
    ),
    (
        "major_event",
        "election",
        "เลือกตั้งทั่วไป 2566",
        "2023-05-14",
        "2023-05-14",
        "https://en.wikipedia.org/wiki/2023_Thai_general_election",
    ),
    (
        "major_event",
        "royal_event",
        "สวรรคต ร.9",
        "2016-10-13",
        "2016-10-13",
        "https://en.wikipedia.org/wiki/Death_and_funeral_of_Bhumibol_Adulyadej",
    ),
    (
        "major_event",
        "royal_event",
        "พระราชพิธีถวายพระเพลิงพระบรมศพ ร.9",
        "2017-10-26",
        "2017-10-26",
        "https://en.wikipedia.org/wiki/Death_and_funeral_of_Bhumibol_Adulyadej",
    ),
    (
        "major_event",
        "royal_event",
        "พระราชพิธีบรมราชาภิเษก ร.10",
        "2019-05-04",
        "2019-05-06",
        "https://en.wikipedia.org/wiki/Coronation_of_Vajiralongkorn",
    ),
    (
        "platform_change",
        "fb_feed_friends_first",
        "Facebook News Feed meaningful interactions",
        "2018-01-11",
        None,
        "https://fortune.com/2018/01/11/mark-zuckerberg-facebook-meaningful/",
    ),
    (
        "platform_change",
        "ios_att",
        "iOS 14.5 App Tracking Transparency",
        "2021-04-26",
        None,
        "https://www.macrumors.com/2021/04/20/app-tracking-transparency-april-26-enforcement",
    ),
    (
        "platform_change",
        "meta_outage",
        "Facebook/Instagram/WhatsApp ล่มทั่วโลก",
        "2021-10-04",
        "2021-10-04",
        "https://en.wikipedia.org/wiki/2021_Facebook_outage",
    ),
    (
        "platform_change",
        "pdpa",
        "PDPA บังคับใช้เต็ม",
        "2022-06-01",
        None,
        "https://www.trade.gov/market-intelligence/thailand-personal-data-protection-act",
    ),
    (
        "platform_change",
        "ua_sunset",
        "Universal Analytics หยุดประมวลผล (GA4)",
        "2023-07-01",
        None,
        "https://support.google.com/analytics/answer/11583528",
    ),
    (
        "platform_change",
        "chrome_3pc_1pct",
        "Chrome ปิด third-party cookies 1% ผู้ใช้",
        "2024-01-04",
        None,
        "https://developer.google.com/privacy-sandbox/3pcd/prepare/prepare-for-phaseout",
    ),
]


def event_calendar() -> pd.DataFrame:
    cal = pd.DataFrame(EVENTS, columns=["group", "category", "event", "start_date", "end_date", "source_url"])
    cal["is_step"] = cal["end_date"].isna().astype(int)
    cal["start_date"] = pd.to_datetime(cal["start_date"])
    cal["end_date"] = pd.to_datetime(cal["end_date"])
    cal["n_days"] = ((cal["end_date"] - cal["start_date"]).dt.days + 1).astype("Int64")
    cal.insert(0, "event_id", range(1, len(cal) + 1))
    return cal


def daily_flags(cal: pd.DataFrame, start="2015-01-01", end="2025-12-31") -> pd.DataFrame:
    days = pd.date_range(start, end, freq="D")
    flags = pd.DataFrame({"date": days})
    end_all = pd.Timestamp(end)
    for cat, g in cal.groupby("category", sort=False):
        f = np.zeros(len(days), dtype=int)
        for _, r in g.iterrows():
            e = end_all if pd.isna(r["end_date"]) else r["end_date"]
            f |= ((days >= r["start_date"]) & (days <= e)).astype(int)
        prefix = "post_" if g["is_step"].all() else ""
        flags[f"{prefix}{cat}"] = f
    for grp in ["gov_stimulus", "major_event"]:
        cols = list(cal.loc[cal["group"] == grp, "category"].unique())
        flags[f"{grp}_any"] = flags[cols].max(axis=1)
    open_end = cal["end_date"].fillna(end_all)
    flags["active_events"] = [
        "; ".join(cal.loc[(cal["start_date"] <= d) & (open_end >= d) & (cal["is_step"] == 0), "event"]) for d in days
    ]
    flags["is_imputed"] = 0
    return flags


def build(start="2015-01-01", end="2025-12-31") -> dict[str, pd.DataFrame]:
    cal = event_calendar()
    return {"event_calendar_df": cal, "event_flags_daily_df": daily_flags(cal, start, end)}
