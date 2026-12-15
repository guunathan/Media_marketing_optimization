import time as _cctime
from urllib.parse import quote as _ccquote
import numpy as _ccnp
import pandas as _ccpd
import requests as _ccreq

CC_START, CC_END = "20150701", "20251231"
CC_UA = "ads-survey-colab/1.0 (personal research notebook; python-requests)"
CC_ENTITIES = {
    "Shopee":          ("competitor", [("th.wikipedia", "ช้อปปี้"), ("th.wikipedia", "Shopee"), ("en.wikipedia", "Shopee")], None),
    "Lazada":          ("competitor", [("th.wikipedia", "ลาซาด้า"), ("th.wikipedia", "Lazada"),
                                       ("en.wikipedia", "Lazada_Group"), ("en.wikipedia", "Lazada")], None),
    "TikTok Shop":     ("competitor", [("th.wikipedia", "ติ๊กต็อกช็อป"), ("en.wikipedia", "TikTok_Shop")], None),
    "JD Central":      ("competitor", [("th.wikipedia", "เจดี_เซ็นทรัล")], None),
    "Temu":            ("competitor", [("en.wikipedia", "Temu")], "2022-09-01"),
    "E-commerce":      ("category",   [("th.wikipedia", "การพาณิชย์อิเล็กทรอนิกส์"), ("th.wikipedia", "อีคอมเมิร์ซ"),
                                       ("th.wikipedia", "พาณิชย์อิเล็กทรอนิกส์"), ("en.wikipedia", "E-commerce")], None),
    "Online shopping": ("category",   [("th.wikipedia", "การซื้อของออนไลน์"), ("en.wikipedia", "Online_shopping")], None),
}
CC_URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{p}/all-access/user/{a}/daily/{s}/{e}"

def _cc_fetch(project, article):
    _url = CC_URL.format(p=project, a=_ccquote(article, safe=""), s=CC_START, e=CC_END)
    for _try in range(4):
        _r = _ccreq.get(_url, headers={"User-Agent": CC_UA}, timeout=60)
        if _r.status_code == 404:
            return _ccpd.DataFrame(columns=["date", "views"])
        if _r.status_code == 429:
            _cctime.sleep(2 ** _try); continue
        _r.raise_for_status()
        _it = _ccpd.DataFrame(_r.json().get("items", []))
        if _it.empty:
            return _ccpd.DataFrame(columns=["date", "views"])
        return _ccpd.DataFrame({"date": _ccpd.to_datetime(_it["timestamp"].str[:8], format="%Y%m%d"),
                                "views": _it["views"].astype("int64")})
    raise RuntimeError(f"Wikimedia API rate-limited: {project} {article}")

_cc_rows = []
for _ent, (_typ, _lst, _vf) in CC_ENTITIES.items():
    for _proj, _art in _lst:
        _f = _cc_fetch(_proj, _art)
        if _vf is not None:
            _f = _f[_f["date"] >= _ccpd.Timestamp(_vf)]
        print(f"{_ent:16s} {_proj:13s} {_art:26s} days={len(_f):5d} views={int(_f['views'].sum()) if len(_f) else 0:>11,}")
        if len(_f):
            _f = _f.assign(entity=_ent, entity_type=_typ, project=_proj, article=_art)
            _cc_rows.append(_f)
        _cctime.sleep(0.2)
cc_pageviews_raw_df = (_ccpd.concat(_cc_rows, ignore_index=True)[["date", "entity", "entity_type", "project", "article", "views"]]
                       .sort_values(["entity", "project", "article", "date"]).reset_index(drop=True))
cc_pageviews_raw_df["views"] = cc_pageviews_raw_df["views"].astype("int64")

_cc_days = _ccpd.date_range(_ccpd.Timestamp(CC_START), _ccpd.Timestamp(CC_END), freq="D")
_cc_out = []
for _ent, (_typ, _lst, _vf) in CC_ENTITIES.items():
    _re = cc_pageviews_raw_df[cc_pageviews_raw_df["entity"] == _ent]
    _pv = (_re.pivot_table(index="date", columns="project", values="views", aggfunc="sum")
           .reindex(index=_cc_days, columns=["th.wikipedia", "en.wikipedia"]))
    _first = _re["date"].min()
    _e = _ccpd.DataFrame({"date": _cc_days, "entity": _ent, "entity_type": _typ})
    _alive = (_e["date"] >= _first).values
    for _src, _c in [("th.wikipedia", "views_th"), ("en.wikipedia", "views_en")]:
        _has = _src in set(_re["project"])
        _e[_c] = _ccnp.where(_alive & _has, _pv[_src].fillna(0).values, _ccnp.nan)
    _e["views_total"] = _e[["views_th", "views_en"]].sum(axis=1, min_count=1)
    _e["article_exists"] = _alive.astype(int)
    _cc_out.append(_e)
competitor_category_interest_daily_df = _ccpd.concat(_cc_out, ignore_index=True)
_ccc = competitor_category_interest_daily_df["entity_type"] == "competitor"
for _c, _s in [("views_th", "share_th"), ("views_total", "share_total")]:
    _den = competitor_category_interest_daily_df[_c].where(_ccc).groupby(competitor_category_interest_daily_df["date"]).transform("sum")
    competitor_category_interest_daily_df[_s] = (competitor_category_interest_daily_df[_c] / _den.replace(0, _ccnp.nan)).where(_ccc).round(4)
competitor_category_interest_daily_df["views_total_7d"] = (competitor_category_interest_daily_df
    .groupby("entity")["views_total"].transform(lambda s: s.rolling(7, min_periods=7).mean()).round(2))
competitor_category_interest_daily_df["is_proxy"] = 1
competitor_category_interest_daily_df["source"] = "Wikimedia REST API pageviews per-article (all-access, user)"

print("competitor_category_interest_daily_df:", competitor_category_interest_daily_df.shape,
      competitor_category_interest_daily_df["date"].min().date(), "->", competitor_category_interest_daily_df["date"].max().date())
competitor_category_interest_daily_df.to_csv("competitor_category_interest_daily_2015_2025.csv", index=False)
competitor_category_interest_daily_df.groupby(["entity_type", "entity"])[["views_th", "views_en", "views_total"]].sum()


import matplotlib.pyplot as plt
from IPython.display import display
def _cc_fields(df):
    return _ccpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() if df[c].notna().any() else None for c in df.columns],
        "max": [df[c].max() if df[c].notna().any() else None for c in df.columns]})

_x = competitor_category_interest_daily_df
print(f"=== competitor_category_interest_daily_df: {_x.shape[0]:,} rows x {_x.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_x['date'].min().date()} -> {_x['date'].max().date()} | entity: {_x['entity'].nunique()}")
print(f"แถวซ้ำทั้งแถว: {_x.duplicated().sum()} | (date, entity) ซ้ำ: {_x.duplicated(['date', 'entity']).sum()}")
print("null ต่อคอลัมน์:", {k: int(v) for k, v in _x.isna().sum().items() if v})
display(_cc_fields(_x))

print("สรุปต่อ entity (หลังมีบทความ):")
display(_x[_x["article_exists"] == 1].groupby(["entity_type", "entity"]).agg(
    first_date=("date", "min"), days=("date", "count"), views_th=("views_th", "sum"), views_en=("views_en", "sum"),
    median_daily=("views_total", "median"), max_daily=("views_total", "max")))
print("ตรวจตัวเลขดิบ: ผลรวมราย title =", f"{int(cc_pageviews_raw_df['views'].sum()):,}",
      "| ผลรวมในตาราง =", f"{int(_x['views_total'].sum()):,}")
_shs = _x[_x["entity_type"] == "competitor"].groupby("date")[["share_th", "share_total"]].sum(min_count=1)
print("ตรวจ: ผลรวมส่วนแบ่งต่อวัน = 1 ->", bool(_ccnp.allclose(_shs.dropna(), 1, atol=1e-3)))
print("ส่วนแบ่งยอดอ่าน th.wikipedia ของคู่แข่ง (เฉลี่ยรายปี):")
display(_x[_x["entity_type"] == "competitor"].assign(year=_x["date"].dt.year)
        .pivot_table(index="year", columns="entity", values="share_th", aggfunc="mean").round(3))
print("ยอดอ่านหมวดรายปี (views_total):")
display(_x[_x["entity_type"] == "category"].assign(year=_x["date"].dt.year)
        .pivot_table(index="year", columns="entity", values="views_total", aggfunc="sum").round(0))

_ccfig, _ccax = plt.subplots(1, 2, figsize=(15, 3.6))
_cm = (_x[_x["entity_type"] == "competitor"].set_index("date").groupby("entity")["views_th"]
       .resample("MS").sum(min_count=1).unstack(0))
(_cm.div(_cm.sum(axis=1), axis=0)).plot.area(ax=_ccax[0], linewidth=0)
_ccax[0].set_title("Competitor share of th.wikipedia pageviews (monthly)", loc="left"); _ccax[0].legend(fontsize=7, frameon=False)
(_x[_x["entity_type"] == "category"].set_index("date").groupby("entity")["views_total"]
 .resample("MS").sum(min_count=1).unstack(0)).plot(ax=_ccax[1])
_ccax[1].set_title("Category pageviews (th + en, monthly)", loc="left"); _ccax[1].legend(fontsize=7, frameon=False)
for _ax in _ccax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
