import time as _wktime
from urllib.parse import quote as _wkquote
import numpy as _wknp
import pandas as _wkpd
import requests as _wkreq

WK_START, WK_END = "20150701", "20251231"
WK_UA = "ads-survey-colab/1.0 (personal research notebook; python-requests)"
WK_ARTICLES = {
    "Shopee": [("th.wikipedia", "ช้อปปี้"), ("th.wikipedia", "Shopee"), ("en.wikipedia", "Shopee")],
    "Lazada": [("th.wikipedia", "ลาซาด้า"), ("th.wikipedia", "Lazada"),
               ("en.wikipedia", "Lazada_Group"), ("en.wikipedia", "Lazada")],
}
WK_URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{p}/all-access/user/{a}/daily/{s}/{e}"

def _wk_fetch(project, article):
    _url = WK_URL.format(p=project, a=_wkquote(article, safe=""), s=WK_START, e=WK_END)
    for _try in range(4):
        _r = _wkreq.get(_url, headers={"User-Agent": WK_UA}, timeout=60)
        if _r.status_code == 404:
            return _wkpd.DataFrame(columns=["date", "views"])
        if _r.status_code == 429:
            _wktime.sleep(2 ** _try); continue
        _r.raise_for_status()
        _it = _wkpd.DataFrame(_r.json().get("items", []))
        if _it.empty:
            return _wkpd.DataFrame(columns=["date", "views"])
        return _wkpd.DataFrame({"date": _wkpd.to_datetime(_it["timestamp"].str[:8], format="%Y%m%d"),
                                "views": _it["views"].astype("int64")})
    raise RuntimeError(f"Wikimedia API rate-limited: {project} {article}")

_wk_rows = []
for _brand, _lst in WK_ARTICLES.items():
    for _proj, _art in _lst:
        _f = _wk_fetch(_proj, _art)
        _f["brand"], _f["project"], _f["article"] = _brand, _proj, _art
        if len(_f):
            _wk_rows.append(_f)
        print(f"{_brand:7s} {_proj:13s} {_art:14s} days={len(_f):5d} views={int(_f['views'].sum()) if len(_f) else 0:>10,}")
        _wktime.sleep(0.2)
wiki_pageviews_raw_df = (_wkpd.concat(_wk_rows, ignore_index=True)[["date", "brand", "project", "article", "views"]]
                         .sort_values(["brand", "project", "article", "date"]).reset_index(drop=True))
wiki_pageviews_raw_df["views"] = wiki_pageviews_raw_df["views"].astype("int64")

_wk_days = _wkpd.date_range(_wkpd.Timestamp(WK_START), _wkpd.Timestamp(WK_END), freq="D")
_wk_out = []
for _brand in WK_ARTICLES:
    _rb = wiki_pageviews_raw_df[wiki_pageviews_raw_df["brand"] == _brand]
    _pv = _rb.pivot_table(index="date", columns="project", values="views", aggfunc="sum").reindex(_wk_days)
    _pv = _pv.reindex(columns=["th.wikipedia", "en.wikipedia"])
    _first = _rb["date"].min()
    _b = _wkpd.DataFrame({"date": _wk_days, "brand": _brand})
    _b["views_th"] = _pv["th.wikipedia"].values
    _b["views_en"] = _pv["en.wikipedia"].values
    _alive = (_b["date"] >= _first).values
    for _c in ["views_th", "views_en"]:
        _b[_c] = _b[_c].where(~_alive | _b[_c].notna(), 0.0)
    _b["views_total"] = _b["views_th"] + _b["views_en"]
    _b["article_exists"] = _alive.astype(int)
    _b["views_total_7d"] = _b["views_total"].rolling(7, min_periods=7).mean().round(2)
    _base = _b.loc[_b["date"].dt.year == 2019, "views_total"].mean()
    _b["index_2019_100"] = (_b["views_total"] / _base * 100).round(2)
    _wk_out.append(_b)
branded_search_proxy_daily_df = _wkpd.concat(_wk_out, ignore_index=True)
branded_search_proxy_daily_df["is_proxy"] = 1
branded_search_proxy_daily_df["source"] = "Wikimedia REST API pageviews per-article (all-access, user)"

print("branded_search_proxy_daily_df:", branded_search_proxy_daily_df.shape,
      branded_search_proxy_daily_df["date"].min().date(), "->", branded_search_proxy_daily_df["date"].max().date())
branded_search_proxy_daily_df.to_csv("branded_search_proxy_daily_2015_2025.csv", index=False)
branded_search_proxy_daily_df.groupby("brand")[["views_th", "views_en", "views_total"]].sum()


import matplotlib.pyplot as plt
from IPython.display import display
def _wk_fields(df):
    return _wkpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].dropna().iloc[0] if df[c].notna().any() else None for c in df.columns]})

_w = branded_search_proxy_daily_df
print(f"=== branded_search_proxy_daily_df: {_w.shape[0]:,} rows x {_w.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_w['date'].min().date()} -> {_w['date'].max().date()} | แบรนด์: {_w['brand'].unique().tolist()}")
print(f"แถวซ้ำทั้งแถว: {_w.duplicated().sum()} | (date, brand) ซ้ำ: {_w.duplicated(['date', 'brand']).sum()}")
print("null ต่อคอลัมน์ (ก่อนมีบทความ = ว่าง):", {k: int(v) for k, v in _w.isna().sum().items() if v})
display(_wk_fields(_w))

print("วันแรกที่มีบทความ / ยอดรวม / ส่วน th ต่อแบรนด์:")
display(_w[_w["article_exists"] == 1].groupby("brand").agg(
    first_date=("date", "min"), days=("date", "count"), views_total=("views_total", "sum"),
    th_share=("views_th", lambda s: round(s.sum() / _w.loc[s.index, "views_total"].sum(), 4)),
    median_daily=("views_total", "median"), max_daily=("views_total", "max")))
print("ยอดเข้าชมรายปี (views_total):")
display(_w.assign(year=_w["date"].dt.year).pivot_table(index="year", columns="brand", values="views_total", aggfunc="sum").round(0))
print("ตรวจตัวเลขดิบ: ผลรวมราย title =", f"{int(wiki_pageviews_raw_df['views'].sum()):,}", "| ผลรวมในตาราง =", f"{int(_w['views_total'].sum()):,}")
_wdd = (_w["date"].dt.month == _w["date"].dt.day) & (_w["date"].dt.month >= 9)
print("ค่าเฉลี่ยรายวันในวัน 9.9-12.12 เทียบวันอื่น (หลังมีบทความ):")
display(_w[_w["article_exists"] == 1].assign(mega_double_date=_wdd).groupby(["brand", "mega_double_date"])["views_total"].mean().unstack().round(1))
print("วันที่ยอดสูงสุด 5 วันต่อแบรนด์:")
display(_w.sort_values("views_total", ascending=False).groupby("brand").head(5)[["date", "brand", "views_th", "views_en", "views_total"]])

_wkfig, _wkax = plt.subplots(1, 2, figsize=(15, 3.6))
for _bn, _g in _w.groupby("brand"):
    _g.set_index("date")["views_total"].resample("MS").sum().plot(ax=_wkax[0], label=_bn)
    _g.set_index("date")["views_th"].resample("MS").sum().plot(ax=_wkax[1], label=_bn)
_wkax[0].set_title("Monthly Wikipedia pageviews (th + en)", loc="left")
_wkax[1].set_title("Monthly Wikipedia pageviews (th only)", loc="left")
for _ax in _wkax:
    _ax.set_xlabel(""); _ax.legend(frameon=False); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
