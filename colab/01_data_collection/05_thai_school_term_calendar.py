import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
_SRC = {
    "sanook62": "https://www.sanook.com/campus/1399711/",
    "matichon63": "https://www.matichon.co.th/education/news_2177565",
    "thaipbs64": "https://www.thaipbs.or.th/news/content/304448",
    "thaipublica64": "https://thaipublica.org/2021/11/257404/",
    "matichon65": "https://www.matichon.co.th/local/education/news_3322800",
    "prachachat65": "https://www.prachachat.net/education/news-1104066",
    "thansettakij66": "https://www.thansettakij.com/news/general-news/563847",
    "khaosod68": "https://www.khaosod.co.th/around-thailand/news_9786840",
    "bkkbiz69": "https://www.bangkokbiznews.com/sustainability/education/1231724",
    "regulation": "https://www.thairath.co.th/lifestyle/life/2845511",
}
try:
    import holidays as _hol
    _th_pub = _hol.country_holidays("TH", years=range(2014, 2028))
except Exception:
    _th_pub = {}
def _next_bday(d):
    d = pd.Timestamp(d)
    while d.weekday() >= 5 or d.date() in _th_pub:
        d += pd.Timedelta(days=1)
    return d

_VERIFIED = {
    (2562, 2): {"close": ("2020-03-17", "sanook62", "COVID: all schools closed from 18 Mar 2020")},
    (2563, 1): {"open": ("2020-07-01", "matichon63", "COVID: opening moved from 16 May to 1 Jul"),
                "close": ("2020-11-13", "matichon63", "")},
    (2563, 2): {"open": ("2020-12-01", "matichon63", "COVID shortened calendar"),
                "close": ("2021-04-09", "matichon63", "")},
    (2564, 1): {"open": ("2021-06-14", "thaipbs64", "COVID: moved from 1 Jun to 14 Jun"),
                "close": ("2021-10-15", "thaipbs64", "")},
    (2564, 2): {"open": ("2021-11-01", "thaipublica64", "on-site from 1 Nov")},
    (2565, 1): {"open": ("2022-05-17", "matichon65", "16 May 2022 was a substitute holiday")},
    (2565, 2): {"open": ("2022-11-01", "prachachat65", "OBEC opening event")},
    (2566, 1): {"open": ("2023-05-15", "thansettakij66", "")},
    (2568, 1): {"open": ("2025-05-16", "khaosod68", ""),
                "close": ("2025-10-10", "khaosod68", "break starts 11 Oct; 30 Sep proposal not used")},
    (2569, 1): {"open": ("2026-05-18", "bkkbiz69", "most schools; some opened 14-15 May")},
}
_rows = []
for _y in range(2557, 2570):
    _ce = _y - 543
    for _term in (1, 2):
        if _term == 1:
            _o, _c = _next_bday(f"{_ce}-05-16"), pd.Timestamp(f"{_ce}-10-10")
        else:
            _o, _c = _next_bday(f"{_ce}-11-01"), pd.Timestamp(f"{_ce + 1}-03-31")
        rec = dict(academic_year_be=_y, term=_term, term_open=_o, term_last_day=_c,
                   open_imputed=1, close_imputed=1, open_src="regulation", close_src="regulation", note=[])
        for k, (d, src, note) in _VERIFIED.get((_y, _term), {}).items():
            rec[f"term_{'open' if k == 'open' else 'last_day'}"] = pd.Timestamp(d)
            rec[f"{k}_imputed"] = 0; rec[f"{k}_src"] = src
            if note: rec["note"].append(note)
        rec["note"] = "; ".join(rec["note"])
        _rows.append(rec)
school_terms_df = pd.DataFrame(_rows)
_t1 = school_terms_df[school_terms_df.term == 1].set_index("academic_year_be")["term_open"]
school_terms_df["coverage_end"] = school_terms_df["academic_year_be"].map(
    lambda y: _t1.get(y + 1, pd.Timestamp(f"{y - 542}-05-16")) - pd.Timedelta(days=1))
school_terms_df.loc[school_terms_df.term == 1, "coverage_end"] = pd.NaT
school_terms_df["academic_year_ce"] = school_terms_df["academic_year_be"] - 543
school_terms_df["open_source_url"] = school_terms_df["open_src"].map(_SRC)
school_terms_df["close_source_url"] = school_terms_df["close_src"].map(_SRC)
school_terms_df = school_terms_df.drop(columns=["open_src", "close_src"])

_t = school_terms_df
assert (_t["term_open"] < _t["term_last_day"]).all(), "open must be before close"
for y, g in _t.groupby("academic_year_be"):
    g = g.sort_values("term")
    assert g.iloc[0]["term_last_day"] < g.iloc[1]["term_open"], f"{y}: term 1 overlaps term 2"
_ys = sorted(_t["academic_year_be"].unique())
for a, b in zip(_ys, _ys[1:]):
    if b == a + 1:
        assert _t[(_t.academic_year_be == a) & (_t.term == 2)]["term_last_day"].iloc[0] < \
               _t[(_t.academic_year_be == b) & (_t.term == 1)]["term_open"].iloc[0], f"{a}->{b} overlap"

_days = pd.DataFrame({"date": pd.date_range("2014-12-29", pd.Timestamp.today().normalize())})
_days["weekday"] = _days["date"].dt.weekday < 5
_days["in_term"] = 0; _days["covered"] = 0; _days["imputed"] = 0; _days["term_imp"] = 0
_days["academic_year_be"] = np.nan; _days["term"] = np.nan
for _, r in school_terms_df.iterrows():
    m = (_days.date >= r.term_open) & (_days.date <= r.term_last_day)
    _days.loc[m, "in_term"] = 1
    _days.loc[m, "academic_year_be"] = r.academic_year_be
    _days.loc[m, "term"] = r.term
    if r.open_imputed or r.close_imputed:
        _days.loc[m, "term_imp"] = 1
    if r.open_imputed: _days.loc[_days.date == r.term_open, "imputed"] = 1
    if r.close_imputed: _days.loc[_days.date == r.term_last_day, "imputed"] = 1
for y, g in school_terms_df.groupby("academic_year_be"):
    cov_end = g["coverage_end"].dropna().iloc[0]
    _days.loc[(_days.date >= g["term_open"].min()) & (_days.date <= cov_end), "covered"] = 1
_days["school_day"] = (_days["in_term"] & _days["weekday"]).astype(int)
_days["week_start"] = _days["date"] - pd.to_timedelta(_days["date"].dt.weekday, unit="D")
_opens = set(school_terms_df["term_open"] - pd.to_timedelta(school_terms_df["term_open"].dt.weekday, unit="D"))
_closes = set(school_terms_df["term_last_day"] - pd.to_timedelta(school_terms_df["term_last_day"].dt.weekday, unit="D"))

school_term_weekly_df = _days.groupby("week_start").agg(
    n_days=("date", "size"),
    school_days=("school_day", "sum"),
    covered_days=("covered", "sum"),
    imputed_days=("imputed", "max"),
    term_imp=("term_imp", "max"),
    academic_year_be=("academic_year_be", "max"),
    term=("term", "max"),
).reset_index()
school_term_weekly_df["in_term_share"] = school_term_weekly_df["school_days"] / 5
school_term_weekly_df["is_term_open_week"] = school_term_weekly_df["week_start"].isin(_opens).astype(int)
school_term_weekly_df["is_term_close_week"] = school_term_weekly_df["week_start"].isin(_closes).astype(int)
school_term_weekly_df["is_imputed"] = school_term_weekly_df["imputed_days"].astype(int)
school_term_weekly_df["term_has_imputed"] = school_term_weekly_df["term_imp"].astype(int)
school_term_weekly_df["is_unknown"] = (school_term_weekly_df["covered_days"] == 0).astype(int)
_open_weeks = np.array(sorted(_opens), dtype="datetime64[ns]")
def _weeks_to_open(ws):
    nxt = _open_weeks[_open_weeks >= np.datetime64(ws)]
    return int((nxt[0] - np.datetime64(ws)) / np.timedelta64(7, "D")) if len(nxt) else np.nan
school_term_weekly_df["weeks_to_term_open"] = school_term_weekly_df["week_start"].map(_weeks_to_open)
_unk = school_term_weekly_df["is_unknown"] == 1
school_term_weekly_df.loc[_unk, ["school_days", "in_term_share"]] = np.nan
school_term_weekly_df = school_term_weekly_df.drop(columns=["covered_days", "imputed_days", "term_imp"])

_w = school_term_weekly_df
assert (_w["week_start"].dt.weekday == 0).all(), "week_start must be Monday"
assert _w["week_start"].is_unique and (_w["week_start"].diff().dropna() == pd.Timedelta(days=7)).all()
assert _w["school_days"].dropna().between(0, 5).all()

print("school_terms_df:", school_terms_df.shape, "| school_term_weekly_df:", school_term_weekly_df.shape)
print(school_terms_df[["academic_year_be", "term", "term_open", "term_last_day", "open_imputed", "close_imputed", "note"]].to_string(index=False))
print("\nrule-filled share: open", school_terms_df.open_imputed.mean().round(2), "| close", school_terms_df.close_imputed.mean().round(2))
_sd = _days[_days.covered == 1].groupby("academic_year_be")["school_day"].sum()
_sd = _sd[_sd.index.isin(range(2558, 2569))]
print("\nMon-Fri school days per full academic year (holidays not removed):"); print(_sd.astype(int).to_string())
school_term_weekly_df.to_csv("thai_school_terms_weekly_2015_today.csv", index=False)

C1, C2, GRAY, INK, INK2 = "#257de0", "#f47230", "#bdbdbd", "#191919", "#666666"
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [1.7, 1]})

_years = sorted(school_terms_df["academic_year_be"].unique())
for i, y in enumerate(_years):
    base = pd.Timestamp(f"{y - 543}-05-01")
    for _, r in school_terms_df[school_terms_df.academic_year_be == y].iterrows():
        x0 = (r.term_open - base).days; w = (r.term_last_day - r.term_open).days + 1
        col = C1 if r.term == 1 else C2
        ax1.barh(i, w, left=x0, height=0.55, color=col, edgecolor="white", linewidth=2,
                 hatch="///" if (r.open_imputed and r.close_imputed) else ("//" if (r.open_imputed or r.close_imputed) else None), alpha=0.95)
        ax1.text(x0 + 3, i, f"{r.term_open:%d %b} - {r.term_last_day:%d %b %y}", va="center",
                 fontsize=7, color=INK, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax1.set_yticks(range(len(_years)), [f"{y} ({y - 543})" for y in _years])
ax1.invert_yaxis()
_mt = pd.date_range("2021-05-01", periods=13, freq="MS")
ax1.set_xticks([(d - pd.Timestamp("2021-05-01")).days for d in _mt], [f"{d:%b}" for d in _mt])
ax1.set_xlim(0, 380)
ax1.set_title("Thai OBEC school terms by academic year", loc="left", fontsize=12, color=INK)
from matplotlib.patches import Patch
ax1.legend(handles=[Patch(color=C1, label="Term 1"), Patch(color=C2, label="Term 2"),
                    Patch(facecolor="white", edgecolor=INK2, hatch="///", label="hatched = rule-filled date(s); solid = news")],
           loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, fontsize=8, frameon=False)

_p = school_term_weekly_df
ax2.fill_between(_p.week_start, _p.in_term_share.fillna(0), step="post", color=C1, alpha=0.35, linewidth=0)
ax2.step(_p.week_start, _p.in_term_share, where="post", color=C1, linewidth=1.5)
for _, run in _p[_p.is_unknown == 1].groupby((_p.is_unknown != _p.is_unknown.shift()).cumsum()[_p.is_unknown == 1]):
    ax2.axvspan(run.week_start.min(), run.week_start.max() + pd.Timedelta(days=7), color=GRAY, alpha=0.35, linewidth=0)
_iw = _p[_p.is_imputed == 1].week_start
ax2.scatter(_iw + pd.Timedelta(days=3), np.full(len(_iw), 1.03), marker="v", s=18, color=C2, zorder=3, label="week with a rule-filled open/close date")
ax2.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=8, frameon=False)
ax2.set_ylim(0, 1.08); ax2.set_ylabel("in_term_share (school days / 5)", color=INK2)
ax2.set_title("Weekly in_term_share (Monday week_start)", loc="left", fontsize=12, color=INK)
ax2.xaxis.set_major_locator(mdates.YearLocator()); ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
for a in (ax1, ax2):
    for s in ["top", "right"]: a.spines[s].set_visible(False)
    a.tick_params(colors=INK2, labelsize=9)
    a.grid(axis="x", color="#e6e6e6", linewidth=0.8); a.set_axisbelow(True)
plt.tight_layout(); plt.show()
