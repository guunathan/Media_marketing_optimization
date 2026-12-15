from __future__ import annotations

import numpy as np
import pandas as pd

OM_POST_RULES = {
    "facebook": {"weekdays": [0, 2, 4], "start_year": 2015},
    "instagram": {"weekdays": [1, 3, 5], "start_year": 2015},
    "tiktok": {"weekdays": [0, 1, 2, 3, 4, 5, 6], "start_year": 2019},
    "youtube": {"weekdays": [5], "start_year": 2015},
}

OM_EMAIL_WEEKDAYS = [3]

OM_LINE_DAYS_OF_MONTH = [1, 15]

OM_MEGA_MONTHS = [9, 10, 11, 12]


def build(ns: dict) -> dict:
    OM_START, OM_END = ("2015-01-01", "2025-12-31")
    owned_media_rule_df = pd.DataFrame(
        [
            (
                "organic_post_" + k,
                "weekdays " + ",".join(map(str, v["weekdays"])) + f" (0=Mon) from {v['start_year']}",
                "assumption",
            )
            for k, v in OM_POST_RULES.items()
        ]
        + [
            ("email_send", "every Thursday + day before 9.9/10.10/11.11/12.12", "assumption"),
            ("line_oa_broadcast", "day 1 and 15 of month + 9.9/10.10/11.11/12.12", "assumption"),
            ("sms_push", "9.9/10.10/11.11/12.12 only", "assumption"),
        ],
        columns=["feature", "rule", "status"],
    )
    _om = pd.DataFrame({"date": pd.date_range(OM_START, OM_END, freq="D")})
    _omwd, _omy = (_om["date"].dt.day_of_week, _om["date"].dt.year)
    _omm, _omd = (_om["date"].dt.month, _om["date"].dt.day)
    _om_mega = _omm.isin(OM_MEGA_MONTHS) & (_omd == _omm)
    _om_mega_eve = _om_mega.shift(-1, fill_value=False)
    for _ch, _r in OM_POST_RULES.items():
        _om["organic_post_" + _ch] = (_omwd.isin(_r["weekdays"]) & (_omy >= _r["start_year"])).astype(int)
    _post_cols = ["organic_post_" + c for c in OM_POST_RULES]
    _om["n_organic_posts"] = _om[_post_cols].sum(axis=1)
    _om["email_send_flag"] = (_omwd.isin(OM_EMAIL_WEEKDAYS) | _om_mega_eve).astype(int)
    _om["line_oa_broadcast_flag"] = (_omd.isin(OM_LINE_DAYS_OF_MONTH) | _om_mega).astype(int)
    _om["sms_push_flag"] = _om_mega.astype(int)
    _om["is_mega_double_date"] = _om_mega.astype(int)
    _om["n_owned_touchpoints"] = _om[
        ["n_organic_posts", "email_send_flag", "line_oa_broadcast_flag", "sms_push_flag"]
    ].sum(axis=1)
    for _c in [
        "followers",
        "organic_reach",
        "email_opens",
        "email_clicks",
        "seo_direct_sessions",
        "influencer_posts",
        "pr_mentions",
        "social_mentions",
        "review_count",
    ]:
        _om[_c] = np.nan
    _om["not_covered_note"] = "RULE_ONLY_NO_OUTCOME (user choice); performance needs a real account"
    _om["is_imputed"] = 1
    owned_media_calendar_daily_df = _om
    return {
        "OM_POST_RULES": OM_POST_RULES,
        "OM_EMAIL_WEEKDAYS": OM_EMAIL_WEEKDAYS,
        "OM_LINE_DAYS_OF_MONTH": OM_LINE_DAYS_OF_MONTH,
        "OM_MEGA_MONTHS": OM_MEGA_MONTHS,
        "OM_START": OM_START,
        "OM_END": OM_END,
        "owned_media_rule_df": owned_media_rule_df,
        "owned_media_calendar_daily_df": owned_media_calendar_daily_df,
    }
