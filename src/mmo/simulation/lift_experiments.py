from __future__ import annotations

import datetime
import warnings

import numpy as np
import pandas as pd
from pysimmmulator.transforms import geometric_adstock, weibull_adstock

LX_CHANNELS = ["Facebook", "Instagram", "TikTok", "YouTube", "Google_Search"]

LX_ROTATION = [
    ("geo_holdout", "Facebook"),
    ("conversion_lift", "Instagram"),
    ("geo_holdout", "TikTok"),
    ("conversion_lift", "YouTube"),
    ("geo_holdout", "Google_Search"),
    ("conversion_lift", "Facebook"),
    ("geo_holdout", "Instagram"),
    ("conversion_lift", "TikTok"),
    ("geo_holdout", "YouTube"),
]

LX_FIRST_PRE_START = "2015-01-05"

LX_CL_DAILY_SIGMA = 0.03

LX_BOOT = 2000

LX_RNG_SEED = 20261212

LX_REVENUE_BASE = "auto"


def _lx_adstock(vec, cfg):
    if cfg["type"] == "geometric":
        _p = dict(cfg["params"])
        _p["lambda_"] = _p.pop("lambda", _p.get("lambda_"))
        return geometric_adstock(vec, lambda_=_p["lambda_"]).to_numpy(dtype=float)
    if cfg["type"] == "weibull":
        return weibull_adstock(vec, **cfg["params"]).to_numpy(dtype=float)
    return vec.to_numpy(dtype=float)


def _lx_saturate(x, cfg, ref):
    _t, _p = (cfg["type"], cfg["params"])
    if _t == "scurve":
        _k = np.quantile(np.linspace(min(ref), max(ref), num=100), _p["gamma"])
    elif _t == "hill":
        _k = _p["gamma"] * np.max(ref) if _p["gamma"] <= 1.0 else _p["gamma"]
    else:
        return x
    _a = _p["alpha"]
    with np.errstate(divide="ignore", invalid="ignore"):
        _y = np.where(x > 0, x**_a / (x**_a + _k**_a) * x, 0.0)
    return _y


def _lx_add(ts, n):
    return pd.Timestamp(ts.to_pydatetime() + datetime.timedelta(days=int(n)))


def build(ns: dict) -> dict:
    CONFIG = ns["CONFIG"]
    SEED = ns["SEED"]
    province_population_df = ns.get("province_population_df")
    result = ns.get("result")
    LX_REVENUE_BASE_USED = ns.get("LX_REVENUE_BASE_USED")
    _lx_rng = ns.get("_lx_rng")
    experiment_assignment_df = ns.get("experiment_assignment_df")
    experiment_design_df = ns.get("experiment_design_df")
    experiment_results_df = ns.get("experiment_results_df")
    experiment_unit_daily_df = ns.get("experiment_unit_daily_df")
    LX_PRE_DAYS, LX_TEST_DAYS, LX_COOLDOWN_DAYS = (28, 28, 7)
    LX_CL_BUCKETS, LX_CL_HOLDOUT = (100, 0.1)
    LX_GEO_UNIT_SIGMA, LX_GEO_DAILY_SIGMA = (0.2, 0.1)

    def _lx_capture(seed):
        _sim = ns["Simulate"](random_seed=seed)
        _keep = {}
        _oc, _oroi = (_sim.calculate_conversions, _sim.calculate_channel_roi)

        def _wc(mmm_df):
            _out = _oc(mmm_df=mmm_df)
            _keep["conv"] = _out.copy()
            return _out

        def _wr(mmm_df):
            _keep["mmm"] = mmm_df.copy()
            return _oroi(mmm_df=mmm_df)

        _sim.calculate_conversions, _sim.calculate_channel_roi = (_wc, _wr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _res = _sim.run_with_config(config=ns["CONFIG"])
        return (_res, _keep["conv"].reset_index(drop=True), _keep["mmm"].reset_index(drop=True))

    _lx_res, _lx_int, _lx_mmm = _lx_capture(SEED)
    _lx_int["date"] = pd.to_datetime(_lx_int["date"])
    _lx_mmm["date"] = pd.to_datetime(_lx_mmm["date"])
    _lx_ref = result.df.reset_index() if result.df.index.name in ("date", "week_start") else result.df.copy()
    _lx_same = all(
        np.allclose(
            _lx_mmm[f"{c}_spend"].to_numpy(dtype=float), _lx_ref[f"{c}_spend"].to_numpy(dtype=float), equal_nan=True
        )
        for c in LX_CHANNELS
    )
    _LX_REV = float(CONFIG["basic_params"]["revenue_per_conv"])
    _lx_imp = set(CONFIG["basic_params"]["channels_impressions"])
    _lx_valid = _lx_mmm[[f"{c}_spend" for c in LX_CHANNELS]].notna().all(axis=1) & (_lx_mmm["total_revenue"] > 0)
    _lx_last_valid = _lx_mmm.loc[_lx_valid, "date"].max()
    _lx_curve = {}
    for _c in LX_CHANNELS:
        _m = "impressions" if _c in _lx_imp else "clicks"
        _ad = CONFIG["adstock_params"]["adstock"][_c]
        _sat = CONFIG["adstock_params"]["saturation"][_c]
        _media = _lx_int[f"{_c}_{_m}"].astype(float)
        _ref = _lx_int[f"{_c}_{_m}_adstocked"]
        _conv = _lx_saturate(_lx_adstock(_media, _ad), _sat, _ref) * _lx_int[f"{_c}_cvr"].to_numpy(dtype=float)
        _ok = np.isfinite(_lx_int[f"{_c}_conversions"].to_numpy(dtype=float))
        _lx_curve[_c] = dict(
            metric=_m,
            adstock=_ad,
            sat=_sat,
            media=_media,
            ref=_ref,
            replicate_ok=bool(
                np.allclose(_conv[_ok], _lx_int[f"{_c}_conversions"].to_numpy(dtype=float)[_ok], rtol=1e-06)
            ),
        )

    def _lx_counterfactual(channel, off_mask):
        _cv = _lx_curve[channel]
        _media = _cv["media"].where(~off_mask, 0.0)
        return _lx_saturate(_lx_adstock(_media, _cv["adstock"]), _cv["sat"], _cv["ref"]) * _lx_int[
            f"{channel}_cvr"
        ].to_numpy(dtype=float)

    _lx_rng = np.random.default_rng(LX_RNG_SEED)
    if "province_population_df" in ns and {"is_national", "year", "share_of_national"}.issubset(
        province_population_df.columns
    ):
        _pp = province_population_df[province_population_df["is_national"] == 0]
        _pp = _pp[_pp["year"] == _pp["year"].max()]
        _lx_geo_units = pd.DataFrame(
            {
                "unit_id": _pp["province_code"].astype(str).to_numpy(),
                "unit_name": _pp["province_name_short_th"].astype(str).to_numpy(),
                "unit_weight": (_pp["share_of_national"] / _pp["share_of_national"].sum()).to_numpy(dtype=float),
            }
        )
        LX_GEO_SOURCE = f"DOPA_{int(_pp['year'].max())}"
    else:
        _w = _lx_rng.lognormal(0.0, 0.8, 77)
        _lx_geo_units = pd.DataFrame(
            {
                "unit_id": [f"G{i:02d}" for i in range(1, 78)],
                "unit_name": [f"geo_{i:02d}" for i in range(1, 78)],
                "unit_weight": _w / _w.sum(),
            }
        )
        LX_GEO_SOURCE = "SYNTHETIC_LOGNORMAL"
    _lx_cl_units = pd.DataFrame(
        {
            "unit_id": [f"B{i:03d}" for i in range(1, LX_CL_BUCKETS + 1)],
            "unit_name": [f"user_bucket_{i:03d}" for i in range(1, LX_CL_BUCKETS + 1)],
            "unit_weight": np.full(LX_CL_BUCKETS, 1.0 / LX_CL_BUCKETS),
        }
    )

    def _lx_assign(test_type):
        if test_type == "geo_holdout":
            _u = _lx_geo_units.sort_values("unit_weight", ascending=False).reset_index(drop=True).copy()
            _treat = np.zeros(len(_u), dtype=bool)
            for _i in range(0, len(_u) - 1, 2):
                _treat[_i + int(_lx_rng.integers(2))] = True
            if len(_u) % 2 == 1:
                _treat[-1] = bool(_lx_rng.integers(2))
            _sig_u = LX_GEO_UNIT_SIGMA
        else:
            _u = _lx_cl_units.copy()
            _treat = np.ones(len(_u), dtype=bool)
            _treat[_lx_rng.choice(len(_u), int(round(LX_CL_HOLDOUT * len(_u))), replace=False)] = False
            _sig_u = 0.0
        _u["is_treatment"] = _treat.astype(int)
        _u["group"] = np.where(_treat, "treatment", "control")
        _u["unit_effect"] = np.exp(_lx_rng.normal(0.0, _sig_u, len(_u)) - _sig_u**2 / 2)
        return _u

    _lx_pre0 = pd.Timestamp(LX_FIRST_PRE_START)
    _lx_dates = _lx_mmm["date"]

    def _lx_base_revenue(base):
        _sim = _lx_mmm["total_revenue"].to_numpy(dtype=float)
        if base not in ("auto", "calibrated", "sim"):
            raise ValueError("LX_REVENUE_BASE must be 'auto', 'calibrated' or 'sim'")
        if base != "sim":
            if "y_calibrated_daily_df" in ns:
                _yc = ns["y_calibrated_daily_df"].assign(date=pd.to_datetime(ns["y_calibrated_daily_df"]["date"]))
                _v = _yc.set_index("date")["total_revenue_calibrated"].reindex(_lx_dates).to_numpy(dtype=float)
                if np.isfinite(_v[_lx_valid.to_numpy()]).all():
                    return (np.where(np.isfinite(_v), _v, _sim), "y_calibrated (plan B)")
            elif base == "calibrated":
                pass
        return (_sim, "pysimmmulator total_revenue")

    def lx_build_experiments(base=LX_REVENUE_BASE):
        nonlocal \
            _lx_rng, \
            experiment_design_df, \
            experiment_assignment_df, \
            experiment_unit_daily_df, \
            experiment_results_df, \
            LX_REVENUE_BASE_USED
        _lx_rng = np.random.default_rng(LX_RNG_SEED + 1)
        _base_rev, LX_REVENUE_BASE_USED = _lx_base_revenue(base)
        _ok = _lx_valid.to_numpy()
        _ads = sum(_lx_mmm[f"{c}_conversions"].to_numpy(dtype=float)[_ok] * _LX_REV for c in LX_CHANNELS)
        _ads_share = np.nansum(_ads) / np.nansum(_base_rev[_ok])
        _lx_design, _lx_assign_rows, _lx_daily_rows, _lx_results = ([], [], [], [])
        _k = 0
        while True:
            _pre_s = _lx_add(_lx_pre0, _k * (LX_PRE_DAYS + LX_TEST_DAYS + LX_COOLDOWN_DAYS))
            _t_s = _lx_add(_pre_s, LX_PRE_DAYS)
            _t_e = _lx_add(_t_s, LX_TEST_DAYS - 1)
            _cd_e = _lx_add(_t_e, LX_COOLDOWN_DAYS)
            if _cd_e > _lx_last_valid:
                break
            _ttype, _ch = LX_ROTATION[_k % len(LX_ROTATION)]
            _eid = f"EXP{_k + 1:03d}_{_ttype.split('_')[0].upper()}_{_ch}"
            _off = _lx_dates.between(_t_s, _t_e)
            _span = _lx_dates.between(_pre_s, _cd_e).to_numpy()
            _per = np.select([_lx_dates < _t_s, _lx_dates <= _t_e], ["pre", "test"], "cooldown")[_span]
            _fact_rev = _base_rev[_span]
            _delta_conv = (_lx_mmm[f"{_ch}_conversions"].to_numpy(dtype=float) - _lx_counterfactual(_ch, _off))[_span]
            _cf_rev = _fact_rev - _delta_conv * _LX_REV
            _spend_test = float(_lx_mmm.loc[_off, f"{_ch}_spend"].sum())
            _u = _lx_assign(_ttype)
            _w, _tr, _ue = (
                _u["unit_weight"].to_numpy(),
                _u["is_treatment"].to_numpy().astype(bool),
                _u["unit_effect"].to_numpy(),
            )
            _sig_d = LX_GEO_DAILY_SIGMA if _ttype == "geo_holdout" else LX_CL_DAILY_SIGMA
            _eps = np.exp(_lx_rng.normal(0.0, _sig_d, (len(_u), _span.sum())) - _sig_d**2 / 2)
            _nat = np.where(_tr[:, None], _fact_rev[None, :], np.where(_per == "pre", _fact_rev, _cf_rev)[None, :])
            _y = (_w * _ue)[:, None] * _nat * _eps
            _W_T, _W_C = (_w[_tr].sum(), _w[~_tr].sum())
            _spend_T = _W_T * _spend_test
            _true_inc = float((_w * _ue)[_tr].sum() * (_fact_rev - _cf_rev)[_per != "pre"].sum())
            _pre_m, _post_m = (_per == "pre", _per != "pre")
            _Ypre, _Ypost = (_y[:, _pre_m].sum(1), _y[:, _post_m].sum(1))

            def _lx_est(tpre, tpost, cpre, cpost, ttype=_ttype):
                _cf = tpre * (cpost / cpre) if ttype == "geo_holdout" else cpost * (_W_T / _W_C)  # noqa: B023
                return (tpost - _cf, _cf)

            _tau, _cf_hat = _lx_est(_Ypre[_tr].sum(), _Ypost[_tr].sum(), _Ypre[~_tr].sum(), _Ypost[~_tr].sum())
            _it, _ic = (np.flatnonzero(_tr), np.flatnonzero(~_tr))
            _bt = _lx_rng.multinomial(len(_it), np.full(len(_it), 1 / len(_it)), size=LX_BOOT)
            _bc = _lx_rng.multinomial(len(_ic), np.full(len(_ic), 1 / len(_ic)), size=LX_BOOT)
            _wt, _wc = (_w[_it], _w[_ic])
            _scale_t = _W_T / (_bt @ _wt)
            _scale_c = _W_C / (_bc @ _wc)
            _b_tau, _ = _lx_est(
                _bt @ _Ypre[_it] * _scale_t,
                _bt @ _Ypost[_it] * _scale_t,
                _bc @ _Ypre[_ic] * _scale_c,
                _bc @ _Ypost[_ic] * _scale_c,
            )
            _lo, _hi = np.percentile(_b_tau, [2.5, 97.5])
            _p = float(min(1.0, 2 * min((_b_tau <= 0).mean(), (_b_tau >= 0).mean())))
            _true_roi = float(_lx_res.channel_roi[_ch])
            _lx_design.append(
                dict(
                    experiment_id=_eid,
                    test_type=_ttype,
                    channel=_ch,
                    pre_start=_pre_s,
                    pre_end=_lx_add(_t_s, -1),
                    test_start=_t_s,
                    test_end=_t_e,
                    cooldown_end=_cd_e,
                    unit_type="province" if _ttype == "geo_holdout" else "user_bucket",
                    geo_source=LX_GEO_SOURCE if _ttype == "geo_holdout" else np.nan,
                    n_units=len(_u),
                    n_treatment=int(_tr.sum()),
                    n_control=int((~_tr).sum()),
                    treatment_weight=round(_W_T, 6),
                    control_weight=round(_W_C, 6),
                    national_spend_test=round(_spend_test, 2),
                    treatment_spend=round(_spend_T, 2),
                    holdout_spend_saved=round(_W_C * _spend_test, 2),
                )
            )
            _a = _u[["unit_id", "unit_name", "unit_weight", "unit_effect", "group", "is_treatment"]].copy()
            _a.insert(0, "experiment_id", _eid)
            _lx_assign_rows.append(_a)
            _dd = _lx_dates[_span].to_numpy()
            _lx_daily_rows.append(
                pd.DataFrame(
                    {
                        "experiment_id": _eid,
                        "unit_id": np.repeat(_u["unit_id"].to_numpy(), len(_dd)),
                        "is_treatment": np.repeat(_tr.astype(int), len(_dd)),
                        "date": np.tile(_dd, len(_u)),
                        "period": np.tile(_per, len(_u)),
                        "revenue": _y.ravel().round(2),
                        "channel_spend": (
                            np.where(_tr[:, None] | (_per[None, :] != "test"), 1.0, 0.0)
                            * _w[:, None]
                            * _lx_mmm[f"{_ch}_spend"].to_numpy(dtype=float)[_span][None, :]
                        )
                        .ravel()
                        .round(2),
                    }
                )
            )
            _lx_results.append(
                dict(
                    experiment_id=_eid,
                    test_type=_ttype,
                    channel=_ch,
                    test_start=_t_s,
                    test_end=_t_e,
                    lift_revenue=round(_tau, 2),
                    lift_ci_low=round(_lo, 2),
                    lift_ci_high=round(_hi, 2),
                    lift_pct=round(100 * _tau / _cf_hat, 3),
                    lift_conversions=round(_tau / _LX_REV, 1),
                    p_value=round(_p, 4),
                    is_significant=int(_p < 0.05),
                    treatment_spend=round(_spend_T, 2),
                    incremental_roas=round(_tau / _spend_T, 4),
                    iroas_ci_low=round(_lo / _spend_T, 4),
                    iroas_ci_high=round(_hi / _spend_T, 4),
                    true_lift_revenue=round(_true_inc, 2),
                    true_incremental_roas=round(_true_inc / _spend_T, 4),
                    true_roas_all_period=round(_true_roi + 1, 4),
                    ci_covers_truth=int(_lo <= _true_inc <= _hi),
                    is_imputed=1,
                )
            )
            _k += 1
        experiment_design_df = pd.DataFrame(_lx_design)
        experiment_assignment_df = pd.concat(_lx_assign_rows, ignore_index=True)
        experiment_unit_daily_df = pd.concat(_lx_daily_rows, ignore_index=True)
        experiment_unit_daily_df["date"] = pd.to_datetime(experiment_unit_daily_df["date"])
        experiment_results_df = pd.DataFrame(_lx_results)
        ns.update(
            {
                "_lx_rng": _lx_rng,
                "experiment_design_df": experiment_design_df,
                "experiment_assignment_df": experiment_assignment_df,
                "experiment_unit_daily_df": experiment_unit_daily_df,
                "experiment_results_df": experiment_results_df,
                "LX_REVENUE_BASE_USED": LX_REVENUE_BASE_USED,
            }
        )
        return experiment_results_df

    lx_build_experiments(LX_REVENUE_BASE)
    experiment_results_df.head()
    return {
        "LX_CHANNELS": LX_CHANNELS,
        "LX_ROTATION": LX_ROTATION,
        "LX_FIRST_PRE_START": LX_FIRST_PRE_START,
        "LX_CL_DAILY_SIGMA": LX_CL_DAILY_SIGMA,
        "LX_BOOT": LX_BOOT,
        "LX_RNG_SEED": LX_RNG_SEED,
        "LX_REVENUE_BASE": LX_REVENUE_BASE,
        "LX_PRE_DAYS": LX_PRE_DAYS,
        "LX_TEST_DAYS": LX_TEST_DAYS,
        "LX_COOLDOWN_DAYS": LX_COOLDOWN_DAYS,
        "LX_CL_BUCKETS": LX_CL_BUCKETS,
        "LX_CL_HOLDOUT": LX_CL_HOLDOUT,
        "LX_GEO_UNIT_SIGMA": LX_GEO_UNIT_SIGMA,
        "LX_GEO_DAILY_SIGMA": LX_GEO_DAILY_SIGMA,
        "LX_GEO_SOURCE": LX_GEO_SOURCE,
        "lx_build_experiments": lx_build_experiments,
        "LX_REVENUE_BASE_USED": LX_REVENUE_BASE_USED,
        "experiment_assignment_df": experiment_assignment_df,
        "experiment_design_df": experiment_design_df,
        "experiment_results_df": experiment_results_df,
        "experiment_unit_daily_df": experiment_unit_daily_df,
    }
