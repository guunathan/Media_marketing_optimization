from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from mmo.models.data import ModelData, adstock

log = logging.getLogger("mmo.models")

LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
HALVES = [0.1, 0.25, 0.5, 1.0, 2.0]
ALPHAS = [0.01, 0.1, 1.0, 3.0, 10.0]


class SeasonalNaive:
    name, has_roi = "seasonal_naive", False

    def __init__(self, d: ModelData, feats):
        self.d = d
        self.feats = feats

    def tune(self, tr, va):
        return self

    def fit(self, rows):
        return self

    def predict(self, rows):
        return self.d.y[self.d.naive_index(rows)]

    def roi(self, rows):
        return None, None


class RidgeLogMMM:
    name, has_roi = "ridge_log_mmm", True

    def __init__(self, d: ModelData, feats, lambdas=LAMBDAS, halves=HALVES, alphas=ALPHAS):
        self.d = d
        self.other = [c for c in feats if c not in d.media]
        self.Xo = d.other_block(self.other)
        self.mp = {m: (0.3, 0.5) for m in d.media}
        self.alpha = 1.0
        self.lambdas, self.halves, self.alphas = lambdas, halves, alphas

    def _fit(self, Xm, rows, alpha):
        X = np.column_stack([np.ones(rows.sum()), Xm[rows], self.Xo[rows]])
        p = X.shape[1]
        A = np.vstack([X, np.sqrt(alpha) * np.eye(p)[1:]])
        b = np.concatenate([self.d.y[rows], np.zeros(p - 1)])
        lo = np.r_[-np.inf, np.zeros(Xm.shape[1]), np.full(self.Xo.shape[1], -np.inf)]
        return lsq_linear(A, b, bounds=(lo, np.full(p, np.inf)), lsmr_tol="auto").x

    def _pred(self, beta, Xm):
        return np.column_stack([np.ones(self.d.n), Xm, self.Xo]) @ beta

    def _score(self, mp, alpha, tr, va):
        Xm = self.d.media_block(mp)
        b = self._fit(Xm, tr, alpha)
        return float(np.sqrt(np.mean((self._pred(b, Xm)[va] - self.d.y[va]) ** 2)))

    def tune(self, tr, va):
        cache = {}

        def score(mp, alpha):
            key = (tuple(mp[m] for m in self.d.media), alpha)
            if key not in cache:
                cache[key] = self._score(mp, alpha, tr, va)
            return cache[key]

        for _ in range(2):
            self.alpha = min(self.alphas, key=lambda a: score(self.mp, a))
            for m in self.d.media:
                self.mp[m] = min(
                    ((lam, h) for lam in self.lambdas for h in self.halves),
                    key=lambda lh, m=m: score({**self.mp, m: lh}, self.alpha),
                )
        return self.fit(tr)

    def fit(self, rows):
        self.Xm = self.d.media_block(self.mp)
        self.beta = self._fit(self.Xm, rows, self.alpha)
        self.fit_rows = rows
        return self

    def predict(self, rows):
        return self._pred(self.beta, self.Xm)[rows]

    def pred_cf(self, zero):
        Xm = self.Xm if zero is None else self.d.media_block(self.mp, zero=zero)
        return self._pred(self.beta, Xm)

    def roi(self, rows):
        contrib = self.d.logy_contrib(self.pred_cf, rows)
        return self.d.roi_from_contrib(contrib, rows), contrib

    def info(self):
        return {"alpha": self.alpha, "adstock_half": {m: list(v) for m, v in self.mp.items()}}


class SarimaxMMM:
    name, has_roi = "sarimax", True

    def __init__(self, d: ModelData, feats, media_params):
        self.d = d
        self.other = [c for c in feats if c not in d.media]
        self.mp = media_params
        self.orders = [(1, 0, 0), (1, 0, 1), (2, 0, 0)]

    def _exog(self, zero=None):
        return np.column_stack([self.d.media_block(self.mp, zero=zero), self.d.other_block(self.other)])

    def _fit(self, rows, order):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        X = self._exog()
        self.ymean = float(self.d.y[rows].mean())
        m = SARIMAX(self.d.y[rows] - self.ymean, exog=X[rows], order=order, trend="c")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return m.fit(disp=False, maxiter=500)

    def tune(self, tr, va):
        scores = {}
        for od in self.orders:
            try:
                r = self._fit(tr, od)
                p = np.asarray(r.forecast(steps=int(va.sum()), exog=self._exog()[va])) + self.ymean
                scores[od] = float(np.sqrt(np.mean((np.asarray(p) - self.d.y[va]) ** 2)))
            except Exception as e:
                log.info("sarimax %s failed: %s: %s", od, type(e).__name__, str(e)[:150])
        if not scores:
            raise RuntimeError("SARIMAX failed for every order")
        self.order = min(scores, key=scores.get)
        return self.fit(tr)

    def fit(self, rows):
        self.res = self._fit(rows, self.order)
        self.fit_rows = rows
        self.fit_end = int(self.d.idx[rows].max())
        return self

    def predict(self, rows):
        X = self._exog()
        start = int(self.d.idx[rows].min())
        res = self.res
        if start > self.fit_end + 1:
            gap = np.arange(self.fit_end + 1, start)
            res = res.append(self.d.y[gap] - self.ymean, exog=X[gap], refit=False)
        p = res.forecast(steps=int(rows.sum()), exog=X[rows])
        return np.asarray(p, dtype=float) + self.ymean

    def roi(self, rows):
        d = self.d
        k = len(d.media)
        params = pd.Series(np.asarray(self.res.params), index=self.res.model.param_names)
        bm = np.array([params[f"x{j + 1}"] for j in range(k)])
        Xm = d.media_block(self.mp)
        contrib = {}
        for j, ch in enumerate(d.chan):
            Xz = d.media_block(self.mp, zero=j)
            diff = (Xm[:, j] - Xz[:, j]) * bm[j]
            contrib[ch] = float((d.y_thb - np.exp(d.y - diff))[rows].sum())
        self.media_coef = dict(zip(d.chan, bm.round(4).tolist(), strict=True))
        return d.roi_from_contrib(contrib, rows), contrib

    def info(self):
        return {"order": self.order, "media_coef": getattr(self, "media_coef", None)}


class HGBMMM:
    name, has_roi = "hgb_mmm", True

    def __init__(self, d: ModelData, feats, media_params, seed=42):
        self.d = d
        self.seed = seed
        self.other = [c for c in feats if c not in d.media]
        self.mp = media_params
        self.grid = [
            dict(max_depth=dp, learning_rate=lr, max_iter=it, min_samples_leaf=msl)
            for dp in (2, 3)
            for lr in (0.03, 0.1)
            for it in (200, 500)
            for msl in (10, 20)
        ]

    def _X(self, zero=None):
        A = []
        for j, m in enumerate(self.d.media):
            x = self.d.df[m].values.astype(float)
            if zero is not None and j == zero:
                x = np.zeros_like(x)
            A.append(adstock(x, self.mp[m][0]))
        return np.column_stack(A + [self.d.df[self.other].values.astype(float)])

    def _fit(self, rows, hp):
        from sklearn.ensemble import HistGradientBoostingRegressor

        d = self.d
        t = d.df["t"].values if "t" in d.df.columns else d.idx / d.idx[rows].max()
        self.tcoef = np.polyfit(t[rows], d.y[rows], 1)
        self.trend = np.polyval(self.tcoef, t)
        mono = [1] * len(d.media) + [0] * len(self.other)
        m = HistGradientBoostingRegressor(random_state=self.seed, monotonic_cst=mono, l2_regularization=1.0, **hp)
        X = self._X()
        m.fit(X[rows], d.y[rows] - self.trend[rows])
        return m

    def tune(self, tr, va):
        X = self._X()
        scores = []
        for hp in self.grid:
            m = self._fit(tr, hp)
            p = self.trend[va] + m.predict(X[va])
            scores.append(float(np.sqrt(np.mean((p - self.d.y[va]) ** 2))))
        self.hp = self.grid[int(np.argmin(scores))]
        return self.fit(tr)

    def fit(self, rows):
        self.model = self._fit(rows, self.hp)
        return self

    def pred_cf(self, zero):
        return self.trend + self.model.predict(self._X(zero))

    def predict(self, rows):
        return self.pred_cf(None)[rows]

    def roi(self, rows):
        contrib = self.d.logy_contrib(self.pred_cf, rows)
        return self.d.roi_from_contrib(contrib, rows), contrib

    def info(self):
        return self.hp


class ProphetMMM:
    name, has_roi = "prophet", True

    def __init__(self, d: ModelData, feats, media_params):
        self.d = d
        self.other = [c for c in feats if c not in d.media and c != "t"]
        self.mp = media_params

    def _frame(self, zero=None):
        d = self.d
        Xm = d.media_block(self.mp, zero=zero)
        f = pd.DataFrame({"ds": d.df.index, "y": d.y_thb})
        for j, ch in enumerate(d.chan):
            f[f"m_{ch}"] = Xm[:, j]
        for c in self.other:
            f[c] = d.df[c].values
        return f

    def tune(self, tr, va):
        scores = {}
        for cps in (0.01, 0.05, 0.2):
            self.cps = cps
            self.fit(tr)
            scores[cps] = float(np.sqrt(np.mean((self.predict(va) - self.d.y[va]) ** 2)))
        self.cps = min(scores, key=scores.get)
        return self.fit(tr)

    def fit(self, rows):
        from prophet import Prophet

        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
        m = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=self.cps,
        )
        for ch in self.d.chan:
            m.add_regressor(f"m_{ch}", mode="multiplicative", prior_scale=1.0, standardize=False)
        for c in self.other:
            m.add_regressor(c, mode="multiplicative", prior_scale=0.5)
        m.fit(self._frame()[rows])
        self.m = m
        return self

    def pred_cf(self, zero):
        yhat = self.m.predict(self._frame(zero).drop(columns="y"))["yhat"].values
        return np.log(np.maximum(yhat, 1e-9))

    def predict(self, rows):
        return self.pred_cf(None)[rows]

    def roi(self, rows):
        contrib = self.d.logy_contrib(self.pred_cf, rows)
        return self.d.roi_from_contrib(contrib, rows), contrib

    def info(self):
        return {"changepoint_prior_scale": self.cps}


_CHRONOS = {}


def chronos_pipeline(model_name="amazon/chronos-2"):
    if model_name not in _CHRONOS:
        import torch
        from chronos import BaseChronosPipeline

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _CHRONOS[model_name] = BaseChronosPipeline.from_pretrained(model_name, device_map=dev)
        log.info("loaded %s on %s", model_name, dev)
    return _CHRONOS[model_name]


class Chronos2:
    has_roi = False

    def __init__(self, d: ModelData, feats, media_params=None, with_cov=False, model_name="amazon/chronos-2"):
        self.d = d
        self.with_cov = with_cov
        self.name = "chronos2_cov" if with_cov else "chronos2"
        self.has_roi = with_cov
        self.feats = list(feats) if with_cov else []
        self.mp = media_params
        self.model_name = model_name
        self._cache = {}

    def tune(self, tr, va):
        return self

    def fit(self, rows):
        return self

    def _cov(self, zero=None):
        d = self.d
        if not self.with_cov:
            return pd.DataFrame(index=d.df.index)
        c = d.df[[x for x in self.feats if x not in d.media]].copy()
        if self.mp:
            Xm = d.media_block(self.mp, zero=zero)
            for j, m in enumerate(d.media):
                c[m] = Xm[:, j]
        else:
            for j, m in enumerate(d.media):
                c[m] = 0.0 if zero == j else d.df[m].values
        return c

    def _forecast(self, rows, zero=None):
        d = self.d
        key = (int(d.idx[rows].min()), int(rows.sum()), zero)
        if key in self._cache:
            return self._cache[key]
        start = int(d.idx[rows].min())
        h = int(rows.sum())
        cov = self._cov(zero)
        ctx = pd.DataFrame({"item_id": "y", "timestamp": d.df.index[:start], "target": d.y[:start]})
        ctx = pd.concat([ctx, cov.iloc[:start].reset_index(drop=True)], axis=1)
        kw = dict(
            id_column="item_id",
            timestamp_column="timestamp",
            target="target",
            prediction_length=h,
            quantile_levels=[0.1, 0.5, 0.9],
        )
        if self.with_cov:
            fut = pd.concat(
                [
                    pd.DataFrame({"item_id": "y", "timestamp": d.df.index[start : start + h]}),
                    cov.iloc[start : start + h].reset_index(drop=True),
                ],
                axis=1,
            )
            kw["future_df"] = fut
        out = chronos_pipeline(self.model_name).predict_df(ctx, **kw)
        col = "predictions" if "predictions" in out.columns else "0.5"
        p = out[col].values.astype(float)[:h]
        self._cache[key] = p
        return p

    def predict(self, rows):
        return self._forecast(rows)

    def roi(self, rows):
        if not self.with_cov:
            return None, None
        full = np.exp(self._forecast(rows))
        contrib = {ch: float((full - np.exp(self._forecast(rows, zero=j))).sum()) for j, ch in enumerate(self.d.chan)}
        return self.d.roi_from_contrib(contrib, rows), contrib
