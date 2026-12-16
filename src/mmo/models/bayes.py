from __future__ import annotations

import contextlib
import logging

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from mmo.models.data import ModelData, adstock

log = logging.getLogger("mmo.models")

NLS_PENALTIES = [0.0, 0.3, 1.0, 3.0]
DEFAULT_SAMPLER = {"draws": 500, "tune": 700, "chains": 2, "target_accept": 0.9}


def ess_min(idata):
    try:
        import arviz as az

        post = idata.posterior
        post = post.to_dataset() if hasattr(post, "to_dataset") else post
        keep = [
            v
            for v in post.data_vars
            if int(np.prod([post[v].sizes[d] for d in post[v].dims if d not in ("chain", "draw")] or [1])) <= 100
            and not any(t in v for t in ("contribution", "lift_measurements", "mu"))
        ]
        e = az.ess(post[keep], method="bulk")
        return float(min(float(e[v].min()) for v in e.data_vars))
    except Exception:
        return np.nan


def diagnostics(idata):
    rh, dv = np.nan, -1
    with contextlib.suppress(Exception):
        dv = int(np.asarray(idata.sample_stats["diverging"]).sum())
    try:
        post = idata.posterior
        vals = []
        for v in post.data_vars:
            x = np.asarray(post[v])
            if x.ndim < 2 or x.shape[0] < 2:
                continue
            x = x.reshape(x.shape[0], x.shape[1], -1)
            n = x.shape[1]
            m = x.mean(axis=1)
            w = x.var(axis=1, ddof=1).mean(axis=0)
            b = n * m.var(axis=0, ddof=1)
            ok = w > 0
            vals.append(np.sqrt(((n - 1) / n * w[ok] + b[ok] / n) / w[ok]))
        if vals:
            rh = float(np.max(np.concatenate(vals)))
    except Exception:
        pass
    return rh, dv


class HybridNLSMMM:
    name, has_roi = "hybrid_nls_mmm", True

    def __init__(self, d: ModelData, feats, use_lift=False, penalties=NLS_PENALTIES):
        self.d = d
        self.use_lift = use_lift
        if use_lift:
            self.name = self.name.replace("_mmm", "_lift")
        self.other = [c for c in feats if c not in d.media]
        self.Xo = d.other_block(self.other)
        self.pen = 1.0
        self.penalties = penalties
        self.nm, self.no = len(d.media), self.Xo.shape[1]
        self.X_raw = d.df[d.media].values.astype(float)

    def _unpack(self, th):
        k = 0
        c0 = th[k]
        k += 1
        g = th[k : k + self.no]
        k += self.no
        B = th[k : k + self.nm]
        k += self.nm
        lam = th[k : k + self.nm]
        k += self.nm
        half = th[k : k + self.nm]
        return c0, g, B, lam, half

    def _media(self, lam, half, zero=None):
        cols = []
        for j in range(self.nm):
            x = self.X_raw[:, j] if zero is None or j != zero else np.zeros(self.d.n)
            a = adstock(x, lam[j])
            cols.append(a / (a + half[j]))
        return np.column_stack(cols)

    def _mu(self, th, zero=None):
        c0, g, B, lam, half = self._unpack(th)
        base = np.exp(c0 + self.Xo @ g)
        return base + self._media(lam, half, zero) @ B, base

    def _lift_pred(self, th, exps):
        _, _, B, lam, half = self._unpack(th)
        A = {j: adstock(self.X_raw[:, j], lam[j]) for j in {e["j"] for e in exps}}
        out = []
        for e in exps:
            j, W = e["j"], e["W"]
            a = A[j]
            prev = a[W[0] - 1] if W[0] > 0 else 0.0
            ac = prev * lam[j] ** np.arange(1, len(W) + 1)
            out.append(B[j] * (a[W] / (a[W] + half[j]) - ac / (ac + half[j])).sum() * self.scale / e["spend_thb"])
        return np.array(out)

    def _fit(self, rows, pen, s_hat=None):
        d = self.d
        self.scale = float(np.exp(d.y[rows].mean()))
        ylog = d.y - np.log(self.scale)
        exps = d.lift_tests(rows) if self.use_lift else []
        if exps and s_hat is None:
            th_u = self._fit_core(rows, pen, ylog, [], None)
            s_hat = float(np.std(np.log(np.maximum(self._mu(th_u)[0][rows], 1e-9)) - ylog[rows]))
        return self._fit_core(rows, pen, ylog, exps, s_hat)

    def _fit_core(self, rows, pen, ylog, exps, s_hat):
        X1 = np.column_stack([np.ones(rows.sum()), self.Xo[rows]])
        g0 = np.linalg.lstsq(X1, ylog[rows], rcond=None)[0]
        nm, no = self.nm, self.no
        lo = np.r_[-np.inf, np.full(no, -np.inf), np.zeros(nm), np.zeros(nm), np.full(nm, 0.03)]
        hi = np.r_[np.inf, np.full(no, np.inf), np.full(nm, np.inf), np.full(nm, 0.9), np.full(nm, 5.0)]
        obs = np.array([e["iroas"] for e in exps]) if exps else None
        se = np.array([e["se"] for e in exps]) if exps else None

        def resid(th):
            mu, _ = self._mu(th)
            r = np.log(np.maximum(mu[rows], 1e-9)) - ylog[rows]
            if exps:
                r = np.r_[r, (self._lift_pred(th, exps) - obs) / se * s_hat]
            return np.r_[r, np.sqrt(pen) * th[1 : 1 + no]] if pen > 0 else r

        best = None
        for share, lam0, h0 in [(0.15, 0.3, 0.5), (0.05, 0.1, 1.0), (0.3, 0.5, 0.25)]:
            th0 = np.r_[
                g0[0] + np.log(1 - share), g0[1:], np.full(nm, 2 * share / nm), np.full(nm, lam0), np.full(nm, h0)
            ]
            th0 = np.clip(th0, lo + 1e-9, hi - 1e-9)
            sol = least_squares(resid, th0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=400)
            if best is None or sol.cost < best.cost:
                best = sol
        return best.x

    def _pred(self, th, zero=None):
        mu, _ = self._mu(th, zero)
        return np.log(np.maximum(mu, 1e-12)) + np.log(self.scale)

    def tune(self, tr, va):
        scores = {}
        for pen in self.penalties:
            th = self._fit(tr, pen)
            scores[pen] = float(np.sqrt(np.mean((self._pred(th)[va] - self.d.y[va]) ** 2)))
        self.pen = min(scores, key=scores.get)
        self.tune_scores = scores
        return self.fit(tr)

    def fit(self, rows):
        self.th = self._fit(rows, self.pen)
        return self

    def predict(self, rows):
        return self._pred(self.th)[rows]

    def roi(self, rows):
        _, _, B, lam, half = self._unpack(self.th)
        M = self._media(lam, half)
        contrib = {ch: float((M[rows, j] * B[j]).sum() * self.scale) for j, ch in enumerate(self.d.chan)}
        return self.d.roi_from_contrib(contrib, rows), contrib

    def info(self):
        _, _, B, lam, half = self._unpack(self.th)
        ex = self.d.lift_tests(self.d.tr) if self.use_lift else []
        lift_fit = {}
        if ex:
            pr = self._lift_pred(self.th, ex)
            z = (pr - np.array([e["iroas"] for e in ex])) / np.array([e["se"] for e in ex])
            lift_fit = {"n_lift": len(ex), "lift_z_mean_abs": round(float(np.mean(np.abs(z))), 2)}
        chan = self.d.chan
        return {
            "penalty": self.pen,
            **lift_fit,
            "adstock": dict(zip(chan, np.round(lam, 3).tolist(), strict=True)),
            "half": dict(zip(chan, np.round(half, 3).tolist(), strict=True)),
        }


class BayesHybridMMM(HybridNLSMMM):
    name, has_roi = "bayes_hybrid_mmm", True
    L = 13

    def __init__(self, d: ModelData, feats, use_lift=False, sampler=None, seed=42, max_draws_used=300):
        super().__init__(d, feats, use_lift)
        self.sampler = dict(sampler or DEFAULT_SAMPLER)
        self.seed = seed
        self.max_draws_used = max_draws_used

    def tune(self, tr, va):
        return self.fit(tr)

    def _lagged(self):
        X, n = self.X_raw, self.d.n
        Lg = np.zeros((n, self.nm, self.L))
        for lag in range(self.L):
            Lg[lag:, :, lag] = X[: n - lag]
        return Lg

    def _lift_terms(self, exps, w, half, B, pt):
        Lfull = self._lagged()
        K = max(len(e["W"]) for e in exps)
        LE = np.zeros((len(exps), K, self.L))
        LC = np.zeros_like(LE)
        MK = np.zeros((len(exps), K))
        for i, e in enumerate(exps):
            j, W = e["j"], e["W"]
            for k, t in enumerate(W):
                LE[i, k] = Lfull[t, j]
                lag_t = t - np.arange(self.L)
                LC[i, k] = np.where(np.isin(lag_t, W), 0.0, Lfull[t, j])
                MK[i, k] = 1.0
        ce = np.array([e["j"] for e in exps])
        wE = w[ce]
        aE = (pt.as_tensor_variable(LE) * wE[:, None, :]).sum(axis=2)
        aC = (pt.as_tensor_variable(LC) * wE[:, None, :]).sum(axis=2)
        hE = half[ce][:, None]
        diff = (aE / (aE + hE) - aC / (aC + hE)) * MK
        return B[ce] * diff.sum(axis=1) * self.scale / np.array([e["spend_thb"] for e in exps])

    def fit(self, rows):
        import pymc as pm
        import pytensor.tensor as pt

        d = self.d
        self.scale = float(np.exp(d.y[rows].mean()))
        ylog = d.y[rows] - np.log(self.scale)
        Lg = self._lagged()[rows]
        sd_g = np.array([2.0 if c == "t" else 0.5 if c.startswith("fourier_") else 0.2 for c in self.other])
        with pm.Model():
            c0 = pm.Normal("c0", 0.0, 1.0)
            g = pm.Normal("g", 0.0, sd_g, shape=self.no) if self.no else pt.zeros(0)
            B = pm.HalfNormal("B", 0.2, shape=self.nm)
            lam = pm.Beta("lam", 2.0, 3.0, shape=self.nm)
            half = pm.Gamma("half", 2.0, 4.0, shape=self.nm)
            sigma = pm.HalfNormal("sigma", 0.2)
            w = lam[:, None] ** np.arange(self.L)[None, :]
            w = w / w.sum(axis=1, keepdims=True)
            a = (pt.as_tensor_variable(Lg) * w[None, :, :]).sum(axis=2)
            sat = a / (a + half[None, :])
            base = pt.exp(c0 + (pt.as_tensor_variable(self.Xo[rows]) @ g if self.no else 0.0))
            mu = base + sat @ B
            pm.Normal("obs", pt.log(mu), sigma, observed=ylog)
            exps = d.lift_tests(rows) if self.use_lift else []
            self.n_lift = len(exps)
            if exps:
                iroas = self._lift_terms(exps, w, half, B, pt)
                pm.Normal(
                    "lift_obs",
                    iroas,
                    np.array([e["se"] for e in exps]),
                    observed=np.array([e["iroas"] for e in exps]),
                )
            s = self.sampler
            idata = pm.sample(
                draws=s["draws"],
                tune=s["tune"],
                chains=s["chains"],
                target_accept=max(s["target_accept"], 0.95),
                random_seed=self.seed,
                progressbar=False,
            )
        post = idata.posterior
        S = post.sizes["chain"] * post.sizes["draw"]
        take = np.linspace(0, S - 1, min(S, self.max_draws_used)).astype(int)

        def flat(v):
            return post[v].values.reshape(S, *post[v].values.shape[2:])[take]

        self.draws = {
            "c0": flat("c0"),
            "g": flat("g") if self.no else np.zeros((len(take), 0)),
            "B": flat("B"),
            "lam": flat("lam"),
            "half": flat("half"),
        }
        self.rhat_max, self.divergences = diagnostics(idata)
        self.ess_min = ess_min(idata)
        self.fit_rows = rows
        return self

    def _media_draw(self, lam, half, zero=None):
        Lg = self._lagged()
        if zero is not None:
            Lg[:, zero, :] = 0.0
        w = lam[:, None] ** np.arange(self.L)[None, :]
        w = w / w.sum(axis=1, keepdims=True)
        a = (Lg * w[None]).sum(axis=2)
        return a / (a + half[None, :])

    def predict(self, rows):
        dr = self.draws
        preds = []
        for s in range(len(dr["c0"])):
            media = self._media_draw(dr["lam"][s], dr["half"][s]) @ dr["B"][s]
            preds.append(np.log(np.exp(dr["c0"][s] + self.Xo @ dr["g"][s]) + media))
        return np.mean(preds, axis=0)[rows] + np.log(self.scale)

    def roi(self, rows):
        dr = self.draws
        sp = self.d.spend_thb.values[rows].sum(axis=0)
        per = []
        for s in range(len(dr["c0"])):
            M = self._media_draw(dr["lam"][s], dr["half"][s])
            per.append((M[rows] * dr["B"][s]).sum(axis=0) * self.scale)
        per = np.array(per)
        self.roi_draws = per / sp[None, :] - 1
        contrib = dict(zip(self.d.chan, per.mean(axis=0).tolist(), strict=True))
        return self.d.roi_from_contrib(contrib, rows), contrib

    def roi_interval(self):
        if not hasattr(self, "roi_draws"):
            return {}
        lo, hi = np.percentile(self.roi_draws, [5, 95], axis=0)
        return {ch: (float(a), float(b)) for ch, a, b in zip(self.d.chan, lo, hi, strict=True)}

    def info(self):
        chan = self.d.chan
        return {
            "rhat_max": self.rhat_max,
            "divergences": self.divergences,
            "ess_bulk_min": self.ess_min,
            "n_lift": getattr(self, "n_lift", 0),
            "lam_mean": dict(zip(chan, np.round(self.draws["lam"].mean(0), 3).tolist(), strict=True)),
            "half_mean": dict(zip(chan, np.round(self.draws["half"].mean(0), 3).tolist(), strict=True)),
        }


class PyMCMarketingMMM:
    name, has_roi = "pymc_marketing_mmm", True

    def __init__(self, d: ModelData, feats, use_lift=False, sampler=None, seed=42):
        self.d = d
        self.use_lift = use_lift
        self.sampler = dict(sampler or DEFAULT_SAMPLER)
        self.seed = seed
        if use_lift:
            self.name = "pymc_marketing_lift"
        self.other = [c for c in feats if c not in d.media]
        X = d.spend_thb.copy()
        X.columns = [f"ch_{c}" for c in d.chan]
        self.channels = list(X.columns)
        for c in self.other:
            X[c] = d.df[c].values
        X.insert(0, "date", d.df.index)
        self.X = X.reset_index(drop=True)

    def tune(self, tr, va):
        return self.fit(tr)

    def _lift_frame(self, exps):
        return pd.DataFrame(
            [
                {
                    "channel": f"ch_{e['channel']}",
                    "x": e["spend_thb"] / len(e["W"]),
                    "delta_x": -e["spend_thb"] / len(e["W"]),
                    "delta_y": -e["iroas"] * e["spend_thb"] / len(e["W"]),
                    "sigma": e["se"] * e["spend_thb"] / len(e["W"]),
                }
                for e in exps
            ]
        )

    def fit(self, rows):
        from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

        d = self.d
        kw = dict(
            date_column="date",
            channel_columns=self.channels,
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
            control_columns=self.other or None,
        )
        Xf = self.X[rows].reset_index(drop=True)
        yf = pd.Series(d.y_thb[rows], name="y")
        self.n_lift = 0
        if self.use_lift:
            self.mmm = MMM(**kw, time_varying_intercept=True)
            self.link = "identity + time_varying_intercept"
            exps = d.lift_tests(rows)
            if exps:
                lt = self._lift_frame(exps)
                self.mmm.build_model(Xf, yf)
                self.mmm.add_lift_test_measurements(lt)
                self.n_lift = len(lt)
                self.lift_exps, self.lift_df = exps, lt
        else:
            try:
                self.mmm = MMM(**kw, link="log")
                self.link = "log"
            except TypeError:
                self.mmm = MMM(**kw)
                self.link = "identity"
        s = self.sampler
        self.mmm.fit(
            Xf,
            yf,
            chains=s["chains"],
            draws=s["draws"],
            tune=s["tune"],
            target_accept=s["target_accept"],
            random_seed=self.seed,
            progressbar=False,
        )
        self.fit_end = int(d.idx[rows].max())
        self.fit_rows = rows
        self.target_scale = 1.0
        with contextlib.suppress(Exception):
            self.target_scale = float(self.mmm.get_scales_as_xarray()["target_scale"])
        chk = self.mmm.predict(Xf.iloc[:52], extend_idata=False, random_seed=self.seed)
        chk = np.asarray(chk, dtype=float).mean() * self.target_scale
        if not 0.2 < chk / d.y_thb[d.idx[rows][:52]].mean() < 5:
            self.target_scale *= float(d.y_thb[rows].max()) if self.target_scale == 1.0 else 1.0
        return self

    def _predict_upto(self, X, end):
        p = self.mmm.predict(X.iloc[: end + 1].reset_index(drop=True), extend_idata=False, random_seed=self.seed)
        p = np.asarray(p, dtype=float).reshape(-1) * self.target_scale
        out = np.full(self.d.n, np.nan)
        out[: end + 1] = p
        return out

    def predict(self, rows):
        end = int(self.d.idx[rows].max())
        p = self._predict_upto(self.X, end)
        return np.log(np.maximum(p, 1e-9))[rows]

    def roi(self, rows):
        end = int(self.d.idx[rows].max())
        full = self._predict_upto(self.X, end)
        contrib = {}
        for ch, col in zip(self.d.chan, self.channels, strict=True):
            Xc = self.X.copy()
            Xc[col] = 0.0
            contrib[ch] = float((full - self._predict_upto(Xc, end))[rows].sum())
        return self.d.roi_from_contrib(contrib, rows), contrib

    def _post(self):
        idata = getattr(self.mmm, "idata", None)
        return idata.posterior if idata is not None and hasattr(idata, "posterior") else None

    def roi_interval(self):
        post = self._post()
        if post is None or "channel_contribution" not in post or not self.link.startswith("identity"):
            return {}
        cc = (
            post["channel_contribution"].sel(channel=self.channels).transpose("chain", "draw", "date", "channel").values
        )
        per = cc.reshape(-1, cc.shape[2], cc.shape[3]).sum(axis=1) * self.target_scale
        sp = self.d.spend_thb.values[self.fit_rows].sum(axis=0)
        self.roi_draws = per / sp[None, :] - 1
        lo, hi = np.percentile(self.roi_draws, [5, 95], axis=0)
        return {ch: (float(a), float(b)) for ch, a, b in zip(self.d.chan, lo, hi, strict=True)}

    def lift_implied(self):
        post = self._post()
        v = "lift_measurements_model_estimated_lift_original_scale"
        if post is None or v not in post or not getattr(self, "lift_exps", None):
            return pd.DataFrame()
        dr = post[v].values.reshape(-1, post[v].shape[-1])
        x = self.lift_df["x"].values
        imp = -dr / x[None, :]
        return pd.DataFrame(
            {
                "experiment_id": [e["experiment_id"] for e in self.lift_exps],
                "model_iroas": imp.mean(0),
                "model_iroas_p05": np.percentile(imp, 5, 0),
                "model_iroas_p95": np.percentile(imp, 95, 0),
            }
        )

    def info(self):
        if not hasattr(self, "_diag"):
            idata = getattr(self.mmm, "idata", None) or getattr(self.mmm, "fit_result", None)
            rh, dv = diagnostics(idata) if idata is not None else (np.nan, -1)
            e = ess_min(idata) if idata is not None else np.nan
            self._diag = {"rhat_max": rh, "divergences": dv, "ess_bulk_min": e}
        return {"link": self.link, "n_lift": self.n_lift, **self._diag}
