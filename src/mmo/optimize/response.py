from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("mmo.optimize")


class ModelResponse:
    def __init__(self, mmm, spend, split, channels, target_scale, fit_rows=None, draws=300, seed=42, fp_tol=0.02):
        self.mmm = mmm
        self.S = np.asarray(spend, dtype=float)
        self.split = np.asarray(split)
        self.C = self.S.shape[1]
        post = mmm.idata.posterior
        self.post = post
        self.chcols = list(channels)
        alpha = self._stack(self._var("adstock", "alpha"))
        lam = self._stack(self._var("saturation", "lam"))
        beta = self._stack(self._var("saturation", "beta"))
        rng = np.random.default_rng(seed)
        self.pick = np.sort(rng.choice(alpha.shape[0], size=min(draws, alpha.shape[0]), replace=False))
        self.A, self.L, self.B = alpha[self.pick], lam[self.pick], beta[self.pick]
        cs = mmm.get_scales_as_xarray()["channel_scale"].sel(channel=self.chcols).values
        self.cs = np.asarray(cs, float).reshape(-1)
        self.ts = float(target_scale)
        self.lmax = int(getattr(mmm.adstock, "l_max", 8))
        self.normalize = bool(getattr(mmm.adstock, "normalize", True))
        fit = fit_rows if fit_rows is not None else self.split == "train"
        self.fit = np.where(fit)[0]
        self.fp_err = self._check_forward_pass(fp_tol)
        self.W = self._weights(self.A, self.normalize)
        A_fit = self.adstock(self.S[: self.fit[-1] + 1] / self.cs, self.W)[:, self.fit, :]
        roi = self.contrib(A_fit, self.L, self.B).sum(1).mean(0) * self.ts / self.S[self.fit].sum(0) - 1
        self.roi_train = roi.round(4).tolist()

    @classmethod
    def from_model(cls, mdl, d, **kw):
        return cls(
            mdl.mmm,
            d.spend_thb[d.chan].to_numpy(dtype=float),
            d.split,
            mdl.channels,
            mdl.target_scale,
            fit_rows=getattr(mdl, "fit_rows", None),
            **kw,
        )

    @classmethod
    def from_mmm(cls, mmm, d, **kw):
        ts = float(mmm.get_scales_as_xarray()["target_scale"])
        return cls(mmm, d.spend_thb[d.chan].to_numpy(dtype=float), d.split, list(mmm.channel_columns), ts, **kw)

    def _var(self, *keys):
        for v in self.post.data_vars:
            if all(k in v for k in keys):
                return v
        raise KeyError(f"no posterior variable with {keys} (have {list(self.post.data_vars)})")

    def _stack(self, v):
        x = self.post[v].stack(sample=("chain", "draw")).transpose("sample", ...)
        return x.sel(channel=self.chcols).values if "channel" in x.dims else x.values

    def _weights(self, alpha, normalize):
        w = alpha[..., None] ** np.arange(self.lmax)
        return w / w.sum(-1, keepdims=True) if normalize else w

    def adstock(self, X, W):
        T = X.shape[0]
        out = np.zeros((W.shape[0], T, X.shape[1]))
        for i in range(self.lmax):
            if i >= T:
                break
            out[:, i:, :] += W[:, None, :, i] * X[None, : T - i, :]
        return out

    @staticmethod
    def contrib(A, L, Bt):
        return Bt[:, None, :] * np.tanh(L[:, None, :] * A / 2.0)

    def _check_forward_pass(self, tol):
        if "channel_contribution" not in self.post:
            log.info("no channel_contribution in the posterior, forward pass check skipped")
            return None
        cc = self._stack("channel_contribution")[self.pick]
        best = None
        for nz in (self.normalize, not self.normalize):
            A = self.adstock(self.S[self.fit] / self.cs, self._weights(self.A, nz))
            mine = self.contrib(A, self.L, self.B)
            err = float(np.abs(mine.sum(1) - cc.sum(1)).sum() / np.abs(cc.sum(1)).sum())
            if best is None or err < best[1]:
                best = (nz, err)
        self.normalize, err = best
        log.info(
            "forward pass vs posterior channel_contribution: %.3f%% apart (normalize=%s)", err * 100, self.normalize
        )
        if err > tol:
            raise RuntimeError(f"response curve differs from the library by {err:.1%}; refusing to optimise on it")
        return err

    def window(self, rows, tail_weeks):
        t1 = rows[-1] + tail_weeks
        n = max(t1 + 1, len(self.S))
        X = np.zeros((n, self.C))
        X[: len(self.S)] = self.S
        win = np.zeros(n, bool)
        win[rows] = True
        R = np.arange(rows[0], t1 + 1)
        Aw = self.adstock(np.where(win[:, None], X, 0.0) / self.cs, self.W)[:, R, :]
        Ar = self.adstock(np.where(win[:, None], 0.0, X) / self.cs, self.W)[:, R, :]
        return {"Aw": Aw, "Ar": Ar, "spend_win": X[rows].sum(0), "rows": rows}

    def draws(self, budget, mw, idx=None):
        m = np.asarray(budget, float) / np.maximum(mw["spend_win"], 1e-9)
        sl = slice(None) if idx is None else idx
        A = mw["Ar"][sl] + m[None, None, :] * mw["Aw"][sl]
        return self.contrib(A, self.L[sl], self.B[sl]).sum(axis=(1, 2)) * self.ts

    def grad(self, budget, mw, idx=None):
        m = np.asarray(budget, float) / np.maximum(mw["spend_win"], 1e-9)
        sl = slice(None) if idx is None else idx
        L = self.L[sl][:, None, :]
        z = np.tanh(L * (mw["Ar"][sl] + m[None, None, :] * mw["Aw"][sl]) / 2.0)
        d = self.B[sl][:, None, :] * (1 - z**2) * 0.5 * L * mw["Aw"][sl]
        return d.sum(1).mean(0) * self.ts / np.maximum(mw["spend_win"], 1e-9)
