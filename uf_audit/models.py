"""Reusable UF forecasting models and scikit-learn plugin wrapper (v1.1.1):
- ActiveMaskedNLinear: L2-regularized stochastic subgradient L1 linear regression (SGDRegressor, eps=0) with causal active-only lag masking.
- DampedKalmanFilter1D: Backwash-resetting 1D damped-trend state-space Kalman filter (Eq. 9).
- DeltaPL1XGBoost: Shift-equivariant L1 gradient-boosted trees with causal t_active and optional bounded hydraulic resistance proxy P/Q_eff (Eq. 8).
- LeakyCausalRLS: Delay-resolved leaky online recursive least squares updating strictly after horizon resolution.
- CustomForecasterPlugin: Adapter allowing any sklearn-compatible estimator (.fit/.predict) to be audited on shift-differenced active-masked features.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

from .protocol import dual_weight_metrics

try:
    from xgboost import XGBRegressor as _XGBRegressor
except Exception:
    _XGBRegressor = None


def build_active_masked_lags(
    pressure: np.ndarray,
    active_mask: np.ndarray,
    max_lag: int = 30,
) -> np.ndarray:
    """Strictly causal active-only shift-differenced lag matrix: P(t-k) - P(t), zero across inactive/backwash or NaN gaps."""
    p = np.asarray(pressure, dtype=float)
    act = np.asarray(active_mask, dtype=bool)
    n = len(p)
    L = max(1, int(max_lag))
    X = np.zeros((n, L), dtype=float)
    fin = np.isfinite(p)
    for k in range(1, L + 1):
        if k < n:
            valid = act[:-k] & act[k:] & fin[:-k] & fin[k:]
            X[k:, k - 1] = np.where(valid, p[:-k] - p[k:], 0.0)
    return X


def build_causal_feature_matrix(
    pressure: np.ndarray,
    active_mask: np.ndarray,
    max_lag: int = 30,
    t_active: np.ndarray | None = None,
    flow: np.ndarray | None = None,
    q_floor: float | None = None,
) -> np.ndarray:
    """Assemble causal shift-differenced active-masked lags plus optional elapsed cycle timer t_active and bounded P/Q_eff proxy (Eq. 8)."""
    p = np.asarray(pressure, dtype=float)
    act = np.asarray(active_mask, dtype=bool)
    feats = [build_active_masked_lags(p, act, max_lag=max_lag)]
    if t_active is not None:
        ta = np.where(act & np.isfinite(t_active), np.asarray(t_active, dtype=float), 0.0)
        feats.append(ta[:, None])
    if flow is not None:
        q = np.asarray(flow, dtype=float)
        fin_q = q[act & np.isfinite(q) & (q > 0)]
        floor_val = float(q_floor) if q_floor is not None else (float(np.percentile(fin_q, 5)) if len(fin_q) > 10 else 0.1)
        floor_val = max(floor_val, 1e-3)
        q_eff = np.where(np.isfinite(q), np.maximum(q, floor_val), floor_val)
        pq = np.where(act & np.isfinite(p), p / q_eff, 0.0)
        # Shift-differenced resistance change relative to trailing 5-step active value
        pq_lag = np.zeros_like(pq)
        if len(pq) > 5:
            valid5 = act[:-5] & act[5:] & np.isfinite(pq[:-5]) & np.isfinite(pq[5:])
            pq_lag[5:] = np.where(valid5, pq[5:] - pq[:-5], 0.0)
        feats.append(np.column_stack([pq, pq_lag]))
    return np.hstack(feats)


class ActiveMaskedNLinear:
    """Shift-equivariant L2-regularized stochastic subgradient L1 linear sequence forecaster (SGDRegressor, eps=0) with causal active-only lag masking."""

    def __init__(
        self,
        max_lag: int = 30,
        alpha: float = 1e-3,
        max_iter: int = 300,
        random_state: int = 20261104,
    ):
        self.max_lag = int(max_lag)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self._scaler = StandardScaler()
        self._reg = SGDRegressor(
            loss="epsilon_insensitive",
            epsilon=0.0,
            alpha=self.alpha,
            max_iter=self.max_iter,
            tol=1e-4,
            random_state=self.random_state,
        )
        self.fitted_ = False

    def fit(
        self,
        pressure: np.ndarray,
        active_mask: np.ndarray,
        y_target: np.ndarray,
        train_mask: np.ndarray | None = None,
    ) -> "ActiveMaskedNLinear":
        p = np.asarray(pressure, dtype=float)
        y = np.asarray(y_target, dtype=float)
        act = np.asarray(active_mask, dtype=bool)
        X_all = build_active_masked_lags(p, act, max_lag=self.max_lag)
        m = act & np.isfinite(p) & np.isfinite(y)
        if train_mask is not None:
            m = m & np.asarray(train_mask, dtype=bool)
        if int(m.sum()) < 20:
            self.fitted_ = False
            return self
        Z_tr = self._scaler.fit_transform(X_all[m])
        self._reg.fit(Z_tr, y[m] - p[m])
        self.fitted_ = True
        return self

    def predict(self, pressure: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
        p = np.asarray(pressure, dtype=float)
        act = np.asarray(active_mask, dtype=bool)
        out = np.full(len(p), np.nan, dtype=float)
        ok = act & np.isfinite(p)
        if not self.fitted_:
            out[ok] = p[ok]
            return out
        X_all = build_active_masked_lags(p, act, max_lag=self.max_lag)
        out[ok] = p[ok] + self._reg.predict(self._scaler.transform(X_all[ok]))
        return out


class DeltaPL1XGBoost:
    """Shift-equivariant L1 boosted-tree forecaster incorporating causal active-masked lags, optional t_active, and bounded P/Q_eff proxy."""

    def __init__(
        self,
        max_lag: int = 30,
        use_t_active: bool = True,
        max_depth: int = 3,
        n_estimators: int = 120,
        learning_rate: float = 0.05,
        reg_lambda: float = 10.0,
        random_state: int = 20261104,
    ):
        self.max_lag = int(max_lag)
        self.use_t_active = bool(use_t_active)
        self.max_depth = int(max_depth)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.reg_lambda = float(reg_lambda)
        self.random_state = int(random_state)
        self.fitted_ = False
        self._model = None

    def _make_estimator(self):
        if _XGBRegressor is not None:
            return _XGBRegressor(
                objective="reg:absoluteerror",
                max_depth=self.max_depth,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                reg_lambda=self.reg_lambda,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=1,
                verbosity=0,
            )
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=self.max_depth,
            max_iter=self.n_estimators,
            learning_rate=self.learning_rate,
            l2_regularization=self.reg_lambda,
            random_state=self.random_state,
        )

    def fit(
        self,
        pressure: np.ndarray,
        active_mask: np.ndarray,
        y_target: np.ndarray,
        train_mask: np.ndarray | None = None,
        t_active: np.ndarray | None = None,
        flow: np.ndarray | None = None,
    ) -> "DeltaPL1XGBoost":
        p = np.asarray(pressure, dtype=float)
        y = np.asarray(y_target, dtype=float)
        act = np.asarray(active_mask, dtype=bool)
        ta = t_active if self.use_t_active else None
        X_all = build_causal_feature_matrix(p, act, max_lag=self.max_lag, t_active=ta, flow=flow)
        m = act & np.isfinite(p) & np.isfinite(y)
        if train_mask is not None:
            m = m & np.asarray(train_mask, dtype=bool)
        if int(m.sum()) < 30:
            self.fitted_ = False
            return self
        self._model = self._make_estimator()
        self._model.fit(X_all[m], y[m] - p[m])
        self.fitted_ = True
        return self

    def predict(
        self,
        pressure: np.ndarray,
        active_mask: np.ndarray,
        t_active: np.ndarray | None = None,
        flow: np.ndarray | None = None,
    ) -> np.ndarray:
        p = np.asarray(pressure, dtype=float)
        act = np.asarray(active_mask, dtype=bool)
        out = np.full(len(p), np.nan, dtype=float)
        ok = act & np.isfinite(p)
        if not self.fitted_ or self._model is None:
            out[ok] = p[ok]
            return out
        ta = t_active if self.use_t_active else None
        X_all = build_causal_feature_matrix(p, act, max_lag=self.max_lag, t_active=ta, flow=flow)
        out[ok] = p[ok] + self._model.predict(X_all[ok])
        return out


class LeakyCausalRLS:
    """Strictly causal delay-resolved leaky online Recursive Least Squares updating only after horizon resolution."""

    def __init__(
        self,
        forgetting: float = 0.995,
        leak: float = 0.015,
        damping: float = 1.0,
        cov_cap: float = 0.5,
        init_cov: float = 0.25,
    ):
        self.forgetting = float(forgetting)
        self.leak = float(leak)
        self.damping = float(damping)
        self.cov_cap = float(cov_cap)
        self.init_cov = float(init_cov)

    def predict(
        self,
        pressure: np.ndarray,
        active_mask: np.ndarray,
        y_target: np.ndarray,
        horizon: int = 30,
        flow: np.ndarray | None = None,
    ) -> np.ndarray:
        p = np.asarray(pressure, dtype=float)
        act = np.asarray(active_mask, dtype=bool)
        y = np.asarray(y_target, dtype=float)
        n = len(p)
        X_lags = build_active_masked_lags(p, act, max_lag=max(1, min(30, horizon)))
        idx_cols = sorted(set([0, min(9, X_lags.shape[1] - 1), X_lags.shape[1] - 1]))
        raw_x = X_lags[:, idx_cols]
        # Scale lag features using strictly causal running RMS (prevents numerical blowup across arbitrary units)
        scale_est = float(np.nanstd(p[act & np.isfinite(p)])) if np.any(act & np.isfinite(p)) else 1.0
        scale_est = max(scale_est, 1.0)
        x_norm = np.clip(raw_x / scale_est, -5.0, 5.0)
        phi_mat = np.column_stack([np.ones(n, dtype=float), x_norm])

        d = phi_mat.shape[1]
        theta = np.zeros(d, dtype=float)
        P_cov = np.eye(d, dtype=float) * self.init_cov
        lam = self.forgetting
        leak = self.leak
        damp = self.damping
        err_cap = 3.0 * scale_est
        out = np.full(n, np.nan, dtype=float)

        for t in range(n):
            if t >= horizon:
                k = t - horizon
                if act[k] and np.isfinite(p[k]) and np.isfinite(y[k]):
                    xk = phi_mat[k]
                    if np.all(np.isfinite(xk)):
                        raw_err = (y[k] - p[k]) - float(xk @ theta)
                        err_k = float(np.clip(raw_err, -err_cap, err_cap))
                        Px = P_cov @ xk
                        denom = lam + damp + float(xk @ Px)
                        if denom > 1e-9:
                            gain = Px / denom
                            theta = (1.0 - leak) * theta + gain * err_k
                            # Joseph-stabilized symmetric PSD covariance update
                            I_gx = np.eye(d, dtype=float) - np.outer(gain, xk)
                            P_cov = (I_gx @ P_cov @ I_gx.T + damp * np.outer(gain, gain)) / lam
                            P_cov = 0.5 * (P_cov + P_cov.T)
                            tr_val = float(np.trace(P_cov))
                            if tr_val > self.cov_cap * d or not np.isfinite(tr_val):
                                P_cov = np.eye(d, dtype=float) * self.init_cov
            if act[t] and np.isfinite(p[t]):
                xt = phi_mat[t]
                delta_hat = float(np.clip(xt @ theta, -err_cap, err_cap)) if np.all(np.isfinite(xt)) else 0.0
                out[t] = p[t] + delta_hat
        return out


class CustomForecasterPlugin:
    """Plugin wrapper allowing any scikit-learn compatible estimator (.fit/.predict) to be audited inside UF-Audit."""

    def __init__(self, estimator, max_lag: int = 30, use_t_active: bool = False, scale_features: bool = True):
        if not (hasattr(estimator, "fit") and hasattr(estimator, "predict")):
            raise TypeError("Custom estimator must implement .fit(X, y) and .predict(X).")
        self.estimator = estimator
        self.max_lag = int(max_lag)
        self.use_t_active = bool(use_t_active)
        self.scale_features = bool(scale_features)
        self._scaler = StandardScaler() if scale_features else None
        self._est = None
        self.fitted_ = False

    def fit(
        self,
        pressure: np.ndarray,
        active_mask: np.ndarray,
        y_target: np.ndarray,
        train_mask: np.ndarray | None = None,
        t_active: np.ndarray | None = None,
        flow: np.ndarray | None = None,
    ) -> "CustomForecasterPlugin":
        p = np.asarray(pressure, dtype=float)
        y = np.asarray(y_target, dtype=float)
        act = np.asarray(active_mask, dtype=bool)
        ta = t_active if self.use_t_active else None
        X_all = build_causal_feature_matrix(p, act, max_lag=self.max_lag, t_active=ta, flow=flow)
        m = act & np.isfinite(p) & np.isfinite(y)
        if train_mask is not None:
            m = m & np.asarray(train_mask, dtype=bool)
        if int(m.sum()) < 20:
            self.fitted_ = False
            return self
        X_tr = self._scaler.fit_transform(X_all[m]) if self._scaler is not None else X_all[m]
        try:
            self._est = clone(self.estimator)
        except Exception:
            self._est = self.estimator
        self._est.fit(X_tr, y[m] - p[m])
        self.fitted_ = True
        return self

    def predict(
        self,
        pressure: np.ndarray,
        active_mask: np.ndarray,
        t_active: np.ndarray | None = None,
        flow: np.ndarray | None = None,
    ) -> np.ndarray:
        p = np.asarray(pressure, dtype=float)
        act = np.asarray(active_mask, dtype=bool)
        out = np.full(len(p), np.nan, dtype=float)
        ok = act & np.isfinite(p)
        if not self.fitted_ or self._est is None:
            out[ok] = p[ok]
            return out
        ta = t_active if self.use_t_active else None
        X_all = build_causal_feature_matrix(p, act, max_lag=self.max_lag, t_active=ta, flow=flow)
        X_ev = self._scaler.transform(X_all[ok]) if self._scaler is not None else X_all[ok]
        out[ok] = p[ok] + self._est.predict(X_ev)
        return out


class DampedKalmanFilter1D:
    """Backwash-resetting 1D damped-trend state-space Kalman filter (Eq. 9; Kalman, 1960; Gardner & McKenzie, 1985)."""

    def __init__(
        self,
        phi: float = 0.80,
        q_level: float = 0.05,
        q_slope: float = 0.001,
        r_obs: float = 0.50,
    ):
        self.phi = float(phi)
        self.q_level = float(q_level)
        self.q_slope = float(q_slope)
        self.r_obs = float(r_obs)

    @staticmethod
    def horizon_multiplier(phi: float, horizon: int = 30, target: str = "point") -> float:
        """Exact Gardner & McKenzie (1985) slope multiplier from F^h with F = [[1, phi], [0, phi]]."""
        h_n = max(1, int(horizon))
        if target == "point":
            return float(np.sum(phi ** np.arange(1, h_n + 1)))
        return float(np.mean([np.sum(phi ** np.arange(1, h + 1)) for h in range(1, h_n + 1)]))

    def predict(
        self,
        pressure: np.ndarray,
        active_mask: np.ndarray,
        horizon: int = 30,
        target: str = "point",
    ) -> np.ndarray:
        p = np.asarray(pressure, dtype=float)
        act = np.asarray(active_mask, dtype=bool)
        n = len(p)
        pred = np.full(n, np.nan, dtype=float)
        phi = self.phi
        mult = self.horizon_multiplier(phi, horizon=horizon, target=target)
        F = np.array([[1.0, phi], [0.0, phi]], dtype=float)
        Q = np.array([[self.q_level, 0.0], [0.0, self.q_slope]], dtype=float)
        r_obs = self.r_obs

        inited = False
        x_state = np.zeros(2, dtype=float)
        P_cov = np.eye(2, dtype=float)
        for i in range(n):
            if not act[i] or not np.isfinite(p[i]):
                inited = False
                continue
            if not inited:
                x_state = np.array([p[i], 0.0], dtype=float)
                P_cov = np.array([[r_obs, 0.0], [0.0, self.q_slope * 2.0]], dtype=float)
                inited = True
            else:
                x_pr = F @ x_state
                P_pr = F @ P_cov @ F.T + Q
                innov = p[i] - x_pr[0]
                S_var = P_pr[0, 0] + r_obs
                K0 = P_pr[0, 0] / S_var
                K1 = P_pr[1, 0] / S_var
                x_state = np.array([x_pr[0] + K0 * innov, x_pr[1] + K1 * innov], dtype=float)
                P_cov = np.array([
                    [(1.0 - K0) * P_pr[0, 0], (1.0 - K0) * P_pr[0, 1]],
                    [P_pr[1, 0] - K1 * P_pr[0, 0], P_pr[1, 1] - K1 * P_pr[0, 1]],
                ], dtype=float)
            pred[i] = x_state[0] + mult * x_state[1]
        return pred

    @classmethod
    def tune(
        cls,
        pressure: np.ndarray,
        active_mask: np.ndarray,
        y_target: np.ndarray,
        run_ids: np.ndarray,
        cal_mask: np.ndarray,
        horizon: int = 30,
        target: str = "point",
        r_scale: float | None = None,
    ) -> "DampedKalmanFilter1D":
        """Tune (phi, q_level, q_slope, r_obs) strictly on calibration split over phi in {0.80, 0.90, 0.95}."""
        p = np.asarray(pressure, dtype=float)
        act = np.asarray(active_mask, dtype=bool)
        y = np.asarray(y_target, dtype=float)
        cm = np.asarray(cal_mask, dtype=bool) & act & np.isfinite(p) & np.isfinite(y)
        if r_scale is None:
            dp1 = np.diff(p[act & np.isfinite(p)])
            med_var = float(np.var(dp1)) if len(dp1) > 10 else 0.5
            r_scale = max(0.05, min(50.0, med_var))
        best_sc = np.inf
        best_pars = (0.80, 0.1 * r_scale, 0.002 * r_scale, r_scale)
        if int(cm.sum()) >= 20:
            # Slice strictly up to the last calibration index for speed & strict causality
            c_end = int(np.flatnonzero(cm)[-1]) + 1
            p_c, act_c, y_c, r_c, cm_c = p[:c_end], act[:c_end], y[:c_end], run_ids[:c_end], cm[:c_end]
            for phi in (0.80, 0.90, 0.95):
                for ql in (0.1 * r_scale, 0.5 * r_scale):
                    for qs in (0.002 * r_scale, 0.02 * r_scale):
                        kf = cls(phi=phi, q_level=ql, q_slope=qs, r_obs=r_scale)
                        pr = kf.predict(p_c, act_c, horizon=horizon, target=target)
                        sc = dual_weight_metrics(y_c[cm_c], pr[cm_c], r_c[cm_c])["MAE_E"]
                        if np.isfinite(sc) and sc < best_sc:
                            best_sc = sc
                            best_pars = (phi, ql, qs, r_scale)
        return cls(*best_pars)
