"""Reusable lightweight UF forecasting models: Active-Masked 30-Lag NLinear (L1) and 1D Damped-Trend State-Space Kalman Filter (Eq. 9)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

from .protocol import dual_weight_metrics


def build_active_masked_lags(
    pressure: np.ndarray,
    active_mask: np.ndarray,
    max_lag: int = 30,
) -> np.ndarray:
    """Strictly causal active-only shift-differenced lag matrix: P(t-k) - P(t), zero across inactive/backwash or NaN gaps."""
    p = np.asarray(pressure, dtype=float)
    act = np.asarray(active_mask, dtype=bool)
    n = len(p)
    X = np.zeros((n, max_lag), dtype=float)
    fin = np.isfinite(p)
    for k in range(1, max_lag + 1):
        if k < n:
            valid = act[:-k] & act[k:] & fin[:-k] & fin[k:]
            X[k:, k - 1] = np.where(valid, p[:-k] - p[k:], 0.0)
    return X


class ActiveMaskedNLinear:
    """Shift-equivariant L1 linear sequence forecaster with causal active-only lag masking (Zeng et al., 2023)."""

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
        y_dp = y[m] - p[m]
        self._reg.fit(Z_tr, y_dp)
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
        if target == "point":
            return float(np.sum(phi ** np.arange(1, horizon + 1)))
        return float(np.mean([np.sum(phi ** np.arange(1, h + 1)) for h in range(1, horizon + 1)]))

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
            for phi in (0.80, 0.90, 0.95):
                for ql in (0.1 * r_scale, 0.5 * r_scale, 2.0 * r_scale):
                    for qs in (0.002 * r_scale, 0.02 * r_scale):
                        kf = cls(phi=phi, q_level=ql, q_slope=qs, r_obs=r_scale)
                        pr = kf.predict(p, act, horizon=horizon, target=target)
                        sc = dual_weight_metrics(y[cm], pr[cm], run_ids[cm])["MAE_E"]
                        if np.isfinite(sc) and sc < best_sc:
                            best_sc = sc
                            best_pars = (phi, ql, qs, r_scale)
        return cls(*best_pars)
