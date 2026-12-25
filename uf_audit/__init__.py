"""UF-Audit (v1.1.1): Reusable causal benchmarking, lightweight modeling, sensing-resolution, and early-warning toolkit for intermittent membrane and environmental telemetry."""
from .protocol import (
    parse_freq_seconds,
    align_to_regular_grid,
    align_to_1min_grid,
    otsu_threshold,
    segment_active_episodes,
    compute_horizon_targets,
    masked_trailing_mean,
    unmasked_trailing_mean,
    dual_weight_metrics,
    censoring_abc_audit,
)
from .models import (
    build_active_masked_lags,
    build_causal_feature_matrix,
    ActiveMaskedNLinear,
    DampedKalmanFilter1D,
    DeltaPL1XGBoost,
    LeakyCausalRLS,
    CustomForecasterPlugin,
)
from .quantization import (
    analytical_slope_snr,
    quantization_snr_audit,
)
from .alarm import (
    recommend_deadband,
    apply_hysteresis_deadband,
    monotone_on_delay,
    monotone_deb3,
    online_aci_upper_bound,
    isa182_alarm_audit,
)
from .plotting import save_diagnostic_figure
from .cli import audit_plant_csv

__version__ = "1.1.1"
__all__ = [
    "__version__",
    "parse_freq_seconds",
    "align_to_regular_grid",
    "align_to_1min_grid",
    "otsu_threshold",
    "segment_active_episodes",
    "compute_horizon_targets",
    "masked_trailing_mean",
    "unmasked_trailing_mean",
    "dual_weight_metrics",
    "censoring_abc_audit",
    "build_active_masked_lags",
    "build_causal_feature_matrix",
    "ActiveMaskedNLinear",
    "DampedKalmanFilter1D",
    "DeltaPL1XGBoost",
    "LeakyCausalRLS",
    "CustomForecasterPlugin",
    "analytical_slope_snr",
    "quantization_snr_audit",
    "recommend_deadband",
    "apply_hysteresis_deadband",
    "monotone_on_delay",
    "monotone_deb3",
    "online_aci_upper_bound",
    "isa182_alarm_audit",
    "save_diagnostic_figure",
    "audit_plant_csv",
]
