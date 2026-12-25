"""UF-Audit (v1.0): Reusable causal benchmarking, lightweight modeling, sensing-resolution, and early-warning toolkit for pressurized UF monitoring."""
from .protocol import (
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
    ActiveMaskedNLinear,
    DampedKalmanFilter1D,
)
from .quantization import (
    analytical_slope_snr,
    quantization_snr_audit,
)
from .alarm import (
    apply_hysteresis_deadband,
    monotone_deb3,
    online_aci_upper_bound,
    isa182_alarm_audit,
)
from .cli import audit_plant_csv

__version__ = "1.0.0"
__all__ = [
    "__version__",
    "align_to_1min_grid",
    "otsu_threshold",
    "segment_active_episodes",
    "compute_horizon_targets",
    "masked_trailing_mean",
    "unmasked_trailing_mean",
    "dual_weight_metrics",
    "censoring_abc_audit",
    "build_active_masked_lags",
    "ActiveMaskedNLinear",
    "DampedKalmanFilter1D",
    "analytical_slope_snr",
    "quantization_snr_audit",
    "apply_hysteresis_deadband",
    "monotone_deb3",
    "online_aci_upper_bound",
    "isa182_alarm_audit",
    "audit_plant_csv",
]
