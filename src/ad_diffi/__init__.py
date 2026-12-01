"""
AD-DIFFI package.

Public modules:
- core: raw enrichment-based AD-DIFFI scoring;
- permutation: fixed-forest permutation standardization (Hybrid-Z);
- baseline_method: published in-bag DIFFI and a forest-grouped comparator.

Superseded benchmark utilities are kept in ad_diffi.legacy and are not
imported here.
"""

from .core import (
    FeatureTypes,
    calculate_ad_diffi,
    compute_enrichment_ad_diffi,
    compute_enrichment_ad_diffi_fast,
    compute_enrichment_ad_diffi_reference,
    compute_raw_ad_diffi,
)
from .permutation import (
    apply_permutation_z,
    compute_hybrid_importance,
    estimate_permutation_baseline,
    get_model_anomaly_mask,
    summarize_permutation_reference,
)
from .baseline_method import (
    DiffiResult,
    compute_diffi_details,
    diffi_ib,
    local_diffi,
    original_diffi_importance,
)

__all__ = [
    "FeatureTypes",
    "calculate_ad_diffi",
    "compute_enrichment_ad_diffi",
    "compute_enrichment_ad_diffi_fast",
    "compute_enrichment_ad_diffi_reference",
    "compute_raw_ad_diffi",
    "apply_permutation_z",
    "compute_hybrid_importance",
    "estimate_permutation_baseline",
    "get_model_anomaly_mask",
    "summarize_permutation_reference",
    "DiffiResult",
    "compute_diffi_details",
    "diffi_ib",
    "local_diffi",
    "original_diffi_importance",
]
