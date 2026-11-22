"""Published in-bag DIFFI and a forest-grouped sensitivity comparator.

References:
    Carletti, Terzi, and Susto, doi:10.1016/j.engappai.2022.105730
    https://github.com/mattiacarletti/DIFFI

This implementation uses public scikit-learn tree traversal methods. It
does not apply AD-DIFFI's enrichment, binary root-only rule or permutation
standardization.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.utils.validation import check_is_fitted

Grouping = Literal["tree", "forest"]
TreeScorer = Callable[[IsolationForest, int, np.ndarray], np.ndarray]

__all__ = [
    "DiffiResult",
    "compute_diffi_details",
    "decision_function_single_tree",
    "diffi_ib",
    "local_diffi",
    "original_diffi_importance",
]


@dataclass(frozen=True)
class DiffiResult:
    """Feature-wise arrays in the original X column order.

    A group's CFI and path-occurrence count are pooled over the included
    trees. GFI is CFI divided by this count, or zero when count is zero.
    Status distinguishes finite ratios, positive infinity, and undefined
    zero-over-zero ratios. It is not a downstream feature-selection rule.
    """

    scores: np.ndarray
    cfi_out: np.ndarray
    cfi_in: np.ndarray
    count_out: np.ndarray
    count_in: np.ndarray
    gfi_out: np.ndarray
    gfi_in: np.ndarray
    status: np.ndarray
    grouping: Grouping
    trees_used: int
    trees_skipped: int
    elapsed_time: float


def _validated_matrix(iforest: IsolationForest, X: np.ndarray) -> np.ndarray:
    check_is_fitted(
        iforest, ("estimators_", "n_features_in_", "max_samples_", "offset_")
    )
    data = np.asarray(X, dtype=np.float32, order="C")
    if data.ndim != 2 or data.shape[1] != iforest.n_features_in_:
        raise ValueError("X must be a 2D matrix matching the fitted feature count.")
    if data.shape[0] == 0 or not np.isfinite(data).all():
        raise ValueError("X must contain at least one row and only finite values.")
    return data


def _require_full_feature_order(iforest: IsolationForest) -> None:
    features = np.arange(iforest.n_features_in_)
    if any(
        not np.array_equal(columns, features)
        for columns in iforest.estimators_features_
    ):
        raise ValueError(
            "DIFFI attribution requires all features in order in every tree; use max_features=1.0."
        )


def _average_path_length(occupancy: np.ndarray) -> np.ndarray:
    """Isolation Forest's approximate expected path length for a leaf size."""
    n = np.asarray(occupancy, dtype=float)
    result = np.zeros_like(n)
    result[n == 2] = 1.0
    large = n > 2
    m = n[large]
    result[large] = 2.0 * (np.log(m - 1.0) + np.euler_gamma) - 2.0 * (m - 1.0) / m
    return result


def _tree_decisions(estimator, rows, path_sizes, scale, offset):
    leaves = estimator.apply(rows)
    corrected = (
        path_sizes + _average_path_length(estimator.tree_.n_node_samples[leaves]) - 1.0
    )
    return -np.power(2.0, -corrected / scale) - offset


def _single_tree_scale(iforest: IsolationForest) -> float:
    scale = float(_average_path_length([iforest.max_samples_])[0])
    if scale <= 0:
        raise ValueError("Published single-tree scoring requires max_samples_ >= 2.")
    return scale


def decision_function_single_tree(
    iforest: IsolationForest, tree_index: int, X: np.ndarray
) -> np.ndarray:
    """Score rows by one fitted tree, then subtract the fitted forest offset.

    This score uses isolation depth plus the terminal leaf-size correction.
    In contrast, path contributions are weighted by uncorrected leaf depth.
    """
    data = _validated_matrix(iforest, X)
    estimator = iforest.estimators_[tree_index]
    columns = iforest.estimators_features_[tree_index]
    rows = data[:, columns]
    path_sizes = np.diff(estimator.decision_path(rows).indptr)
    return _tree_decisions(
        estimator, rows, path_sizes, _single_tree_scale(iforest), iforest.offset_
    )


def _group_contributions(path, inverse_depth, tree, mask, n_features, adjust_iic):
    group_paths = path[mask]
    visits = np.asarray(group_paths.sum(axis=0)).ravel()
    weights = np.asarray(group_paths.T @ inverse_depth[mask]).ravel()
    nodes = np.flatnonzero((tree.children_left >= 0) & (visits >= 2))
    n = visits[nodes]
    left = visits[tree.children_left[nodes]]
    right = visits[tree.children_right[nodes]]
    both = (left > 0) & (right > 0)
    iic = np.zeros(len(nodes), dtype=float)
    imbalance = np.maximum(left[both], right[both]) / n[both]
    if adjust_iic:
        lower = np.ceil(n[both] / 2.0) / n[both]
        upper = (n[both] - 1.0) / n[both]
        scaled = upper > lower
        imbalance[scaled] = 0.5 + 0.5 * (imbalance[scaled] - lower[scaled]) / (
            upper[scaled] - lower[scaled]
        )
    iic[both] = imbalance
    columns = tree.feature[nodes]
    cfi = np.bincount(columns, weights=weights[nodes] * iic, minlength=n_features)
    # One-sided splits have zero IIC but still count when visits >= 2.
    counts = np.bincount(columns, weights=n, minlength=n_features).astype(np.int64)
    return cfi, counts


def compute_diffi_details(
    iforest: IsolationForest,
    X: np.ndarray,
    adjust_iic: bool = True,
    tree_score_function: TreeScorer | None = None,
    *,
    grouping: Grouping = "tree",
) -> DiffiResult:
    """Compute global DIFFI and the feature-wise components of its ratio.

    X must be the original fitting matrix in the original row/column order:
    the fitted model's in-bag indices refer to those rows. All features
    must be available in their original order in every tree.

    The default "tree" uses published DIFFI's single-tree decision rule.
    An optional callback receives (iforest, tree_index, X_inbag) with
    float32 rows. A custom callback is not necessarily published DIFFI.
    "forest" is a separate sensitivity comparator; it uses the fitted
    forest's decision function and cannot be combined with the callback.

    Both modes use < 0 for outliers, > 0 for inliers, exclude exact-zero
    decisions, and skip trees without both groups. The final division
    preserves +inf for positive/zero and NaN for zero/zero. The sensitivity
    comparator does not reproduce the legacy zero-denominator substitution.
    """
    start = perf_counter()
    if grouping not in ("tree", "forest"):
        raise ValueError("grouping must be 'tree' or 'forest'.")
    if tree_score_function is not None and (
        grouping != "tree" or not callable(tree_score_function)
    ):
        raise ValueError(
            "tree_score_function must be callable and requires grouping='tree'."
        )

    data = _validated_matrix(iforest, X)
    _require_full_feature_order(iforest)
    n_features = data.shape[1]
    inbag = iforest.estimators_samples_
    if len(inbag) != len(iforest.estimators_):
        raise ValueError(
            "The fitted forest does not expose one in-bag sample per tree."
        )
    forest_scores = iforest.decision_function(data) if grouping == "forest" else None
    use_default = grouping == "tree" and tree_score_function is None
    scale = _single_tree_scale(iforest) if use_default else None

    cfi = np.zeros((2, n_features))
    counts = np.zeros((2, n_features), dtype=np.int64)
    used = 0
    for k, (estimator, indices) in enumerate(zip(iforest.estimators_, inbag)):
        if np.any(indices >= len(data)):
            raise ValueError(
                "X is missing fitting rows required by the model's in-bag indices."
            )
        rows = data[indices]
        path = estimator.decision_path(rows).tocsr()
        sizes = np.diff(path.indptr)
        if use_default:
            decisions = _tree_decisions(estimator, rows, sizes, scale, iforest.offset_)
        elif forest_scores is not None:
            decisions = forest_scores[indices]
        else:
            decisions = np.asarray(tree_score_function(iforest, k, rows), dtype=float)
            if decisions.shape != (len(rows),) or not np.isfinite(decisions).all():
                raise ValueError(
                    "tree_score_function must return one finite score per in-bag row."
                )
        groups = (decisions < 0, decisions > 0)
        if not all(mask.any() for mask in groups):
            continue
        used += 1
        depths = sizes - 1
        weights = np.divide(1.0, depths, out=np.zeros(len(rows)), where=depths > 0)
        for group, mask in enumerate(groups):
            part, occurrence = _group_contributions(
                path, weights, estimator.tree_, mask, n_features, adjust_iic
            )
            cfi[group] += part
            counts[group] += occurrence

    gfi = np.divide(cfi, counts, out=np.zeros_like(cfi), where=counts > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = gfi[0] / gfi[1]
    status = np.where(
        np.isnan(scores),
        "undefined",
        np.where(np.isposinf(scores), "positive_infinity", "finite"),
    )
    return DiffiResult(
        scores=scores,
        cfi_out=cfi[0],
        cfi_in=cfi[1],
        count_out=counts[0],
        count_in=counts[1],
        gfi_out=gfi[0],
        gfi_in=gfi[1],
        status=status,
        grouping=grouping,
        trees_used=used,
        trees_skipped=len(iforest.estimators_) - used,
        elapsed_time=perf_counter() - start,
    )


def original_diffi_importance(
    iforest: IsolationForest,
    X: np.ndarray,
    adjust_iic: bool = True,
    tree_score_function: TreeScorer | None = None,
    *,
    grouping: Grouping = "tree",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Legacy return signature: (scores, raw CFI out, raw CFI in, seconds)."""
    result = compute_diffi_details(
        iforest, X, adjust_iic, tree_score_function, grouping=grouping
    )
    return result.scores, result.cfi_out, result.cfi_in, result.elapsed_time


def diffi_ib(
    iforest: IsolationForest,
    X: np.ndarray,
    adjust_iic: bool = True,
    tree_score_function: TreeScorer | None = None,
    *,
    grouping: Grouping = "tree",
) -> tuple[np.ndarray, float]:
    """Legacy return signature: (scores, seconds)."""
    result = compute_diffi_details(
        iforest, X, adjust_iic, tree_score_function, grouping=grouping
    )
    return result.scores, result.elapsed_time


def local_diffi(iforest: IsolationForest, x: np.ndarray) -> tuple[np.ndarray, float]:
    """Local DIFFI for one observation; returns (feature scores, seconds)."""
    start = perf_counter()
    row = _validated_matrix(iforest, np.asarray(x).reshape(1, -1))
    _require_full_feature_order(iforest)
    p = row.shape[1]
    cfi = np.zeros(p)
    counts = np.zeros(p, dtype=np.int64)
    max_depth = int(np.ceil(np.log2(iforest.max_samples_)))
    for estimator in iforest.estimators_:
        path = estimator.decision_path(row).indices
        depth = len(path) - 1
        if depth <= 0 or max_depth <= 0:
            continue
        features = estimator.tree_.feature[path]
        occurrences = np.bincount(features[features >= 0], minlength=p)
        cfi += occurrences * (1.0 / depth - 1.0 / max_depth)
        counts += occurrences
    values = np.divide(cfi, counts, out=np.zeros_like(cfi), where=counts > 0)
    return values, perf_counter() - start
