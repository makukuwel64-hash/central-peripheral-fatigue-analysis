"""Training-only state calibration for the current 23-subject/30-trial cohort.

Input is trial-local Early-referenced components, NOT precomputed global X.
No Z, angle, fitted trajectories or future trial length is used by this module.
ASC/DESC share a state coordinate fitted on both directions of TRAINING trials.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

COMPONENTS = ["MDF_loss", "RMS_gain", "R_loss"]
RAW = ["emg_mdf_20_200_hz", "emg_rms_mV", "r_robust_range_kohm"]
FEATURE_COLUMNS = [
    "subject_id",
    "sample_id",
    "segment_uid",
    "phase_short",
    *COMPONENTS,
    "CMC_response",
]


def subject_trial_weights(data: pd.DataFrame) -> np.ndarray:
    """Equal subjects; equal trials per subject; equal rows per trial."""
    n_rows = data.groupby(["subject_id", "sample_id"]).sample_id.transform("size")
    n_trials = (
        data[["subject_id", "sample_id"]].drop_duplicates().groupby("subject_id").size()
    )
    w = 1.0 / (n_rows.to_numpy(float) * data.subject_id.map(n_trials).to_numpy(float))
    return w / w.sum()


def weighted_median(values, weights) -> float:
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    order = np.argsort(values)
    x, w = values[order], weights[order]
    centers = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(0.5, centers, x))


def robust_location_scale(values, weights):
    center = weighted_median(values, weights)
    scale = 1.4826 * weighted_median(np.abs(values - center), weights)
    fallback = "weighted_MAD"
    if not np.isfinite(scale) or scale < 1e-9:
        q25, q75 = np.quantile(values, [0.25, 0.75])
        scale, fallback = (q75 - q25) / 1.349, "training_IQR"
    if not np.isfinite(scale) or scale < 1e-9:
        scale, fallback = 1.0, "constant_scale_1"
    return float(center), float(scale), fallback


def local_components(data: pd.DataFrame):
    """Use ONLY the first two cycles of the SAME trial and direction as baseline.

    This is a declared individual calibration, not population fitting. Rows 1/2
    are retained for legacy retrospective comparison; cycle_index > 2 is marked
    as post-calibration. No eventual trial length is needed for these features.
    """
    data = data.copy()
    if not np.isfinite(data[RAW + ["beta_cmc_mean_debiased"]].to_numpy(float)).all():
        raise ValueError("Nonfinite raw feature")
    if (data[RAW] <= 0).any().any():
        raise ValueError("Nonpositive log input")
    for column in RAW:
        data["log_" + column] = np.log(data[column].to_numpy(float))
    data["cmc_fisher"] = np.arctanh(
        np.sqrt(np.clip(data.beta_cmc_mean_debiased.to_numpy(float), 0, 0.999999))
    )
    transformed = ["log_" + c for c in RAW] + ["cmc_fisher"]
    early = data[data.cycle_index.le(2)]
    counts = early.groupby(["sample_id", "phase_short"]).size()
    if len(counts) != 2 * data.sample_id.nunique() or not counts.eq(2).all():
        raise ValueError("Each trial/direction must have exactly two baseline rows")
    baseline = early.groupby(["subject_id", "sample_id", "phase_short"])[
        transformed
    ].median()
    baseline = baseline.add_suffix("_early").reset_index()
    data = data.merge(
        baseline,
        on=["subject_id", "sample_id", "phase_short"],
        how="left",
        validate="many_to_one",
    )
    for column, raw, sign in zip(COMPONENTS, RAW, [-1, 1, -1]):
        data[column] = sign * (data["log_" + raw] - data["log_" + raw + "_early"])
    data["CMC_response"] = data.cmc_fisher - data.cmc_fisher_early
    data["post_calibration"] = data.cycle_index.gt(2)
    return data, baseline


class TrainingState(BaseEstimator, TransformerMixin):
    """Fit robust X scaling and weighted PC1 exclusively on the supplied rows."""

    def fit(self, data, y=None):
        values = data[COMPONENTS].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite X components")
        w = subject_trial_weights(data)
        fitted = [robust_location_scale(values[:, j], w) for j in range(3)]
        self.centers_ = np.array([x[0] for x in fitted])
        self.scales_ = np.array([x[1] for x in fitted])
        self.fallbacks_ = [x[2] for x in fitted]
        standardized = (values - self.centers_) / self.scales_
        self.pca_mean_ = np.sum(standardized * w[:, None], axis=0)
        centered = standardized - self.pca_mean_
        covariance = (centered * w[:, None]).T @ centered
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        self.loading_ = eigenvectors[:, np.argmax(eigenvalues)]
        # Same prespecified sign convention as the original construction; no Z.
        if self.loading_.sum() < 0:
            self.loading_ = -self.loading_
        self.explained_variance_ratio_ = float(
            eigenvalues.max() / max(eigenvalues.sum(), 1e-12)
        )
        self.fit_subjects_ = sorted(data.subject_id.unique().tolist())
        self.fit_trials_ = sorted(data.sample_id.unique().tolist())
        self.fit_uids_ = sorted(data.segment_uid.tolist())
        self.n_fit_rows_ = len(data)
        return self

    def transform(self, data):
        values = data[COMPONENTS].to_numpy(float)
        x = ((values - self.centers_) / self.scales_ - self.pca_mean_) @ self.loading_
        result = np.column_stack([x, data.CMC_response.to_numpy(float)])
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite X/Y state")
        return result
