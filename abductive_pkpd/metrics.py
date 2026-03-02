from __future__ import annotations

import math
from typing import Dict

import numpy as np

EPS = 1e-12


def rmse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def nrmse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    span = float(np.max(y_true) - np.min(y_true))
    return rmse(y_pred, y_true) / (span + EPS)


def gaussian_log_likelihood(y_pred: np.ndarray, y_true: np.ndarray, sigma: float) -> float:
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    residual = y_true - y_pred
    n = residual.size
    term = -0.5 * np.sum((residual / sigma) ** 2)
    norm = -n * math.log(sigma * math.sqrt(2.0 * math.pi))
    return float(term + norm)


def trajectory_fit_metrics(
    sim_times: np.ndarray,
    sim_values: np.ndarray,
    obs_times: np.ndarray,
    obs_values: np.ndarray,
    sigma: float,
) -> Dict[str, np.ndarray | float]:
    pred = np.interp(obs_times, sim_times, sim_values)
    residuals = pred - obs_values

    return {
        "pred": pred,
        "residuals": residuals,
        "rmse": rmse(pred, obs_values),
        "nrmse": nrmse(pred, obs_values),
        "log_likelihood": gaussian_log_likelihood(pred, obs_values, sigma=sigma),
    }


def confidence_score(mean_nrmse: float, mean_log_likelihood_per_point: float) -> float:
    nrmse_component = math.exp(-2.5 * max(mean_nrmse, 0.0))
    ll_component = math.exp(min(0.0, mean_log_likelihood_per_point + 1.0))
    score = 0.75 * nrmse_component + 0.25 * ll_component
    return float(np.clip(score, 0.0, 1.0))
