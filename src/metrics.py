"""Forecast accuracy metrics. WAPE is preferred over MAPE: it stays defined when demand is zero."""
import numpy as np


def wape(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.abs(y - f).sum() / max(np.abs(y).sum(), 1e-9))


def rmse(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.sqrt(np.mean((y - f) ** 2)))


def mae(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.mean(np.abs(y - f)))


def bias(y, f):
    """Positive = over-forecasting, as a share of total demand."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float((f - y).sum() / max(np.abs(y).sum(), 1e-9))


def conformal_quantile(abs_residuals, coverage=0.9):
    """Split-conformal half-width with the finite-sample correction."""
    r = np.sort(np.asarray(abs_residuals, float))
    k = min(int(np.ceil((len(r) + 1) * coverage)), len(r)) - 1
    return float(r[k])


def safety_stock(sigma_daily, lead_time_days, z):
    """Safety stock = z * sigma * sqrt(lead time), assuming independent daily errors."""
    return float(z * sigma_daily * np.sqrt(lead_time_days))
