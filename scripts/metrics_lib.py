"""
Full error-metric battery (standing program requirement, HANDOFF.md Section 4):
MAE, MSE, RMSE, R2, Adjusted R2, Explained Variance, MAPE, SMAPE, WMAPE, MPE,
MAAPE, MASE, RMSSE, RAE, RSE, NRMSE, NMAE, CV(RMSE), MSLE, RMSLE,
Median Absolute Error, Maximum Error, Mean Bias Error, Huber Loss,
Log-cosh Loss, Quantile/Pinball Loss (median, q=0.5).

Tc values are always >= 0 here (Tc == 0 rows were set aside in Step 3a as a
separate classification target, out of this regression task's scope), so
MSLE/RMSLE need no shift trick -- only predicted values are clipped at 0
before the log (a linear model can predict a negative Tc; documented here,
not silently handled).
"""
import numpy as np


def _naive_scale_mae(y_train):
    d = np.abs(np.diff(np.sort(y_train)))
    m = d.mean() if len(d) else np.nan
    return m if m > 0 else 1e-9


def _naive_scale_mse(y_train):
    d = np.diff(np.sort(y_train)) ** 2
    m = d.mean() if len(d) else np.nan
    return m if m > 0 else 1e-9


def compute_full_metrics(y_true, y_pred, y_train, n_features, eps=1e-6, huber_delta=1.0):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    resid = y_true - y_pred
    n = len(y_true)

    mae = np.mean(np.abs(resid))
    mse = np.mean(resid ** 2)
    rmse = np.sqrt(mse)
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    p = n_features
    adj_r2 = (1 - (1 - r2) * (n - 1) / (n - p - 1)) if (n - p - 1) > 0 and not np.isnan(r2) else np.nan
    explained_var = 1 - np.var(resid) / np.var(y_true) if np.var(y_true) > 0 else np.nan

    mape = np.mean(np.abs(resid) / (np.abs(y_true) + eps)) * 100
    smape = np.mean(2 * np.abs(resid) / (np.abs(y_true) + np.abs(y_pred) + eps)) * 100
    wmape = np.sum(np.abs(resid)) / (np.sum(np.abs(y_true)) + eps) * 100
    mpe = np.mean(resid / (y_true + eps)) * 100
    maaape = np.mean(np.arctan(np.abs(resid) / (np.abs(y_true) + eps)))

    mase = mae / _naive_scale_mae(y_train)
    rmsse = np.sqrt(mse / _naive_scale_mse(y_train))

    train_mean = y_train.mean()
    rae_denom = np.sum(np.abs(y_true - train_mean))
    rae = np.sum(np.abs(resid)) / rae_denom if rae_denom > 0 else np.nan
    rse_denom = np.sum((y_true - train_mean) ** 2)
    rse = ss_res / rse_denom if rse_denom > 0 else np.nan

    y_range = y_true.max() - y_true.min()
    nrmse = rmse / y_range if y_range > 0 else np.nan
    nmae = mae / y_range if y_range > 0 else np.nan
    cv_rmse = rmse / (y_true.mean() + eps) * 100

    y_pred_clip = np.clip(y_pred, 0, None)
    msle = np.mean((np.log1p(y_pred_clip) - np.log1p(y_true)) ** 2)
    rmsle = np.sqrt(msle)

    median_ae = np.median(np.abs(resid))
    max_error = np.max(np.abs(resid))
    mbe = np.mean(y_pred - y_true)

    abs_resid = np.abs(resid)
    huber = np.mean(np.where(abs_resid <= huber_delta,
                              0.5 * resid ** 2,
                              huber_delta * (abs_resid - 0.5 * huber_delta)))
    logcosh = np.mean(np.log(np.cosh(resid)))
    q = 0.5
    pinball = np.mean(np.maximum(q * resid, (q - 1) * resid))

    return {
        "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "Adjusted_R2": adj_r2,
        "Explained_Variance": explained_var, "MAPE": mape, "SMAPE": smape,
        "WMAPE": wmape, "MPE": mpe, "MAAPE": maaape, "MASE": mase, "RMSSE": rmsse,
        "RAE": rae, "RSE": rse, "NRMSE": nrmse, "NMAE": nmae, "CV_RMSE": cv_rmse,
        "MSLE": msle, "RMSLE": rmsle, "Median_AE": median_ae, "Max_Error": max_error,
        "Mean_Bias_Error": mbe, "Huber_Loss": huber, "Logcosh_Loss": logcosh,
        "Pinball_Loss_q50": pinball, "n": n,
    }
