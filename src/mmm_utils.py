import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize


CHANNEL_COLS = ["tv_spend", "digital_spend", "social_spend", "search_spend", "email_spend"]


def geometric_adstock(x, theta=0.5):
    adstocked = np.zeros_like(x, dtype=float)
    adstocked[0] = x[0]
    for i in range(1, len(x)):
        adstocked[i] = x[i] + theta * adstocked[i - 1]
    return adstocked


def hill_saturation(x, alpha=2.0, gamma=0.5):
    x_norm = x / x.max() if x.max() > 0 else x
    return x_norm**alpha / (x_norm**alpha + gamma**alpha)


def apply_transformations(df, adstock_params, saturation_params):
    transformed = {}
    for col in CHANNEL_COLS:
        theta  = adstock_params.get(col, 0.3)
        alpha  = saturation_params.get(col, {}).get("alpha", 2.0)
        gamma  = saturation_params.get(col, {}).get("gamma", 0.5)
        ads    = geometric_adstock(df[col].values, theta=theta)
        transformed[f"{col}_transformed"] = hill_saturation(ads, alpha=alpha, gamma=gamma)
    return pd.DataFrame(transformed, index=df.index)


def calculate_roas(contributions, spends):
    return {ch: contributions[ch] / spends[ch] for ch in contributions if spends[ch] > 0}


def calculate_roi(contributions, spends, revenue_per_unit=50):
    roi = {}
    for ch in contributions:
        revenue = contributions[ch] * revenue_per_unit
        profit  = revenue - spends[ch]
        roi[ch] = (profit / spends[ch]) * 100 if spends[ch] > 0 else 0
    return roi


def ab_test(control: np.ndarray, treatment: np.ndarray, alpha=0.05):
    t_stat, p_value = stats.ttest_ind(control, treatment)
    return {
        "t_statistic":    round(t_stat, 4),
        "p_value":        round(p_value, 4),
        "significant":    p_value < alpha,
        "effect_size":    round((treatment.mean() - control.mean()) / control.std(), 4),
        "control_mean":   round(control.mean(), 2),
        "treatment_mean": round(treatment.mean(), 2),
        "lift_pct":       round((treatment.mean() - control.mean()) / control.mean() * 100, 2),
    }


def optimize_budget(roas_dict, total_budget):
    channels   = list(roas_dict.keys())
    roas_vals  = np.array([roas_dict[c] for c in channels])
    allocation = (roas_vals / roas_vals.sum()) * total_budget
    return dict(zip(channels, allocation))


def mape(actual, predicted):
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))
