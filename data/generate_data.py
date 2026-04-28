import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def geometric_adstock(x, theta=0.5):
    adstocked = np.zeros_like(x, dtype=float)
    adstocked[0] = x[0]
    for i in range(1, len(x)):
        adstocked[i] = x[i] + theta * adstocked[i - 1]
    return adstocked


def hill_saturation(x, alpha=2.0, gamma=0.5):
    x_norm = x / x.max() if x.max() > 0 else x
    return x_norm**alpha / (x_norm**alpha + gamma**alpha)


def generate_mmm_data(n_weeks=156, seed=42):
    np.random.seed(seed)

    start_date = datetime(2022, 1, 3)
    dates = [start_date + timedelta(weeks=i) for i in range(n_weeks)]

    channels = {
        "tv_spend":      {"mean": 150, "std": 40, "adstock": 0.6,  "beta": 0.8},
        "digital_spend": {"mean": 80,  "std": 25, "adstock": 0.3,  "beta": 1.2},
        "social_spend":  {"mean": 50,  "std": 20, "adstock": 0.2,  "beta": 0.9},
        "search_spend":  {"mean": 60,  "std": 15, "adstock": 0.1,  "beta": 1.5},
        "email_spend":   {"mean": 20,  "std": 8,  "adstock": 0.05, "beta": 0.5},
    }

    df = pd.DataFrame({"date": dates})

    for channel, params in channels.items():
        spend = np.random.normal(params["mean"], params["std"], n_weeks)
        df[channel] = np.clip(spend, 0, None)

    week_of_year = np.array([d.timetuple().tm_yday // 7 for d in dates])
    seasonal    = 1 + 0.3 * np.sin(2 * np.pi * week_of_year / 52)
    trend       = np.linspace(500, 650, n_weeks)
    base_sales  = trend * seasonal

    media_contribution = np.zeros(n_weeks)
    for channel, params in channels.items():
        adstocked  = geometric_adstock(df[channel].values, theta=params["adstock"])
        saturated  = hill_saturation(adstocked)
        media_contribution += params["beta"] * saturated * 100

    noise      = np.random.normal(0, 30, n_weeks)
    df["sales"] = np.clip(base_sales + media_contribution + noise, 0, None)

    df["price_index"]       = np.random.normal(100, 5, n_weeks)
    df["competitor_spend"]  = np.clip(np.random.normal(200, 50, n_weeks), 0, None)

    return df, channels


if __name__ == "__main__":
    df, _ = generate_mmm_data()
    df.to_csv("data/marketing_data.csv", index=False)
    print(f"Generated {len(df)} weeks of data")
    print(df.describe())
