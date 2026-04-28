"""
Export all MMM results to a single consolidated CSV for Tableau Public.
Run after executing notebooks 02 and 04.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
import numpy as np

from src.mmm_utils import (
    CHANNEL_COLS, apply_transformations,
    calculate_roas, calculate_roi, optimize_budget, mape, rmse
)

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def run_model(df):
    adstock_params = {
        'tv_spend': 0.6, 'digital_spend': 0.3,
        'social_spend': 0.2, 'search_spend': 0.1, 'email_spend': 0.05,
    }
    sat_params = {col: {'alpha': 2.0, 'gamma': 0.5} for col in CHANNEL_COLS}

    trans = apply_transformations(df, adstock_params, sat_params)
    feature_cols = [c + '_transformed' for c in CHANNEL_COLS]

    X = pd.concat([trans[feature_cols], df[['price_index', 'competitor_spend']]], axis=1).fillna(0)
    woy = np.array([d.timetuple().tm_yday // 7 for d in df['date']])
    X['trend']  = np.linspace(0, 1, len(df))
    X['sin_52'] = np.sin(2 * np.pi * woy / 52)
    X['cos_52'] = np.cos(2 * np.pi * woy / 52)

    y = df['sales'].values
    scaler = StandardScaler().fit(X)
    model  = Ridge(alpha=1.0).fit(scaler.transform(X), y)
    y_pred = model.predict(scaler.transform(X))

    X_s = scaler.transform(X)
    contributions = {}
    for i, col in enumerate(feature_cols):
        ch = col.replace('_transformed', '')
        contributions[ch] = float(np.clip(model.coef_[i] * X_s[:, i], 0, None).sum())

    return y_pred, contributions, model, scaler, X


def build_tableau_export(df, y_pred, contributions):
    total_spend = {col: float(df[col].sum()) for col in CHANNEL_COLS}
    roas = calculate_roas(contributions, total_spend)
    roi  = calculate_roi(contributions, total_spend, revenue_per_unit=50)

    total_budget  = sum(total_spend.values())
    optimal_alloc = optimize_budget(roas, total_budget)

    labels = ['TV', 'Digital', 'Social', 'Search', 'Email']

    # -- Weekly timeseries table --
    weekly = df[['date'] + CHANNEL_COLS + ['sales', 'price_index', 'competitor_spend']].copy()
    weekly['predicted_sales'] = y_pred
    weekly['residual']        = df['sales'].values - y_pred
    weekly['total_spend']     = df[CHANNEL_COLS].sum(axis=1)
    weekly['year']            = df['date'].dt.year
    weekly['week']            = df['date'].dt.isocalendar().week.astype(int)
    weekly['month']           = df['date'].dt.month
    weekly['quarter']         = df['date'].dt.quarter

    for col in CHANNEL_COLS:
        weekly[f'{col}_roas']    = roas[col]
        weekly[f'{col}_roi_pct'] = roi[col]

    # -- Channel summary table --
    channel_summary = pd.DataFrame({
        'channel':        CHANNEL_COLS,
        'label':          labels,
        'total_spend':    [total_spend[c]   for c in CHANNEL_COLS],
        'contribution':   [contributions[c] for c in CHANNEL_COLS],
        'roas':           [roas[c]          for c in CHANNEL_COLS],
        'roi_pct':        [roi[c]           for c in CHANNEL_COLS],
        'current_pct':    [total_spend[c] / total_budget * 100      for c in CHANNEL_COLS],
        'optimal_spend':  [optimal_alloc[c]                         for c in CHANNEL_COLS],
        'optimal_pct':    [optimal_alloc[c] / total_budget * 100    for c in CHANNEL_COLS],
        'delta_spend':    [optimal_alloc[c] - total_spend[c]        for c in CHANNEL_COLS],
    }).round(4)

    model_perf = {
        'r2':         round(np.corrcoef(df['sales'].values, y_pred)[0, 1] ** 2, 4),
        'mape':       round(mape(df['sales'].values, y_pred), 4),
        'rmse':       round(rmse(df['sales'].values, y_pred), 4),
        'n_weeks':    len(df),
        'total_spend': round(total_budget, 2),
        'best_roas_channel': labels[int(np.argmax([roas[c] for c in CHANNEL_COLS]))],
        'best_roi_channel':  labels[int(np.argmax([roi[c]  for c in CHANNEL_COLS]))],
    }

    return weekly, channel_summary, model_perf


def main():
    data_path = Path(__file__).parent.parent / 'data' / 'marketing_data.csv'
    if not data_path.exists():
        print(f'Data file not found: {data_path}')
        print('Run notebooks/01_eda_visualization.ipynb first to generate marketing_data.csv')
        return

    df = pd.read_csv(data_path, parse_dates=['date'])
    print(f'Loaded {len(df)} weeks of data')

    y_pred, contributions, model, scaler, X = run_model(df)
    weekly, channel_summary, model_perf = build_tableau_export(df, y_pred, contributions)

    out_dir = Path(__file__).parent
    weekly.to_csv(out_dir / 'mmm_results.csv', index=False)
    channel_summary.to_csv(out_dir / 'channel_metrics.csv', index=False)
    pd.DataFrame([model_perf]).to_csv(out_dir / 'model_performance.csv', index=False)

    print('\nExported:')
    print(f'  {out_dir}/mmm_results.csv        ({len(weekly)} rows, {len(weekly.columns)} cols)')
    print(f'  {out_dir}/channel_metrics.csv    ({len(channel_summary)} channels)')
    print(f'  {out_dir}/model_performance.csv')
    print(f'\nModel Performance:')
    for k, v in model_perf.items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    main()
