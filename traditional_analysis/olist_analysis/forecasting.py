"""Daily sales: expanding-window, genuinely recursive 7-day backtests on CPU.
Monthly history is too short for a meaningful tree comparison; use daily labels.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

MODEL_NAMES = ['seasonal_naive_7', 'mean_last_28', 'random_forest', 'xgboost']


def daily_sales(orders, start='2017-01', end='2018-07'):
    first = pd.Period(start, freq='M').start_time
    last = pd.Period(end, freq='M').end_time.normalize()
    dates = orders.loc[orders['valid_sales'], 'purchase_date'].dropna()
    if dates.empty or first > last:
        raise ValueError('没有有效销售日期或建模时间窗口不合理')
    # Match the conservative monthly window used elsewhere; no silent extrapolated zeros.
    if first.to_period('M') <= dates.min().to_period('M') or last.to_period('M') >= dates.max().to_period('M'):
        raise ValueError('日销售建模窗口必须位于已送达销售首尾月份之间')
    values = orders.loc[orders['valid_sales']].groupby('purchase_date')['merchandise_value'].sum()
    return values.reindex(pd.date_range(first, last, freq='D'), fill_value=0.).rename('sales_brl')


def features(series, epoch=None):
    """Row at day t uses strictly earlier sales plus known calendar information."""
    if epoch is None:
        epoch = series.index.min()
    frame = pd.DataFrame(index=series.index)
    for lag in [1, 7, 14, 28]:
        frame[f'lag_{lag}'] = series.shift(lag)
    past = series.shift(1)
    frame['mean_7'] = past.rolling(7).mean()
    frame['mean_28'] = past.rolling(28).mean()
    frame['std_7'] = past.rolling(7).std()
    frame['day_of_week'] = frame.index.dayofweek
    frame['weekend'] = (frame.index.dayofweek >= 5).astype(int)
    frame['month_sin'] = np.sin(2*np.pi*frame.index.month/12)
    frame['month_cos'] = np.cos(2*np.pi*frame.index.month/12)
    frame['trend_day'] = (frame.index - epoch).days
    return frame


def make_regressor(name):
    if name == 'random_forest':
        return RandomForestRegressor(n_estimators=120, max_depth=8, min_samples_leaf=3,
                                      n_jobs=2, random_state=42)
    if name == 'xgboost':
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=160, max_depth=3, learning_rate=0.04,
                            subsample=0.9, colsample_bytree=0.9, reg_lambda=5.,
                            objective='reg:squarederror', tree_method='hist',
                            n_jobs=2, random_state=42)
    raise ValueError(f'Unknown regressor: {name}')


def fit_regressor(history, name):
    if name in ['seasonal_naive_7', 'mean_last_28']:
        return None
    x = features(history).dropna()
    if len(x) < 30:
        raise ValueError('有效滞后特征训练样本不足30天')
    model = make_regressor(name)
    with threadpool_limits(limits=2):
        model.fit(x, history.loc[x.index])
    return model


def recursive_predict(history, name, model, horizon):
    """Append predictions, never actual future sales, within each forecast block."""
    if len(history) < 28 or horizon < 1:
        raise ValueError('预测需要至少28天历史和正的预测跨度')
    path = history.copy().astype(float)
    predictions = []
    for _ in range(horizon):
        day = path.index[-1] + pd.Timedelta(days=1)
        if name == 'seasonal_naive_7':
            value = path.iloc[-7]
        elif name == 'mean_last_28':
            value = path.iloc[-28:].mean()
        else:
            probe = pd.concat([path, pd.Series([np.nan], index=[day])])
            x = features(probe, epoch=history.index.min()).iloc[[-1]]
            value = model.predict(x)[0]
        value = max(0., float(value))
        predictions.append({'date': day, 'predicted_brl': value})
        path.loc[day] = value
    return pd.DataFrame(predictions)


def rolling_backtest(series, validation_days=28, test_days=56, block_days=7, names=None):
    if min(validation_days, test_days, block_days) < 1:
        raise ValueError('验证、测试及预测块长度必须为正')
    if len(series) < 90 + validation_days + test_days:
        raise ValueError('日序列过短：需要至少90天初始训练，以及验证和测试窗口')
    names = MODEL_NAMES if names is None else names
    rows = []
    # Keep validation/test block boundaries separate, even for custom window sizes.
    for split, start, stop in [('validation', len(series)-test_days-validation_days, len(series)-test_days),
                              ('test', len(series)-test_days, len(series))]:
        for origin in range(start, stop, block_days):
            history = series.iloc[:origin]
            horizon = min(block_days, stop-origin)
            for name in names:
                clock = perf_counter()
                model = fit_regressor(history, name)
                predicted = recursive_predict(history, name, model, horizon)
                seconds = perf_counter()-clock
                for step, row in enumerate(predicted.itertuples(), start=1):
                    rows.append({'split': split, 'model': name, 'origin': series.index[origin],
                                 'training_end': history.index[-1], 'date': row.date, 'horizon_day': step,
                                 'actual_brl': series.loc[row.date], 'predicted_brl': row.predicted_brl,
                                 'block_fit_predict_seconds': seconds})
    result = pd.DataFrame(rows)
    result['absolute_error_brl'] = (result['actual_brl']-result['predicted_brl']).abs()
    result['squared_error'] = (result['actual_brl']-result['predicted_brl'])**2
    return result


def forecast_metrics(backtest):
    result = backtest.groupby(['split', 'model']).agg(
        days=('date', 'size'), mae_brl=('absolute_error_brl', 'mean'),
        mse=('squared_error', 'mean'), total_absolute_error=('absolute_error_brl', 'sum'),
        actual_total_brl=('actual_brl', 'sum')).reset_index()
    result['rmse_brl'] = np.sqrt(result['mse'])
    result['wape'] = result['total_absolute_error'] / result['actual_total_brl'].replace(0, np.nan)
    # Block seconds occur on every prediction row; count each fitted block only once.
    timing = backtest.drop_duplicates(['split', 'model', 'origin']).groupby(['split', 'model'])[
        'block_fit_predict_seconds'].sum().rename('fit_predict_seconds').reset_index()
    return result.merge(timing, on=['split', 'model']).sort_values(['split', 'wape'])


def analyze_ml_forecast(orders, start='2017-01', end='2018-07', artifact_dir=None):
    series = daily_sales(orders, start, end)
    backtest = rolling_backtest(series)
    metrics = forecast_metrics(backtest)
    chosen = metrics.loc[metrics['split'].eq('validation')].sort_values('wape')['model'].iloc[0]
    metrics['selected'] = metrics['model'].eq(chosen)
    future, importance, fitted = [], [], {}
    for name in MODEL_NAMES:
        model = fit_regressor(series, name)
        fitted[name] = model
        prediction = recursive_predict(series, name, model, 28)
        prediction['model'] = name
        prediction['selected'] = name == chosen
        future.append(prediction)
        if model is not None:
            importance.extend({'model': name, 'feature': col, 'importance': value}
                              for col, value in zip(features(series).columns, model.feature_importances_))
    config = pd.DataFrame([{'training_start': series.index.min(), 'training_end': series.index[-1],
        'validation_days': 28, 'test_days': 56, 'recursive_horizon_days': 7,
        'refit_every_days': 7, 'future_horizon_days': 28, 'selected_model': chosen,
        'selection_metric': 'validation_wape'}])
    if artifact_dir is not None:
        import joblib
        folder = Path(artifact_dir)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump({'model': fitted[chosen], 'model_name': chosen, 'history': series,
                     'feature_columns': features(series).columns.tolist()}, folder / 'forecast_selected.joblib')
    return {'daily_sales': series.rename_axis('date').reset_index(),
            'ml_forecast_backtest': backtest, 'ml_forecast_metrics': metrics,
            'ml_forecast': pd.concat(future, ignore_index=True),
            'ml_forecast_feature_importance': pd.DataFrame(importance),
            'ml_forecast_config': config}
