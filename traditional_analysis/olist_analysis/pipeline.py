"""CLI pipeline, CSV outputs, figures, and a concise evidence-based report."""
from pathlib import Path
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'olist-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'olist-cache'))
Path(os.environ['XDG_CACHE_HOME']).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .data import load_tables, prepare, DESCRIPTIONS
from .forecasting import analyze_ml_forecast
from .analysis import (sales_summary, grouped_sales, product_performance, compare_periods,
                       customer_analysis, satisfaction_analysis, monthly_series,
                       detect_anomalies, forecast_sales, loyalty_associations)


def make_charts(results, folder):
    folder.mkdir(parents=True, exist_ok=True)
    specifications = [
        ('monthly_series', 'month', 'sales_brl', 'Monthly merchandise sales (BRL); dataset edges may be incomplete', 'line'),
        ('category_sales', 'category', 'merchandise_value_brl', 'Top 15 categories by sales (BRL)', 'barh'),
        ('regional_sales', 'customer_state', 'merchandise_value_brl', 'Sales by state (BRL)', 'barh'),
        ('delivery_satisfaction', 'delivery_group', 'mean_review_score', 'Review score by delivery group', 'bar'),
        ('review_distribution', 'review_score', 'orders', 'Review score distribution', 'bar'),
    ]
    for key, x, y, title, kind in specifications:
        frame = results[key].copy()
        if frame.empty:
            continue
        if kind == 'barh':
            frame = frame.nlargest(15, y).sort_values(y)
        fig, ax = plt.subplots(figsize=(10, 5))
        if kind == 'line':
            ax.plot(frame[x].astype(str), frame[y], marker='o')
            ax.tick_params(axis='x', labelrotation=60)
        elif kind == 'barh':
            ax.barh(frame[x].astype(str), frame[y])
        else:
            ax.bar(frame[x].astype(str), frame[y])
        ax.set_title(title)
        ax.set_ylabel(y if kind != 'barh' else x)
        fig.tight_layout()
        fig.savefig(folder / f'{key}.png', dpi=150)
        plt.close(fig)
    forecast = results['forecast']
    if not forecast.empty:
        monthly = results['monthly_series']
        history = monthly.loc[~monthly.get('model_excluded', monthly['boundary_month'])]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(history['month'].astype(str), history['sales_brl'], marker='o', label='Historical sales')
        ax.plot(forecast['month'], forecast['predicted_sales_brl'], '--o', label='3-month mean baseline')
        ax.set_title('Sales baseline forecast (BRL); boundary months excluded')
        ax.tick_params(axis='x', labelrotation=60)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / 'forecast.png', dpi=150)
        plt.close(fig)



def make_model_charts(results, folder):
    comparison = results.get('sentiment_model_comparison', pd.DataFrame())
    if not comparison.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        x = range(len(comparison))
        ax.bar(x, comparison['macro_f1'], label='Macro F1')
        ax.set_xticks(list(x), comparison['model'], rotation=15)
        ax.set_ylim(0, 1)
        ax.set_title('Rating-derived sentiment: held-out test Macro F1')
        fig.tight_layout()
        fig.savefig(folder / 'sentiment_comparison.png', dpi=150)
        plt.close(fig)
    metrics = results['ml_forecast_metrics'].query("split == 'test'").sort_values('wape')
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(metrics['model'], metrics['wape'] * 100)
    ax.set_ylabel('WAPE (%) - lower is better')
    ax.set_title('Daily sales: held-out 56-day test, recursive 7-day forecasts')
    ax.tick_params(axis='x', labelrotation=15)
    fig.tight_layout()
    fig.savefig(folder / 'ml_forecast_comparison.png', dpi=150)
    plt.close(fig)
    backtest = results['ml_forecast_backtest'].query("split == 'test'").copy()
    backtest['date'] = pd.to_datetime(backtest['date'])
    fig, ax = plt.subplots(figsize=(11, 5))
    actual = backtest.drop_duplicates('date').sort_values('date')
    ax.plot(actual['date'], actual['actual_brl'], color='black', linewidth=2, label='Actual')
    for name, frame in backtest.groupby('model'):
        ax.plot(frame['date'], frame['predicted_brl'], alpha=0.8, label=name)
    ax.set_ylabel('Daily merchandise sales (BRL)')
    ax.set_title('Same test dates and recursive horizons for every model')
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(folder / 'ml_forecast_test.png', dpi=150)
    plt.close(fig)


def run(raw_dir, output_dir, model_start='2017-01', model_end='2018-07'):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables, quality = load_tables(raw_dir)
    orders, items, checks = prepare(tables)
    rfm, customer_summary = customer_analysis(orders)
    if pd.Period(model_start, freq='M') > pd.Period(model_end, freq='M'):
        raise ValueError('建模起始月份不能晚于结束月份')
    monthly = monthly_series(orders, model_start=model_start, model_end=model_end)
    backtest, metrics, forecast = forecast_sales(monthly)
    results = {
        'data_quality': pd.concat([quality, checks], ignore_index=True),
        'sales_summary': sales_summary(orders),
        'monthly_sales': grouped_sales(orders, 'purchase_month'),
        'regional_sales': grouped_sales(orders, 'customer_state'),
        'category_sales': product_performance(items),
        'product_sales': product_performance(items, 'product_id'),
        'seller_sales': product_performance(items, 'seller_id'),
        'rfm_customers': rfm, 'customer_summary': customer_summary,
        'loyalty_associations': loyalty_associations(orders),
        'monthly_series': monthly, 'anomalies': detect_anomalies(monthly),
        'forecast_backtest': backtest, 'forecast_metrics': metrics, 'forecast': forecast,
        **satisfaction_analysis(orders, items),
    }
    if not rfm.empty:
        results['customer_segments'] = rfm.groupby('segment').agg(
            customers=('customer_unique_id', 'size'), average_recency_days=('recency_days', 'mean'),
            average_frequency=('frequency', 'mean'), total_monetary_brl=('monetary_brl', 'sum')).reset_index()
    payments = tables['payments'].merge(orders[['order_id', 'valid_sales']], on='order_id', how='left', validate='many_to_one')
    results['payment_methods'] = payments.loc[payments['valid_sales'].eq(True)].groupby('payment_type').agg(
        payment_records=('payment_value', 'size'), orders=('order_id', 'nunique'),
        payment_value_brl=('payment_value', 'sum')).reset_index()
    # Compare latest two non-boundary months using their full calendar dates.
    periods = monthly.loc[~monthly['model_excluded'], 'month']
    if len(periods) >= 2:
        a, b = periods.iloc[-2], periods.iloc[-1]
        for group in ['category', 'customer_state']:
            results[f'period_comparison_{group}'] = compare_periods(
                orders, a.start_time, a.end_time, b.start_time, b.end_time, group, items)
    from .sentiment import analyze_sentiment
    print('Training text classifiers: logistic regression and linear SVM...', flush=True)
    sentiment_results, sentiment_status = analyze_sentiment(orders, artifact_dir=output / 'models')
    results.update(sentiment_results)
    print('Backtesting daily sales: baselines, Random Forest, XGBoost...', flush=True)
    results.update(analyze_ml_forecast(orders, start=model_start, end=model_end, artifact_dir=output / 'models'))
    for name, frame in results.items():
        frame.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')
    # Keep both grains available to notebooks and later MCP wrappers.
    orders.to_csv(output / 'orders_prepared.csv', index=False, encoding='utf-8-sig')
    items.to_csv(output / 'items_prepared.csv', index=False, encoding='utf-8-sig')
    dictionary = [{'table': name, 'column': col, 'dtype': str(frame[col].dtype),
                   'description_zh': DESCRIPTIONS.get(col, '待补充说明'),
                   'non_null': int(frame[col].notna().sum()), 'rows': len(frame)}
                  for name, frame in tables.items() for col in frame]
    pd.DataFrame(dictionary).to_csv(output / 'data_dictionary.csv', index=False, encoding='utf-8-sig')
    make_charts(results, output / 'figures')
    make_model_charts(results, output / 'figures')
    return results, orders, items
