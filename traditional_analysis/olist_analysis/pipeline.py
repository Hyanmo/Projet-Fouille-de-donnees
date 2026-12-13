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
    for name, title in [('textcnn', 'TextCNN'), ('gru', 'GRU')]:
        history = results.get(f'sentiment_{name}_history', pd.DataFrame())
        if history.empty:
            continue
        history = history.loc[history['stage'].eq('validation')]
        chosen_epoch = results[f'sentiment_{name}_config'].iloc[0]['selected_epochs']
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(history['epoch'], history['training_loss'], marker='o')
        axes[0].set_title(f'{title} training loss')
        axes[1].plot(history['epoch'], history['validation_macro_f1'], marker='o')
        axes[1].set_title(f'{title} validation Macro F1')
        for ax in axes:
            ax.axvline(chosen_epoch, color='red', linestyle='--', label='Chosen epoch')
            ax.set_xlabel('Epoch')
            ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f'sentiment_{name}_training.png', dpi=150)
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
    print('Training text classifiers: logistic regression, SVM, MLP, TextCNN, GRU...', flush=True)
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
    s = results['sales_summary'].iloc[0]
    lines = ['# Olist 传统分析结果', '',
        f"- 有效已送达订单：{int(s['orders']):,}。",
        f"- 商品销售额：R$ {s['merchandise_value_brl']:,.2f}（不含运费）。",
        f"- 平均订单商品金额：R$ {s['average_order_value_brl']:,.2f}。",
        f"- 运费合计：R$ {s['freight_value_brl']:,.2f}。",
        f"- 购买日期范围：{s['first_purchase']} 至 {s['last_purchase']}。", '']
    cat = results['category_sales']
    if not cat.empty:
        first = cat.iloc[0]
        lines.append(f"- 销售额最高类别：{first['category']}，R$ {first['merchandise_value_brl']:,.2f}。")
    if not customer_summary.empty:
        c = customer_summary.iloc[0]
        lines.append(f"- 观察期内客户复购率：{c['repeat_customer_rate']:.2%}；不是未来流失概率。")
    delivery = results['delivery_satisfaction']
    if not delivery.empty:
        late = delivery.loc[delivery['delivery_group'].eq('late'), 'orders'].sum()
        lines.append(f'- 有有效配送日期的已送达订单中，延误率为 {late / delivery["orders"].sum():.2%}。')
        for row in delivery.itertuples():
            lines.append(f'- {row.delivery_group}：{row.orders:,} 笔订单，'
                         f'{row.reviewed_orders:,} 笔有评分，平均评分 {row.mean_review_score:.2f}。')
    lines += ['', '## 方法、限制与待确认事项', '',
        '- 销售口径：已送达、购买日期有效、商品价格和运费完整且非负的订单；取消订单不计入。',
        '- 金额单位为巴西雷亚尔 BRL。商品销售额、运费和支付额分别统计，不代表利润。',
        '- 支付先按订单汇总，评价按最近记录取一条，避免多对多连接放大金额。',
        '- 类别订单数跨类别不可相加；一个订单可以涉及多个类别。',
        '- 评分比较仅使用有评分的订单；配送比较排除缺失或不合理日期。相关不代表因果。',
        '- RFM 使用 customer_unique_id，以全部订单最后购买日的次日为观察日。',
        '- 留存关联：仅纳入首购后至少有90天观察期的客户，比较首单配送/评分组的90天复购率；仅为描述性关联。',
        '- 客户分组采用明确阈值：最近90天购买、至少2单为近期复购；超过180天为不活跃。',
        f'- 默认建模窗口：{model_start} 至 {model_end}；额外排除已送达销售首尾月份及其外侧月份。完整历史仍保留。',
        '- 2016年启动期稀疏、2018年尾部缺少已送达销售，不应直接作为正常月份建模；窗口可通过命令行调整。',
        '- 内部月份缺失按零填补前仍需确认数据覆盖。',
        '- 已送达订单口径可能导致数据尾部销售偏低；完整月份也不保证已消除截尾偏差。',
        '- 预测比较使用最后3个月的逐月向前验证，不能视为可靠的长期预测。',
        '- 原月度预测仍使用最近3个月均值；新增日级随机森林和XGBoost实验，不能直接比较日级与月级误差。',
        '- 日级实验：前段训练，接着28天验证、最后56天测试；每7天重训，对随后7天递归预测，块内只追加预测值。',
        '- 日级模型用验证集WAPE选择，测试集不参与选择。测试期后续预测原点允许使用当时已发生的测试历史。',
        '- 未来28天结果以建模窗口末日为起点，是历史回溯实验，不是对当前现实销售的预测。',
        '- 异常采用前6个月中位数和MAD；不足6个月或MAD为零时不评分，不标异常不代表正常。',
        f'- 评论情感分析状态：{sentiment_status}',
        '- 评论原文及客户标识只保存在本地；分享报告时请按需要移除逐条明细。',
        '', '## 输出', '',
        '- CSV：指标、排名、RFM、满意度、异常、预测验证、数据质量与字段字典。',
        '- figures/：销售、地区、类别、评分、配送满意度和预测图。',
        '- 当前阶段不含 CrewAI、MCP 或聊天界面。', '']
    if not metrics.empty:
        lines += ['## 预测验证（BRL）', '']
        for row in metrics.itertuples():
            lines.append(f'- {row.model}：MAE={row.mae_brl:,.2f}，RMSE={row.rmse_brl:,.2f}，WAPE={row.wape:.2%}。')
    if 'sentiment_model_comparison' in results:
        lines += ['', '## 情感分类模型比较（独立测试集）', '']
        chosen = results['sentiment_baseline'].iloc[0]['selected_model']
        lines.append(f'- 验证集选择：{chosen}。选择标准为宏平均F1，避免只看多数类别。')
        for row in results['sentiment_model_comparison'].itertuples():
            status = '按验证集选定轮数训练' if row.model in ('textcnn', 'gru') else str(row.converged)
            lines.append(f'- {row.model}：Accuracy={row.accuracy:.2%}，宏平均F1={row.macro_f1:.4f}，训练用时={row.fit_seconds:.1f}秒，收敛状态={status}。')
        lines.append('- 不同模型在相同日期集合上比较；MLP为32单元隐藏层；TextCNN使用32维词向量及3/4/5词卷积窗口；GRU使用32维词向量和32维循环隐藏状态，排除填充内容。全部CPU训练，词表只在训练数据拟合。')
        lines.append('- TextCNN和GRU分别用验证集选训练轮数，再以前80%数据重训；converged为空表示不适用，epochs给出重训轮数。')
    lines += ['', '## 日销售预测模型比较（独立测试期）', '']
    chosen_forecast = results['ml_forecast_config'].iloc[0]['selected_model']
    lines.append(f'- 验证集选择：{chosen_forecast}。所有模型使用相同测试日期和7天递归跨度。')
    for row in results['ml_forecast_metrics'].query("split == 'test'").itertuples():
        lines.append(f'- {row.model}：日级MAE=R$ {row.mae_brl:,.2f}，RMSE=R$ {row.rmse_brl:,.2f}，WAPE={row.wape:.2%}。')
    lines += ['- 日级特征包括销售滞后1/7/14/28天、过去7/28天均值、过去7天标准差和已知日历信息。',
              '- 树模型特征重要性仅表示模型使用情况，不代表因果关系；未做大范围超参数搜索。']
    (output / 'report_zh.md').write_text('\n'.join(lines), encoding='utf-8')
    return results, orders, items
