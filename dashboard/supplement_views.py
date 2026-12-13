"""Business-page views of saved statistics; these do not run agent inference."""
import json

import plotly.express as px
from dashboard.i18n import st


def offline_header(folder, title, cohort=False):
    st.divider()
    st.subheader(title)
    path = folder / 'supplement' / 'evidence.json'
    if not path.exists():
        st.info('尚未生成补强统计，请先运行 traditional_analysis/run_supplement.py。')
        return False
    try:
        evidence = json.loads(path.read_text())
    except (ValueError, OSError):
        st.warning('离线统计的范围记录无法读取，请重新生成补强结果。')
        return False
    first = evidence['cohort_history_start'] if cohort else evidence['window_start']
    st.info(f"离线统计结果 · {first} 至 {evidence['window_end']} · 全部地区和品类。"
            '不随顶部日期、州和品类筛选改变；下方控件仅筛选本组离线结果。')
    st.caption('本区展示统计工具计算的证据；可在“六角色分析”输入问题，由主管按规则选择子Agent并按需生成建议，全程不调用大模型。')
    return True


def customer_view(folder, result, chart, download):
    if not offline_header(folder, '首购队列 · 30/60/90天累计复购', cohort=True):
        return
    table = result('supplement/cohort_retention.csv')
    if table is None:
        return
    horizon = st.radio('队列随访天数', [30, 60, 90], horizontal=True, key='cohort_horizon')
    selected = table.loc[table.horizon_days.eq(horizon)].copy()
    complete = selected.loc[selected.fully_observed.eq(True)].copy()
    customers = complete.eligible_customers.sum()
    repeat = complete.repeat_customers.sum()
    a, b, c = st.columns(3)
    a.metric('完整随访队列客户', f'{customers:,.0f}')
    b.metric(f'{horizon}天内复购客户', f'{repeat:,.0f}')
    c.metric('完整队列累计复购率', f'{repeat/customers:.2%}' if customers else '—')
    minimum = 30
    sufficient = complete.loc[complete.eligible_customers.ge(minimum)].copy()
    sparse = complete.loc[complete.eligible_customers.lt(minimum)].copy()
    st.caption(f'主图仅展示至少{minimum}名完整随访客户的月份；顶部汇总包含全部完整随访队列。')
    if not sufficient.empty:
        sufficient['上界差'] = sufficient.ci95_high-sufficient.cumulative_repeat_rate
        sufficient['下界差'] = sufficient.cumulative_repeat_rate-sufficient.ci95_low
        fig = px.line(sufficient, x='cohort', y='cumulative_repeat_rate', markers=True,
            error_y='上界差', error_y_minus='下界差',
            hover_data=['eligible_customers', 'repeat_customers', 'ci95_low', 'ci95_high'],
            labels={'cohort': '首次购买月份', 'cumulative_repeat_rate': '累计复购率',
                    'eligible_customers': '完整随访客户数', 'repeat_customers': '复购客户数',
                    'ci95_low': '95%下界', 'ci95_high': '95%上界'})
        fig.update_yaxes(tickformat='.1%', rangemode='tozero')
        chart(fig, 'customer_cohort_curve', height=320)
    else:
        st.info(f'当前随访跨度没有至少{minimum}名客户的完整队列，暂不绘制主图。')
    st.caption('误差线为Wilson95%区间。首购是数据内首次有效销售；同日第二单也算复购。'
               '整个月具备完整随访才展示比率；这不是周期活跃留存，也不是流失概率。')
    if not sparse.empty:
        st.write(f'小样本月份（少于{minimum}名客户，单独展示）')
        st.caption('这些月份不进入主图；例如只有1名客户且发生复购，比例就是100%，不能据此判断整个月的客户忠诚度。')
        small = sparse[['cohort', 'eligible_customers', 'repeat_customers',
                        'cumulative_repeat_rate', 'ci95_low', 'ci95_high']].rename(columns={
            'cohort': '首购月份', 'eligible_customers': '完整随访客户数', 'repeat_customers': '复购客户数',
            'cumulative_repeat_rate': '累计复购率', 'ci95_low': '95%下界', 'ci95_high': '95%上界'})
        for column in ['累计复购率', '95%下界', '95%上界']:
            small[column] = small[column].map(lambda value: f'{value:.2%}')
        st.dataframe(small, hide_index=True, width='stretch')
    if st.checkbox('只显示完整随访队列', value=True, key='cohort_complete_only'):
        selected = selected.loc[selected.fully_observed.eq(True)]
    display = selected.rename(columns={'cohort': '首购月份', 'horizon_days': '随访天数',
        'customers': '队列客户数', 'eligible_customers': '具备完整随访客户数',
        'repeat_customers': '随访内复购客户数', 'fully_observed': '整队列随访完整',
        'cumulative_repeat_rate': '累计复购率', 'ci95_low': '95%下界', 'ci95_high': '95%上界',
        'observation_end': '观察截止日'})
    display['展示说明'] = selected.fully_observed.map({True: '主图展示', False: '随访不足'})
    display.loc[selected.fully_observed.eq(True) & selected.eligible_customers.lt(minimum), '展示说明'] = '小样本，单独展示'
    st.dataframe(display, hide_index=True, width='stretch')
    download(display, 'customer_cohort_retention.csv')


def satisfaction_view(folder, result, chart, download):
    if not offline_header(folder, '满意度分层 · 样本量与置信区间'):
        return
    table = result('supplement/satisfaction_uncertainty.csv')
    if table is None:
        return
    a, b, c = st.columns(3)
    with a:
        dimension = st.selectbox('满意度分层维度', ['总体', '客户州', '商品品类'], key='satisfaction_dimension')
    with b:
        delivery = st.selectbox('配送分组', ['合计', '准时', '延误', '配送未知'], key='satisfaction_delivery')
    with c:
        minimum = st.number_input('最少有效样本数', min_value=0, value=0, key='satisfaction_minimum')
    metric = st.radio('分层比较指标', ['差评率（1–2星）', '配送延误率'], horizontal=True, key='satisfaction_metric')
    negative = metric == '差评率（1–2星）'
    rate = 'low_review_rate' if negative else 'late_rate'
    prefix = 'low_review' if negative else 'late'
    denominator = 'reviewed_orders' if negative else 'valid_delivery_orders'
    selected = table.loc[table.dimension.eq({'总体': 'overall', '客户州': 'customer_state', '商品品类': 'category'}[dimension])
        & table.delivery_group.eq({'合计': 'all', '准时': 'on_time', '延误': 'late', '配送未知': 'unknown'}[delivery])
        & table[denominator].ge(minimum)].sort_values(rate, ascending=False).copy()
    # Keep sparse rows visible in the table; chart ranking requires at least 30.
    view = selected.loc[selected[denominator].ge(max(30, minimum))].head(15).sort_values(rate).copy()
    if not view.empty:
        view['上界差'] = view[prefix+'_ci95_high']-view[rate]
        view['下界差'] = view[rate]-view[prefix+'_ci95_low']
        view['分组'] = view.group.replace({'all': '总体'})
        fig = px.bar(view, x=rate, y='分组', orientation='h', error_x='上界差', error_x_minus='下界差',
            hover_data=['orders', 'reviewed_orders', 'valid_delivery_orders'],
            labels={rate: metric, 'orders': '订单数', 'reviewed_orders': '有评分订单',
                    'valid_delivery_orders': '有效配送订单'})
        fig.update_xaxes(tickformat='.0%')
        chart(fig, 'satisfaction_interval_comparison', height=360)
    else:
        st.info('当前分组没有至少30个有效样本的记录，暂不绘制比例排名；下表保留满足筛选条件的记录。')
    st.caption('误差线为Wilson95%区间。差评率分母为有1–5星评分的订单；延误率分母为有效配送订单。'
               '图中至少30个有效样本，完整表保留小样本提示；合计和配送分层行不能相加。关联不证明因果。')
    display = selected.drop(columns='dimension').rename(columns={'group': '分组', 'delivery_group': '配送分组',
        'orders': '订单数', 'reviewed_orders': '有评分订单', 'unreviewed_orders': '缺评订单',
        'mean_review_score': '平均评分', 'low_review_orders': '差评订单', 'low_review_rate': '差评率',
        'low_review_ci95_low': '差评率95%下界', 'low_review_ci95_high': '差评率95%上界',
        'valid_delivery_orders': '有效配送订单', 'late_orders': '延误订单', 'late_rate': '延误率',
        'late_ci95_low': '延误率95%下界', 'late_ci95_high': '延误率95%上界',
        'small_review_sample': '评分样本少于30', 'small_delivery_sample': '配送样本少于30'})
    display['配送分组'] = display['配送分组'].replace({'all': '合计', 'late': '延误', 'on_time': '准时', 'unknown': '未知'})
    display['分组'] = display['分组'].replace({'all': '总体'})
    st.dataframe(display, hide_index=True, width='stretch')
    download(display, 'satisfaction_stratified_intervals.csv')


def forecast_view(folder, result, chart, download):
    if not offline_header(folder, '预测诊断与分层异常'):
        return
    horizons, intervals, calendar, anomalies = st.tabs(['跨度与时间误差', '预测区间与覆盖', '日历覆盖', '州与品类异常'])
    with horizons:
        table = result('supplement/forecast_horizon_metrics.csv')
        if table is not None:
            split = st.radio('误差评估窗口', ['test', 'validation'], horizontal=True, key='forecast_error_split',
                             format_func=lambda value: '测试集' if value == 'test' else '验证集')
            view = table.loc[table.split.eq(split)]
            metric = st.selectbox('预测误差指标', ['wape', 'mae_brl'], key='forecast_horizon_metric',
                                 format_func=lambda value: 'WAPE' if value == 'wape' else 'MAE（BRL）')
            chart(px.line(view, x='horizon_day', y=metric, color='model', markers=True,
                labels={'horizon_day': '预测跨度（天）', 'model': '模型', 'wape': 'WAPE', 'mae_brl': 'MAE（BRL）'}),
                'forecast_horizon_errors', height=300)
            st.dataframe(view, hide_index=True, width='stretch')
            download(view, 'forecast_horizon_errors.csv')
        period = result('supplement/forecast_period_metrics.csv')
        if period is not None:
            st.write('选定模型的测试误差：月份与星期')
            st.caption('星期0为周一、6为周日；仅56天测试，不能据此验证年度季节性。')
            st.dataframe(period, hide_index=True, width='stretch')
            download(period, 'forecast_time_errors.csv')
    with intervals:
        future = result('supplement/forecast_intervals.csv')
        coverage = result('supplement/forecast_interval_coverage.csv')
        test = result('supplement/forecast_interval_test.csv')
        if future is not None:
            fig = px.line(future, x='date', y='predicted_brl', markers=True,
                          labels={'date': '历史预测日期', 'predicted_brl': '日销售额 BRL'})
            supported = future.loc[future.interval_status.eq('validation_calibrated')]
            fig.add_scatter(x=supported.date, y=supported.upper_brl, mode='lines', name='90%经验区间上界', line={'width': 0})
            fig.add_scatter(x=supported.date, y=supported.lower_brl, mode='lines', name='90%经验区间下界',
                            fill='tonexty', fillcolor='rgba(71,199,203,.22)', line={'width': 0})
            chart(fig, 'forecast_interval_band', height=320)
            cutoff = str(future.historical_cutoff.iloc[0])[:10] if not future.empty else '结果文件记录日'
            st.caption(f'截止{cutoff}的历史预测。仅验证过的1–7天展示区间，8–28天区间留空；'
                       '名义90%区间只用验证集残差校准，选模与校准共用验证集，时序非独立，没有覆盖率保证。')
            st.dataframe(future, hide_index=True, width='stretch')
            download(future, 'forecast_future_intervals.csv')
        if coverage is not None:
            st.write('测试区间的覆盖率与宽度')
            st.caption('高覆盖率可能来自较宽区间，请同时检查平均区间宽度；各跨度只有8个测试点。')
            st.dataframe(coverage, hide_index=True, width='stretch')
            download(coverage, 'forecast_test_coverage.csv')
        if test is not None:
            with st.expander('逐日测试区间与实际值'):
                st.dataframe(test, hide_index=True, width='stretch')
                download(test, 'forecast_test_intervals.csv')
    with calendar:
        table = result('supplement/forecast_calendar_coverage.csv')
        if table is not None:
            st.caption('月销售额为每日商品销售额之和；日均按日历天数计算，包含零销售日。'
                       '无订单日期无法单独区分真实无销售与采集缺失。')
            st.dataframe(table, hide_index=True, width='stretch')
            download(table, 'forecast_calendar_coverage.csv')
    with anomalies:
        table = result('supplement/segmented_anomalies.csv')
        if table is not None:
            dimension = st.radio('异常定位维度', ['客户州', '商品品类'], horizontal=True, key='anomaly_dimension')
            view = table.loc[table.dimension.eq('customer_state' if dimension == '客户州' else 'category')]
            group = st.selectbox('异常定位分组', ['全部']+sorted(view.group.unique()), key='anomaly_group')
            if group != '全部':
                view = view.loc[view.group.eq(group)]
                chart(px.line(view, x='month', y='sales_brl', markers=True,
                    labels={'month': '月份', 'sales_brl': '商品销售额 BRL'}), 'anomaly_group_history', height=280)
            only = st.checkbox('只看下降候选', value=True, key='anomaly_declines_only')
            st.caption('前6个月与当月每月均至少30单、MAD大于0才评分；无法评分不等于正常。'
                       '下降候选只是统计筛查，尚未经过Agent调查或误报评估。'
                       '订单量与单均金额的变化分解是算术恒等式，不是因果效应；品类订单数不能相加。')
            if only:
                view = view.loc[view.decline_alert.eq(True)]
            st.dataframe(view, hide_index=True, width='stretch')
            download(view, 'segmented_anomalies_view.csv')
