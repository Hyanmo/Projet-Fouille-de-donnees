"""Launch with dashboard/start_dashboard.command from any working directory."""
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import pandas as pd
import plotly.express as px
from dashboard.i18n import st, translate
from traditional_analysis.olist_analysis.business_metrics import (load_dashboard_data, select_data, kpis, period_bounds,
    sales_trend, rankings, compare_groups, customer_segments, scenario)
from dashboard.supplement_views import customer_view, satisfaction_view, forecast_view

from dashboard.i18n import language_selector, localize_figure, display_frame, language

OUT = PROJECT_ROOT / 'traditional_analysis' / 'outputs'
st.set_page_config(page_title='Olist · 销售数据驾驶舱', page_icon='📊', layout='wide', initial_sidebar_state='collapsed')
language_selector()
st.markdown('''<style>
.block-container{padding:3rem 2rem 2rem;max-width:1360px}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{border-right:1px solid var(--st-border-color, currentColor)}
[data-testid="stMetric"]{background:var(--st-secondary-background-color, transparent);border:1px solid var(--st-border-color, transparent);border-radius:12px;padding:14px 16px}
[data-testid="stMetricValue"]{font-size:clamp(20px,2.3vw,34px)}
[data-testid="stPlotlyChart"]{border:1px solid var(--st-border-color, transparent);border-radius:12px;overflow:hidden}
.st-key-assistant_history{height:clamp(180px,55dvh,760px)!important}
[data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"]{gap:1rem}
h1,h2,h3{letter-spacing:-.03em}
@media(max-width:700px){.block-container{padding:3rem 1rem 1rem}}
</style>''', unsafe_allow_html=True)

@st.cache_data(show_spinner='正在读取真实订单与商品数据…')
def load_data(_signature):
    return load_dashboard_data(OUT)

@st.cache_data
def read_result(name, signature):
    return pd.read_csv(OUT / name)


def result(name):
    path = OUT / name
    if not path.exists():
        st.info(f'尚未生成结果：{name}。请运行相应分析脚本。')
        return None
    return read_result(name, path.stat().st_mtime_ns)


def money(value):
    return '—' if pd.isna(value) else f'R$ {value:,.2f}'


def percent(value):
    return '—' if pd.isna(value) else f'{value:.1%}'


def delta(current, previous, available):
    if not available or pd.isna(previous) or previous == 0:
        return None
    return f'{(current / previous - 1):+.1%}'


PALETTE = ['#365edc', '#168584', '#7c57b9', '#cb5a61', '#48815d', '#906128']


def chart(fig, key, height=225, selectable=None):
    fig = localize_figure(fig)
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Arial, sans-serif', size=14),
        margin=dict(l=12, r=16, t=22, b=14), height=height,
        colorway=PALETTE, legend=dict(orientation='h', y=-.2),
        hoverlabel=dict(font_size=14))
    if selectable:
        def apply_selection():
            points = st.session_state[key].selection.points
            if points:
                value = points[-1].get('customdata', [])
                if value:
                    st.session_state[selectable] = [value[0]]
        st.plotly_chart(fig, width='stretch', key=key, on_select=apply_selection,
                        selection_mode='points', config={'displaylogo': False})
    else:
        st.plotly_chart(fig, width='stretch', key=key, config={'displaylogo': False})


def download(frame, name):
    st.download_button('下载当前表格 CSV', display_frame(frame).to_csv(index=False).encode('utf-8-sig'),
                       name, 'text/csv', key='download_'+name)


missing = [f for f in ['orders_prepared.csv', 'items_prepared.csv'] if not (OUT / f).exists()]
if missing:
    st.error('缺少清洗结果：' + '、'.join(missing))
    st.code('cd traditional_analysis\n.venv/bin/python run_analysis.py --help')
    st.stop()
try:
    orders, items = load_data(tuple((OUT / f).stat().st_mtime_ns for f in ['orders_prepared.csv', 'items_prepared.csv']))
except (ValueError, KeyError) as exc:
    st.error(f'数据校验失败：{exc}')
    st.stop()

with st.sidebar:
    st.title('Olist Analytics')
    st.caption('分析模块 · 展开查看专题')
    page = st.radio('分析模块', ['销售总览', '商品与地区', '客户分析', '配送与满意度', '预测与异常', '情感模型', '情景模拟', '项目完成度'], key='page')
    st.divider()
    st.caption('默认展示2017-01至2018-07。启动期与尾部月份可能存在覆盖不足或截尾偏差。')

heading, assistant = st.columns([5, 1], vertical_alignment='center')
with heading:
    st.title('销售总览' if page == '销售总览' else page)
    st.caption('Olist · 巴西电商 · BRL' if language() == 'zh' else 'Olist · E-commerce brésilien · BRL')
f1, f2, f3, f4 = st.columns([1.5, 1, 1.6, .7], vertical_alignment='bottom')
with f1:
    dates = st.date_input('下单日期范围', value=(pd.Timestamp('2017-01-01').date(), pd.Timestamp('2018-07-31').date()),
        min_value=orders.purchase_date.min().date(), max_value=orders.purchase_date.max().date(), key='date_range')
with f2:
    states = st.multiselect('客户所在州', sorted(orders.customer_state.dropna().unique()), placeholder='全部地区', key='states')
with f3:
    categories = st.multiselect('商品品类', sorted(items.category.dropna().unique()), placeholder='全部品类', key='categories')
with f4:
    def reset_filters():
        for key in ['date_range', 'states', 'categories']:
            st.session_state.pop(key, None)
    st.button('重置筛选', width='stretch', on_click=reset_filters)
if len(dates) != 2:
    st.info('请选择完整的开始和结束日期。')
    st.stop()
start, end = map(pd.Timestamp, dates)
if start > end:
    st.error('开始日期不能晚于结束日期。')
    st.stop()
from agent_system.diagnosis import DiagnosisRequest
from dashboard.monthly_chat_view import monthly_chat_view

def close_assistant():
    st.session_state["assistant_open"] = False


@st.dialog('AI 助手' if language() == 'zh' else 'Assistant IA',
           width=760, position='right', icon=':material/auto_awesome:', on_dismiss=close_assistant)
def open_assistant():
    months = pd.period_range(orders.purchase_date.min().to_period('M'),
                             orders.purchase_date.max().to_period('M'), freq='M').astype(str).tolist()
    anchor = str(end.to_period('M'))
    if st.session_state.get('diagnosis_anchor') != anchor:
        st.session_state.pop('diagnosis_month', None)
        st.session_state['diagnosis_anchor'] = anchor
    month = st.selectbox('诊断月份（与上个自然月比较）', months, index=months.index(anchor),
                         key='diagnosis_month')
    monthly_chat_view(OUT, DiagnosisRequest(month, tuple(states), tuple(categories)), chart,
                      dict(months=months,
                           order_date_bounds=(orders.purchase_date.min().date().isoformat(),
                                              orders.purchase_date.max().date().isoformat()),
                           states=sorted(orders.customer_state.dropna().unique().tolist()),
                           categories=sorted(items.category.dropna().unique().tolist())))


with assistant:
    if st.button('AI 助手' if language() == 'zh' else 'Assistant IA',
                 icon=':material/auto_awesome:', type='primary', width='stretch', key='bi_assistant'):
        st.session_state["assistant_open"] = True
if st.session_state.get("assistant_open"):
    open_assistant()

static_page = page in ['预测与异常', '情感模型', '项目完成度']
if static_page:
    st.info('本页展示全局已保存实验或项目评估，不随侧栏的日期、州和品类筛选改变。')
elif page != '销售总览':
    st.caption(f'{start:%Y-%m-%d} 至 {end:%Y-%m-%d}  ·  {"、".join(states) if states else "全部地区"}  ·  {str(len(categories))+"个品类" if categories else "全部品类"}  ·  币种 BRL')
selected, lines = select_data(orders, items, start, end, states, categories)
prev_start, prev_end = period_bounds(start, end)
previous, prev_lines = select_data(orders, items, prev_start, prev_end, states, categories)
comparison_available = prev_start >= orders.purchase_date.min()
k = kpis(selected)
pk = kpis(previous)
if not static_page:
    if selected.empty:
        st.warning('当前条件下没有有效销售订单，请调整日期、州或品类。')
        if page == '客户分析':
            customer_view(OUT, result, chart, download)
        elif page == '配送与满意度':
            satisfaction_view(OUT, result, chart, download)
        st.stop()
    if categories:
        st.info('品类口径：金额仅含所选商品行；订单和客户去重；评分和配送来自涉及的订单。支付额与订单运费不分摊到品类。')

if page == '销售总览':
    columns = st.columns(4)
    for col, label, value, change in zip(columns,
            ['商品销售额', '有效订单', '客单价', '购买客户'],
            [money(k['sales']), f"{k['orders']:,}", money(k['aov']), f"{k['customers']:,}"],
            [delta(k[key], pk[key], comparison_available) for key in ('sales','orders','aov','customers')]):
        col.metric(label, value, change)
    trend_panel, ranking_panel = st.columns([2, 1])
    with trend_panel:
        st.subheader('销售与订单趋势')
        metric = st.radio('趋势指标', ['销售额', '订单数', '客单价'], horizontal=True, label_visibility='collapsed')
        grain = 'D' if (end - start).days < 62 else 'MS'
        trend = sales_trend(selected, start, end, grain)
        y = {'销售额': 'sales', '订单数': 'orders', '客单价': 'aov'}[metric]
        fig = px.line(trend, x='date', y=y, markers=True, labels={'date': '', y: metric})
        fig.update_traces(line=dict(color=PALETTE[0], width=3), marker=dict(size=5))
        fig.update_yaxes(rangemode='tozero')
        chart(fig, 'sales_trend', height=290)
    with ranking_panel:
        st.subheader('销售排名' if language() == 'zh' else 'Classement des ventes')
        dimension_label = st.radio('排名维度', ['商品品类', '客户所在州'], horizontal=True,
                                   label_visibility='collapsed')
        dimension, filter_key = ('category', 'categories') if dimension_label == '商品品类' else ('customer_state', 'states')
        top = rankings(selected, lines, dimension).head(6).sort_values('sales')
        fig = px.bar(top, x='sales', y=dimension, orientation='h', custom_data=[dimension],
                     labels={'sales': '销售额 BRL', dimension: ''})
        fig.update_traces(marker_color=PALETTE[1], selected=dict(marker=dict(color=PALETTE[0])))
        chart(fig, 'overview_rank_'+dimension, height=290, selectable=filter_key)
    with st.expander('统计口径与明细 · 查看 / 下载'):
        st.write('有效销售沿用原分析 valid_sales。商品销售额不含运费、不等于利润；客单价为当前范围商品销售额除以去重订单数。品类筛选不分摊订单运费或支付额。')
        st.write(f'相邻等长对比窗口：{prev_start:%Y-%m-%d} 至 {prev_end:%Y-%m-%d}。超出数据覆盖范围时不显示增长率。')
        st.write(f"评分样本 {k['reviewed']:,} 个订单；有效配送样本 {k['delivery_orders']:,} 个订单。差评率分母为有评分订单，延误率分母为有效配送订单。配送与评分为描述性关联。")
        st.caption('首尾统计桶可能不足整月；无记录日期按零统计不能确认覆盖完整。')
        table = trend.rename(columns={'date': '日期', 'sales': '商品销售额 BRL', 'orders': '订单数', 'aov': '客单价 BRL'})
        st.dataframe(table, hide_index=True, width='stretch')
        download(table, 'sales_trend.csv')

elif page == '商品与地区':
    label = st.selectbox('排名维度', ['商品品类', '客户所在州', '产品', '卖家'])
    dimension = {'商品品类': 'category', '客户所在州': 'customer_state', '产品': 'product_id', '卖家': 'seller_id'}[label]
    ranking = rankings(selected, lines, dimension)
    count = st.slider('图表显示数量', 5, 30, 15)
    sort = st.radio('排名方向', ['销售额最高', '销售额最低'], horizontal=True)
    visible = ranking.sort_values('sales', ascending=sort == '销售额最低').head(count).sort_values('sales')
    chart(px.bar(visible, x='sales', y=dimension, orientation='h', labels={'sales': '销售额 BRL', dimension: label}), 'ranking')
    st.caption('可在下表排序、搜索及展开查看；跨品类订单可能出现在多个品类中，品类订单数不能直接相加。')
    st.dataframe(ranking, hide_index=True, width='stretch')
    download(ranking, 'ranking.csv')
    st.subheader('与上个等长时期比较')
    comparison = compare_groups(ranking, rankings(previous, prev_lines, dimension), dimension)
    if not comparison_available:
        st.warning('上期覆盖不完整，金额变化仅供检查，不宜解读为完整环比。')
        comparison['变化率'] = float('nan')
    st.dataframe(comparison, hide_index=True, width='stretch')
    st.caption('上期为零时变化率留空；变化额为本期减上期。')
    download(comparison, 'period_comparison.csv')

elif page == '客户分析':
    a, b, c = st.columns(3)
    a.metric('购买客户', f"{k['customers']:,}")
    b.metric('窗口内复购率', percent(k['repeat_rate']))
    c.metric('人均商品消费', money(k['sales'] / k['customers'] if k['customers'] else float('nan')))
    snapshot = end + pd.Timedelta(days=1)
    st.caption(f'RFM观察日：{snapshot:%Y-%m-%d}。R/F/M仅使用所选窗口及商品范围，和原报告的全历史RFM口径可能不同。超过180天未购是规则分组，不是流失概率。')
    customers = customer_segments(selected, snapshot)
    segments = customers.groupby('分组').agg(客户数=('customer_unique_id', 'size'), 消费金额=('消费金额', 'sum')).reset_index()
    left, right = st.columns(2)
    with left:
        chart(px.bar(segments, x='分组', y='客户数'), 'customer_segments')
    with right:
        bins = customers['购买次数'].clip(upper=5).value_counts().sort_index().rename_axis('购买次数').reset_index(name='客户数')
        bins['购买次数'] = bins['购买次数'].map(lambda x: '5次及以上' if x == 5 else f'{x}次')
        chart(px.bar(bins, x='购买次数', y='客户数'), 'repeat_distribution')
    st.dataframe(segments, hide_index=True, width='stretch')
    download(segments, 'customer_segments.csv')
    st.subheader('RFM明细（客户ID已隐藏）')
    display = customers.drop(columns='customer_unique_id').sort_values('消费金额', ascending=False)
    st.dataframe(display.head(500), hide_index=True, width='stretch')
    st.caption('页面显示消费金额最高的500名；导出为全部筛选结果，均隐藏客户标识。')
    download(display, 'rfm_filtered.csv')
    customer_view(OUT, result, chart, download)

elif page == '配送与满意度':
    delivery = selected.loc[selected.valid_delivery.fillna(False)].copy()
    a, b, c, d = st.columns(4)
    a.metric('平均评分', '—' if pd.isna(k['rating']) else f"{k['rating']:.2f} / 5")
    b.metric('差评率（1–2星）', percent(k['low_rate']))
    c.metric('配送延误率', percent(k['late_rate']))
    d.metric('平均配送天数', '—' if delivery.empty else f'{delivery.delivery_days.mean():.1f}')
    st.caption(f"评分样本 {k['reviewed']:,} 个订单；有效配送样本 {k['delivery_orders']:,} 个订单。配送与评分的关系为描述性关联。")
    a, b = st.columns(2)
    with a:
        scores = selected.review_score.value_counts().reindex(range(1, 6), fill_value=0).rename_axis('评分').reset_index(name='订单数')
        chart(px.bar(scores, x='评分', y='订单数'), 'review_scores')
    with b:
        delivery['配送情况'] = delivery.is_late.map({True: '延误', False: '准时'})
        grouped = delivery.groupby('配送情况').agg(订单数=('order_id', 'size'), 有评分订单=('review_score', 'count'), 平均评分=('review_score', 'mean'), 平均配送天数=('delivery_days', 'mean')).reset_index()
        chart(px.bar(grouped, x='配送情况', y='平均评分', hover_data=['订单数', '有评分订单']), 'delivery_review')
    pairs = lines[['order_id', 'category']].drop_duplicates().merge(selected[['order_id', 'review_score']], on='order_id', validate='many_to_one')
    pairs['low'] = pairs.review_score.le(2).where(pairs.review_score.notna())
    categories_table = pairs.groupby('category').agg(订单数=('order_id', 'size'), 有评分订单=('review_score', 'count'), 平均评分=('review_score', 'mean'), 差评率=('low', 'mean')).reset_index()
    minimum = st.number_input('品类排行最少有评分订单数', 1, 1000, 30)
    st.subheader('差评率最高的品类')
    table = categories_table.loc[categories_table['有评分订单'].ge(minimum)].sort_values('差评率', ascending=False)
    st.dataframe(table, hide_index=True, width='stretch')
    download(table, 'category_satisfaction_filtered.csv')
    satisfaction_view(OUT, result, chart, download)

elif page == '预测与异常':
    st.subheader('日销售预测 · 历史回溯实验')
    st.caption('训练窗口 2017-01-01 至 2018-07-31；验证28天、测试56天；每7天重训并递归预测7天。模型按验证集WAPE选择。')
    metrics = result('ml_forecast_metrics.csv')
    if metrics is not None:
        test = metrics.loc[metrics.split.eq('test')].copy()
        chart(px.bar(test, x='model', y='wape', labels={'model': '预测模型', 'wape': '测试 WAPE（越低越好）'}), 'forecast_metrics')
        st.dataframe(test, hide_index=True, width='stretch')
    forecast = result('ml_forecast.csv')
    if forecast is not None:
        st.subheader('窗口末日之后28天的历史预测')
        chosen = st.multiselect('显示预测模型', forecast.model.unique().tolist(), default=forecast.loc[forecast.selected.eq(True), 'model'].unique().tolist())
        view = forecast.loc[forecast.model.isin(chosen)]
        chart(px.line(view, x='date', y='predicted_brl', color='model', labels={'date': '历史预测日期', 'predicted_brl': '预测销售额 BRL', 'model': '模型'}), 'forecast_future')
        st.warning('该预测从2018年的历史截止点出发，不是对当前现实销售的预测，也不随业务筛选重新训练。')
        download(view, 'historical_forecast.csv')
    st.subheader('月度异常检查')
    anomaly = result('anomalies.csv')
    if anomaly is not None:
        st.caption('前6个月滚动中位数/MAD；历史不足或MAD为零时不评分。未标记异常不等于正常。')
        only = st.checkbox('只显示至少一个指标被标记异常的月份')
        flags = [c for c in anomaly if c.endswith('_anomaly')]
        if only:
            anomaly = anomaly.loc[anomaly[flags].eq(True).any(axis=1)]
        st.dataframe(anomaly, hide_index=True, width='stretch')
        download(anomaly, 'anomalies.csv')
    forecast_view(OUT, result, chart, download)

elif page == '情感模型':
    st.subheader('评论文本情感分类')
    st.warning('V2 用少量人工方向修正训练标签；其余训练数据与按日期留出的测试集仍使用评分弱标签，不是人工情感金标准。')
    v2_ready = (OUT / 'retrain_v2' / 'completion.json').is_file()
    table = result('retrain_v2/v2_test_metrics.csv') if v2_ready else None
    if not v2_ready:
        st.info('未找到已完成的 V2 模型。请按传统分析说明准备本地 V2 标注并重训；不回退到旧模型。')
    if table is not None:
        metric = st.radio('模型比较指标', ['macro_f1', 'accuracy', 'neutral_f1'], horizontal=True)
        chart(px.bar(table, x='model', y=metric, labels={'model': '模型'}), 'sentiment_models')
        st.dataframe(table, hide_index=True, width='stretch')
        download(table, 'v2_test_metrics.csv')
    st.caption('页面展示离线模型评估，不将星级分布冒充评论文本情感结果；未对当前筛选评论运行推理。')
    st.caption('训练语料主要为葡萄牙语。中法双语界面不代表模型已验证中文或法语评论。')
    comment = st.text_area('输入葡萄牙语评论', max_chars=1200, key='sentiment_input')
    if st.button('预测文本情感', disabled=not comment.strip() or not v2_ready, key='classify_sentiment'):
        from dashboard.sentiment_predict import classify
        try:
            label = classify(OUT / 'retrain_v2' / 'models' / 'sentiment_selected.joblib', comment)
            st.success({'positive': '预测：正面', 'neutral': '预测：中性', 'negative': '预测：负面'}[label])
        except ImportError:
            st.warning('当前看板环境缺少情感推理依赖；请在同一环境运行 make setup-data。')
        except (OSError, ValueError, KeyError):
            st.warning('无法读取本地 V2 模型，请核对重训输出。')

elif page == '情景模拟':
    st.subheader('价格与销量假设')
    st.write('选择价格调整与假设销量变化，检查商品销售额在这些假设下的算术结果。')
    price = st.slider('价格变化（%）', -50, 50, -5)
    volume = st.slider('假设销量变化（%）', -80, 100, 0)
    estimated = scenario(k['sales'], price, volume)
    a, b, c = st.columns(3)
    a.metric('当前范围基准销售额', money(k['sales']))
    b.metric('假设情景销售额', money(estimated), delta(estimated, k['sales'], True))
    c.metric('金额变化', money(estimated - k['sales']))
    st.info('公式：基准销售额 ×（1 + 价格变化）×（1 + 假设销量变化）。未估计价格弹性；销量变化由使用者假设，未纳入竞争、库存、成本或运费变化，不代表利润或确定预测。')
    if price > -100:
        st.write(f'保持原销售额所需的销量变化：{(1 / (1 + price / 100) - 1):+.2%}')
    table = pd.DataFrame([{'基准销售额': k['sales'], '价格变化百分比': price, '假设销量变化百分比': volume, '情景销售额': estimated, '开始日期': str(start.date()), '结束日期': str(end.date()), '州': ','.join(states) or '全部', '品类': ','.join(categories) or '全部'}])
    download(table, 'scenario.csv')

elif page == '项目完成度':
    progress, supplement = st.tabs(['完成度与后续规划', '传统分析补强结果'])
    with progress:
        review_file = 'analysis_review_fr.md' if language() == 'fr' else 'analysis_review.md'
        st.markdown((PROJECT_ROOT / 'docs' / review_file).read_text(encoding='utf-8'))
    with supplement:
        if (OUT / 'supplement' / 'evidence.json').exists():
            st.subheader('结果明细与导出')
            choices = {'队列累计复购': 'cohort_retention', '州与品类异常': 'segmented_anomalies',
                       '满意度分层与区间': 'satisfaction_uncertainty', '预测跨度误差': 'forecast_horizon_metrics',
                       '预测测试区间': 'forecast_interval_test', '预测区间覆盖与宽度': 'forecast_interval_coverage',
                       '历史未来预测区间': 'forecast_intervals', '日历覆盖': 'forecast_calendar_coverage',
                       '月份与星期误差': 'forecast_period_metrics'}
            label = st.selectbox('查看补强结果', list(choices))
            name = choices[label]
            table = result(f'supplement/{name}.csv')
            if table is not None:
                if name == 'cohort_retention':
                    view = table.loc[table.fully_observed.eq(True) & table.eligible_customers.ge(30)].copy()
                    view['随访跨度'] = view.horizon_days.map(lambda x: f'{x}天')
                    chart(px.line(view, x='cohort', y='cumulative_repeat_rate', color='随访跨度',
                                  markers=True, labels={'cohort': '首次购买月份', 'cumulative_repeat_rate': '累计复购率'}),
                          'cohort_retention_supplement', height=300)
                    st.caption('曲线仅展示至少30名完整随访客户的月份。小样本标注见“客户分析”，下表保留全部明细。')
                st.dataframe(table, hide_index=True, width='stretch')
                download(table, f'{name}.csv')
            st.caption('全局离线补强结果不随侧栏筛选变化。真实人工情感标注仍待完成；未重训模型。')
        else:
            st.info('运行 traditional_analysis/run_supplement.py 后可查看补强结果。')

st.divider()
st.caption('Olist 2016–2018 · 商品销售额不含运费' if language() == 'zh'
           else 'Olist 2016–2018 · Ventes de marchandises hors livraison')
