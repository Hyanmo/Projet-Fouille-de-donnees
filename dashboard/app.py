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
[data-testid="stAppViewContainer"],.stApp{background:#0b1224;color:#edf3ff}
.block-container{padding:1rem 2rem 2rem;max-width:1920px}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#111d35;border-right:1px solid #293d5d}
[data-testid="stMetric"]{background:linear-gradient(120deg,#1b2c4b,#14223d);border:1px solid #304668;border-top:3px solid #f4c95d;border-radius:9px;padding:13px 17px}
[data-testid="stMetricLabel"]{font-size:14px;color:#a8bbd8}
[data-testid="stMetricValue"]{font-size:clamp(20px,2.1vw,34px);color:#f3f7ff}
[data-testid="stVerticalBlockBorderWrapper"]>div{border-color:#2b3d5d!important}
[data-testid="stVerticalBlockBorderWrapper"]{background:#14213a;border-radius:10px}
[data-testid="stPlotlyChart"]{border:1px solid #2b3d5d;border-radius:9px;background:#14213a;overflow:hidden}
h1,h2,h3{color:#f1f5ff;letter-spacing:-.02em}h3{font-size:1.1rem!important}
[data-testid="stCaptionContainer"]{color:#9eafca}
[data-testid="stExpander"]{background:#14213a;border-color:#293e60}
[data-testid="stWidgetLabel"]{color:#bdcce1}
[data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"]{gap:.8rem}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"]{gap:.65rem}
.board-header{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #31486b;padding:0 0 15px;margin-bottom:12px;gap:12px}
.board-title{font-size:28px;font-weight:750;color:#f4c95d;letter-spacing:.03em}
.board-subtitle{font-size:14px;color:#a5b8d5;margin-top:5px}
.board-badge{font-size:14px;color:#64d9c2;border:1px solid #28665e;padding:7px 12px;border-radius:5px;white-space:nowrap}
@media(max-width:700px){.block-container{padding:1rem}.board-title{font-size:22px}.board-badge{display:none}}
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


PALETTE = ['#f4c95d', '#47c7cb', '#7789ed', '#e88982', '#65c998', '#bb8cdf']


def chart(fig, key, height=225, selectable=None):
    fig = localize_figure(fig)
    fig.update_layout(paper_bgcolor='#14213a', plot_bgcolor='#14213a',
        font=dict(family='Arial, sans-serif', size=14, color='#bdcce1'),
        margin=dict(l=12, r=16, t=22, b=14), height=height,
        colorway=PALETTE, legend=dict(orientation='h', y=-.2),
        hoverlabel=dict(bgcolor='#253858', font_size=14))
    fig.update_xaxes(gridcolor='#253956', zerolinecolor='#344963')
    fig.update_yaxes(gridcolor='#253956', zerolinecolor='#344963')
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
    page = st.radio('分析模块', ['销售总览', '销售变化诊断', '六角色分析', '商品与地区', '客户分析', '配送与满意度', '预测与异常', '情感模型', '情景模拟', '项目完成度'], key='page')
    st.divider()
    st.caption('默认展示2017-01至2018-07。启动期与尾部月份可能存在覆盖不足或截尾偏差。')

st.markdown('''<div class="board-header"><div><div class="board-title">OLIST · 销售数据驾驶舱</div><div class="board-subtitle">SALES PERFORMANCE / 巴西电商经营分析</div></div><div class="board-badge">真实历史数据 · BRL</div></div>''', unsafe_allow_html=True)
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
if page != '销售总览':
    st.subheader(page)
if len(dates) != 2:
    st.info('请选择完整的开始和结束日期。')
    st.stop()
start, end = map(pd.Timestamp, dates)
if start > end:
    st.error('开始日期不能晚于结束日期。')
    st.stop()
static_page = page in ['预测与异常', '情感模型', '项目完成度', '六角色分析']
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
if not static_page and page != '销售变化诊断':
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
    def open_diagnosis():
        st.session_state['page'] = '销售变化诊断'
    st.button('解释这个月的销售变化', on_click=open_diagnosis, help='使用当前结束日所在月份，与上个自然月比较；保留州与品类筛选。')
    columns = st.columns(6)
    for col, label, value, change in zip(columns,
            ['商品销售额', '有效订单', '客单价', '购买客户', '平均评分', '配送延误率'],
            [f"R$ {k['sales']/1_000_000:,.2f}M" if k['sales'] >= 1_000_000 else money(k['sales']), f"{k['orders']:,}", money(k['aov']), f"{k['customers']:,}",
             '—' if pd.isna(k['rating']) else f"{k['rating']:.2f} / 5", percent(k['late_rate'])],
            [delta(k['sales'], pk['sales'], comparison_available), delta(k['orders'], pk['orders'], comparison_available),
             delta(k['aov'], pk['aov'], comparison_available), delta(k['customers'], pk['customers'], comparison_available), None, None]):
        col.metric(label, value, change, help='完整金额：'+money(k['sales'])+'；M表示百万BRL。' if label == '商品销售额' else None)
    st.caption('点击品类或地区柱形可联动整个驾驶舱；点击“重置筛选”恢复。图表支持悬停、缩放与图片导出。')
    a, b = st.columns([1, 3])
    grain = a.radio('统计粒度', ['按月', '按日'], horizontal=True, label_visibility='collapsed')
    metric = b.radio('趋势指标', ['销售额', '订单数', '客单价'], horizontal=True, label_visibility='collapsed')
    trend = sales_trend(selected, start, end, 'MS' if grain == '按月' else 'D')
    y = {'销售额': 'sales', '订单数': 'orders', '客单价': 'aov'}[metric]
    left, middle, right = st.columns([1, 1.65, 1.25])
    with left:
        st.subheader('品类销售构成')
        share = rankings(selected, lines, 'category')
        pie = share.head(5).copy()
        if len(share) > 5:
            pie = pd.concat([pie, pd.DataFrame([{'category': '其他品类', 'sales': share.iloc[5:].sales.sum()}])], ignore_index=True)
        fig = px.pie(pie, values='sales', names='category', hole=.67,
            color_discrete_sequence=PALETTE)
        fig.update_traces(textinfo='percent', textposition='inside', hovertemplate='%{label}<br>R$ %{value:,.2f}<br>%{percent}<extra></extra>')
        fig.update_layout(showlegend=False, annotations=[dict(text=f'{len(share)}<br>在售品类', x=.5, y=.5, showarrow=False, font_size=19)])
        chart(fig, 'sales_share')
        st.caption('前5个品类 + 其他 · 按商品金额')
    with middle:
        st.subheader('销售与订单趋势')
        fig = px.bar(trend, x='date', y=y, labels={'date': '', y: metric})
        fig.update_traces(marker_color='#f4c95d', name=metric)
        if y != 'orders':
            fig.add_scatter(x=trend.date, y=trend.orders, name='订单数', mode='lines+markers',
                yaxis='y2', line=dict(color='#47c7cb', width=2), marker=dict(size=4))
            fig.update_layout(yaxis2=dict(overlaying='y', side='right', showgrid=False, title='订单数',
                range=[0, max(1, float(trend.orders.max()) * 1.1)], tickformat=',d'))
        fig.update_yaxes(rangemode='tozero')
        if y == 'orders':
            fig.update_yaxes(tickformat=',d')
        chart(fig, 'sales_trend')
        st.caption('柱形：'+metric+' · 青色折线：订单数' if y != 'orders' else '按下单日期统计去重有效订单')
    with right:
        st.subheader('品类销售 Top 7 · 点击筛选')
        top = rankings(selected, lines, 'category').head(7).sort_values('sales')
        fig = px.bar(top, x='sales', y='category', orientation='h', custom_data=['category'],
            labels={'sales': '销售额 BRL', 'category': ''})
        fig.update_traces(marker_color='#47c7cb', selected=dict(marker=dict(color='#f4c95d')))
        chart(fig, 'top_categories', selectable='categories')
        st.caption('订单跨品类去重，品类订单数不可直接相加')
    left, middle, right = st.columns([1, 1.65, 1.25])
    with left:
        st.subheader('评分分布')
        scores = selected.review_score.dropna().astype(int).value_counts().reindex(range(1, 6), fill_value=0).rename_axis('评分').reset_index(name='订单数')
        scores['评分'] = scores['评分'].astype(str)+'星'
        fig = px.pie(scores, values='订单数', names='评分', hole=.67,
            color='评分', color_discrete_map={'1星':'#e88982','2星':'#e6a16c','3星':'#f4c95d','4星':'#7789ed','5星':'#47c7cb'})
        fig.update_traces(textinfo='percent', textposition='inside')
        fig.update_layout(legend=dict(orientation='h', y=-.12), annotations=[dict(text=percent(k['low_rate'])+'<br>差评率', x=.5, y=.5, showarrow=False, font_size=19)])
        chart(fig, 'overview_scores', height=210)
    with middle:
        st.subheader('地区销售 Top 10 · 点击筛选')
        top = rankings(selected, lines, 'customer_state').head(10)
        fig = px.bar(top, x='customer_state', y='sales', custom_data=['customer_state'],
            labels={'customer_state': '客户所在州', 'sales': '销售额 BRL'})
        fig.update_traces(marker_color='#7789ed', selected=dict(marker=dict(color='#f4c95d')))
        chart(fig, 'top_states', height=210, selectable='states')
    with right:
        st.subheader('准时与延误 · 评分对比')
        delivery = selected.loc[selected.valid_delivery.fillna(False)].copy()
        delivery['配送情况'] = delivery.is_late.map({True:'延误', False:'准时'})
        grouped = delivery.groupby('配送情况').agg(平均评分=('review_score','mean'), 订单数=('order_id','size'), 有评分订单=('review_score','count')).reset_index()
        fig = px.bar(grouped, x='配送情况', y='平均评分', color='配送情况',
            color_discrete_map={'准时':'#47c7cb','延误':'#e88982'}, text_auto='.2f', hover_data=['订单数','有评分订单'])
        fig.update_layout(showlegend=False, yaxis_range=[0,5.5])
        chart(fig, 'overview_delivery', height=210)
    with st.expander('统计口径与明细 · 查看 / 下载'):
        st.write('有效销售沿用原分析 valid_sales。商品销售额不含运费、不等于利润；客单价为当前范围商品销售额除以去重订单数。品类筛选不分摊订单运费或支付额。')
        st.write(f'相邻等长对比窗口：{prev_start:%Y-%m-%d} 至 {prev_end:%Y-%m-%d}。超出数据覆盖范围时不显示增长率。')
        st.write(f"评分样本 {k['reviewed']:,} 个订单；有效配送样本 {k['delivery_orders']:,} 个订单。差评率分母为有评分订单，延误率分母为有效配送订单。配送与评分为描述性关联。")
        st.caption('首尾统计桶可能不足整月；无记录日期按零统计不能确认覆盖完整。')
        table = trend.rename(columns={'date': '日期', 'sales': '商品销售额 BRL', 'orders': '订单数', 'aov': '客单价 BRL'})
        st.dataframe(table, hide_index=True, width='stretch')
        download(table, 'sales_trend.csv')

elif page == '销售变化诊断':
    from agent_system.diagnosis import DiagnosisRequest, run_reference, save_run
    st.caption('本诊断按明确的自然月比较，月份选择覆盖顶部日期范围；沿用顶部州和品类筛选。月份天数可能不同，同时展示日均金额。')
    months = pd.period_range(orders.purchase_date.min().to_period('M'), orders.purchase_date.max().to_period('M'),freq='M').astype(str).tolist()
    month = st.selectbox('诊断月份（与上个自然月比较）',months,index=months.index(str(end.to_period('M'))),key='diagnosis_month')
    request=DiagnosisRequest(month,tuple(states),tuple(categories))
    from dashboard.monthly_chat_view import monthly_chat_view
    monthly_chat_view(OUT, request, chart)
    st.divider()
    st.subheader('销售变化诊断')
    st.info('当前为无模型统计验证。已准备六角色CrewAI工作流，本页不会调用语言模型，也不会把规则报告冒充Agent回答。')
    if st.button('运行销售变化诊断',type='primary'):
        try:
            with st.spinner('计算销售、客户与满意度证据，并检查金额一致性…'):
                output=run_reference(OUT,request)
                folder=save_run(output,PROJECT_ROOT/'agent_system'/'outputs'/'sales_diagnosis')
                st.session_state['diagnosis_run']={'request':(month,tuple(states),tuple(categories)),'output':output,'folder':str(folder)}
        except (ValueError,AssertionError) as exc:
            st.error(f'诊断未通过校验：{exc}')
    saved=st.session_state.get('diagnosis_run')
    if saved and saved['request']==(month,tuple(states),tuple(categories)):
        output=saved['output']
        e=output['evidence']
        st.success(f"统计校验通过 · 模型调用0次 · 用时{output['elapsed_seconds']:.2f}秒")
        report_tab,evidence_tab,roles_tab=st.tabs(['诊断报告','结构化证据','后续Agent分工'])
        with report_tab:
            st.markdown(output['report'])
            st.download_button('下载诊断报告',translate(output['report']),'sales_diagnosis.md','text/markdown')
        with evidence_tab:
            st.json(e)
            import json
            st.download_button('下载证据JSON',json.dumps(e,ensure_ascii=False,indent=2,allow_nan=False),'evidence.json','application/json')
        with roles_tab:
            st.table(pd.DataFrame([
                {'角色':'主管','职责':'确认范围与下降前提，最终审核'},
                {'角色':'数据工程师','职责':'检查时间覆盖、来源与统计粒度'},
                {'角色':'销售分析师','职责':'订单/客单价分解、品类/地区贡献'},
                {'角色':'客户分析师','职责':'客户数、窗口内复购变化'},
                {'角色':'满意度分析师','职责':'评分、配送与分母检查'},
                {'角色':'商业策略师','职责':'综合证据提出待验证建议'}]))
            st.caption('这些是已定义的CrewAI角色，不代表本次无模型统计执行了Agent推理。')
        st.caption('本地运行记录：'+saved['folder'])
    elif saved:
        st.caption('筛选条件已改变，请重新运行诊断，避免展示旧范围结论。')
    st.divider()
    st.subheader('接入模型后的运行入口')
    st.write('在独立Agent环境配置agent_system/.env 后，从项目根目录执行以下命令运行真实CrewAI。当前没有执行模型调用。')
    import shlex
    command='agent_system/.venv/bin/python -m agent_system.cli --month '+month+' --mode crew'
    for value in states:
        command+=' --state '+shlex.quote(value)
    for value in categories:
        command+=' --category '+shlex.quote(value)
    st.code(command,language='bash')

elif page == '六角色分析':
    from dashboard.agent_views import analysis_workflow_view
    analysis_workflow_view(OUT)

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
st.caption('Olist 2016–2018 历史数据 · 销售额不含运费 · 主管按问题规则分派可运行 · 无大模型 · MCP / 自由对话待实现')
