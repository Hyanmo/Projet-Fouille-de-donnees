"""Dashboard entry for the six-role offline sequential analysis backend."""
import json

import pandas as pd
from dashboard.i18n import st, translate


def input_signature(outputs):
    from agent_system.analysis_tools import SOURCES, TABLES
    names = sorted(SOURCES | {f'supplement/{name}.csv' for name in TABLES}
                   | {'supplement/evidence.json'})
    return tuple((name, (outputs/name).stat().st_mtime_ns, (outputs/name).stat().st_size)
                 if (outputs/name).exists() else (name, None, None) for name in names)


def analysis_workflow_view(outputs):
    from agent_system.analysis_workflow import run_analysis_workflow
    from agent_system.supervised_workflow import run_supervised_workflow
    from agent_system.diagnosis import save_run
    from agent_system.paths import ANALYSIS_RUN_OUTPUTS, SUPERVISED_RUN_OUTPUTS

    st.info('主管按问题分派 · 无大模型 · 使用传统分析证据。主管按规则选择子Agent、安排依赖，并按返回证据决定是否补查。')
    mode = st.radio('编排方式', ['主管按问题分派', '固定顺序对照'], horizontal=True, key='analysis_orchestration')
    question = ''
    if mode == '主管按问题分派':
        question = st.text_area('分析问题', value=translate('30天客户复购率如何？'), max_chars=2000, key='analysis_question').strip()
        st.caption('示例：30天复购率如何？／销售预测准确吗，有什么建议？／延误与差评有什么关系？／为什么销售下降？请给建议。未请求建议时不调用策略角色。')
        st.write('主管识别问题 → 数据校验 → 所需分析师 → 必要的背景补查 → 按需整理建议 → 主管审查')
    else:
        st.write('主管确认范围 → 数据工程师校验 → 销售分析师 → 客户分析师 → 满意度分析师 → 商业策略师 → 主管审查')
    st.caption('本流程使用全局离线快照，忽略顶部日期、州和品类筛选。队列与业务统计的观察窗口分别保留，不与局部月度诊断混用。')
    signature = input_signature(outputs)
    request = (mode, question)
    if st.button('运行主管分派（无大模型）' if question or mode == '主管按问题分派' else '运行固定顺序对照（无大模型）', type='primary', key='run_analysis_workflow'):
        try:
            with st.spinner('依次调用证据工具、分析结果、整理建议并审查引用…'):
                result = run_supervised_workflow(outputs, question) if mode == '主管按问题分派' else run_analysis_workflow(outputs)
                target = save_run(result, SUPERVISED_RUN_OUTPUTS if mode == '主管按问题分派' else ANALYSIS_RUN_OUTPUTS)
            st.session_state['analysis_workflow_run'] = {
                'signature': signature, 'request': request, 'output': result, 'folder': str(target)}
        except (OSError, ValueError) as exc:
            st.session_state.pop('analysis_workflow_run', None)
            st.error(f'运行或保存失败：{exc}')
    saved = st.session_state.get('analysis_workflow_run')
    if not saved:
        st.caption('点击运行后展示真实角色输出、工具调用记录和带证据的建议；不会读取已有中文报告充当分析。')
        return
    if saved.get('request') != request:
        st.info('问题或编排方式已改变，请重新运行；不展示旧问题的结果。')
        return
    if saved['signature'] != input_signature(outputs):
        st.warning('传统分析输入已变化，请重新运行；旧报告不再作为当前结果展示。')
        return
    result = saved['output']
    if result['status'] == 'completed':
        roles_used = {task['role'] for task in result['tasks'] if 'role' in task}
        st.success(f"调用{len(roles_used)}个角色 · 完成{len(result['tasks'])}项任务 · 模型调用0次 · 工具调用{len(result['tool_trace'])}次 · 用时{result['elapsed_seconds']:.2f}秒")
    elif result['status'] in ('needs_clarification', 'unsupported_scope', 'unsupported_evidence'):
        st.warning(result['message'])
    else:
        st.error(f"分析失败：{result['error']}。后续任务停止，未发布建议。")
    report, roles, tools, evidence = st.tabs(['综合报告与建议', '各角色执行结果', '工具调用轨迹', '可追溯证据'])
    with report:
        st.markdown(result['report'])
        st.download_button('下载六角色分析报告', translate(result['report']), 'six_role_analysis.md',
                           'text/markdown', key='six_role_report_download')
    with roles:
        if 'decisions' in result:
            from agent_system.roles import ROLES
            st.write('本次调用：'+'、'.join(ROLES[role][0] for role in result['selected_agents']))
            st.write('本次跳过：'+('、'.join(ROLES[role][0] for role in result['skipped_agents']) or '无'))
            st.dataframe(pd.DataFrame(result['decisions']), hide_index=True, width='stretch')
        st.dataframe(pd.DataFrame([{
            '任务': task['task_id'], '角色': task.get('role_name', '未完成'), '状态': task['status'],
            '依赖': '、'.join(task.get('dependencies', [])), '工具调用数': task.get('tool_calls', 0),
            '发现数': len(task.get('findings', [])), '建议数': len(task.get('recommendations', [])),
        } for task in result['tasks']]), hide_index=True, width='stretch')
        for task in result['tasks']:
            with st.expander(f"{task['task_id']} · {task.get('role_name', '执行失败')}"):
                st.json(task)
    with tools:
        st.dataframe(pd.DataFrame(result['tool_trace']), hide_index=True, width='stretch')
        st.caption('轨迹记录实际工具调用、角色、参数、状态和事实ID；并非模型生成的处理步骤。')
        st.download_button('下载执行记录', json.dumps({key: value for key, value in result.items()
            if key not in ('report', 'evidence')}, ensure_ascii=False, indent=2, allow_nan=False),
            'analysis_run.json', 'application/json', key='six_role_run_download')
    with evidence:
        st.json(result['evidence'])
        st.download_button('下载分析证据', json.dumps(result['evidence'], ensure_ascii=False, indent=2, allow_nan=False),
                           'analysis_evidence.json', 'application/json', key='six_role_evidence_download')
    st.caption('本地运行记录：'+saved['folder'])
