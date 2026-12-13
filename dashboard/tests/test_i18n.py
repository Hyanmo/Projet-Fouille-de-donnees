import json
from pathlib import Path
import re

import pandas as pd
import plotly.express as px
import unittest
from streamlit.testing.v1 import AppTest

from dashboard.i18n import catalog, display_frame, localize_figure, translate
from agent_system.supervised_workflow import route_question

ROOT = Path(__file__).resolve().parents[2]
PAGES = ['销售总览', '销售变化诊断', '六角色分析', '商品与地区', '客户分析',
         '配送与满意度', '预测与异常', '情感模型', '情景模拟', '项目完成度']


def test_catalog_and_template_parameters():
    assert len(catalog()) > 300
    templates = json.loads((ROOT/'dashboard/locales/fr_templates.json').read_text())
    for source, target in templates.items():
        assert set(re.findall(r'\{\d+\}', source)) == set(re.findall(r'\{\d+\}', target))
    assert translate('销售总览', 'zh') == '销售总览'
    assert translate('销售总览', 'fr') == 'Vue d’ensemble des ventes'


def test_frames_and_charts_preserve_source_and_selection():
    original = pd.DataFrame({'分组': ['准时', '延误'], '订单数': [12, 3]})
    before = original.copy(deep=True)
    shown = display_frame(original, 'fr')
    pd.testing.assert_frame_equal(original, before)
    assert shown.columns.tolist() == ['Groupe', 'Nombre de commandes']
    assert shown['Nombre de commandes'].tolist() == [12, 3]
    fig = px.bar(original, x='分组', y='订单数', custom_data=['分组'])
    localized = localize_figure(fig, 'fr')
    assert localized.layout.xaxis.title.text == 'Groupe'
    assert localized.data[0].customdata.tolist() == fig.data[0].customdata.tolist()
    assert fig.layout.xaxis.title.text == '分组'


ROUTING_CASES = [
    ('30天客户复购率如何？', 'Quel est le taux de réachat des clients à 30 jours ?'),
    ('销售预测准确吗，有什么建议？', 'Les prévisions des ventes sont-elles précises ? Des recommandations ?'),
    ('延误与差评有什么关系？', 'Quel lien entre les retards et les notes faibles ?'),
    ('为什么销售下降？请给建议', 'Pourquoi les ventes baissent-elles ? Donnez des recommandations.'),
    ('预测，不分析客户分析', 'Analysez les prévisions ; n’analysez pas les clients.'),
]

def test_equivalent_routing(zh, fr):
    left, right = route_question(zh), route_question(fr)
    for key in ('status', 'topics', 'roles', 'horizons', 'want_advice', 'investigate_declines', 'excluded_topics'):
        assert left.get(key) == right.get(key), (key, left, right)


BOUNDARY_CASES = [
    ('Quel est le bénéfice ?', 'unsupported_evidence'),
    ('Les ventes demain ?', 'unsupported_evidence'),
    ('Réachat à 15 jours ?', 'unsupported_evidence'),
    ('Ventes pour l’état SP ?', 'unsupported_scope'),
    ('Bonjour !', 'needs_clarification'),
]

def test_french_boundaries(question, status):
    assert route_question(question)['status'] == status


def test_french_report_preserves_numbers_and_evidence():
    report = ('# 主管按问题分派（规则后端，无大模型）\n\n'
              '- 完整30天随访队列共有1,234名客户，其中12名复购，累计复购率0.97%。 [证据：customer.cohort.30]')
    fr = translate(report, 'fr')
    assert not re.search(r'[\u4e00-\u9fff]', fr), fr
    for token in ('30', '1,234', '12', '0.97%', 'customer.cohort.30'):
        assert token in fr



def test_dashboard_language_switch_all_pages():
    app = AppTest.from_file(str(ROOT/'dashboard/app.py'), default_timeout=45).run()
    assert not app.exception
    app.selectbox(key='ui_language').select('fr').run()
    assert not app.exception
    assert app.radio(key='page').options[0] == 'Vue d’ensemble des ventes'
    app.multiselect(key='states').set_value(['SP']).run()
    for page in PAGES:
        app.radio(key='page').set_value(page).run()
        assert not app.exception, (page, [e.message for e in app.exception])
    app.radio(key='page').set_value('六角色分析').run()
    assert all(widget.key != 'analysis_orchestration' for widget in app.radio)
    run = "run_analysis_workflow"
    app.text_area(key='analysis_question').set_value('   ').run()
    assert app.button(key=run).disabled
    app.text_area(key='analysis_question').set_value(ROUTING_CASES[0][1]).run()
    assert not app.button(key=run).disabled
    app.radio(key='page').set_value('项目完成度').run()
    app.selectbox(key='ui_language').select('zh').run()
    assert not app.exception
    assert app.session_state['states'] == ['SP']
    assert app.session_state['page'] == '项目完成度'


class LocalizationTests(unittest.TestCase):
    def test_catalog(self):
        test_catalog_and_template_parameters()

    def test_display(self):
        test_frames_and_charts_preserve_source_and_selection()

    def test_routing(self):
        for zh, fr in ROUTING_CASES:
            with self.subTest(question=fr):
                test_equivalent_routing(zh, fr)

    def test_boundaries(self):
        for question, status in BOUNDARY_CASES:
            with self.subTest(question=question):
                test_french_boundaries(question, status)

    def test_report(self):
        test_french_report_preserves_numbers_and_evidence()

    def test_complete_rule_reports(self):
        import sys
        import tempfile
        sys.path.insert(0, str(ROOT/'agent_system/tests'))
        from test_analysis_workflow import write_fixture
        from agent_system.analysis_workflow import run_analysis_workflow
        from agent_system.supervised_workflow import run_supervised_workflow
        with tempfile.TemporaryDirectory() as folder:
            outputs = Path(folder)
            write_fixture(outputs)
            results = [run_analysis_workflow(outputs), run_supervised_workflow(
                outputs, 'Pourquoi les ventes baissent-elles ? Donnez des recommandations.')]
            for result in results:
                self.assertEqual(result['status'], 'completed')
                original = json.dumps(result['evidence'], ensure_ascii=False, sort_keys=True)
                report = translate(result['report'], 'fr')
                self.assertFalse(re.search(r'[\u4e00-\u9fff]', report), report)
                self.assertEqual(original, json.dumps(result['evidence'], ensure_ascii=False, sort_keys=True))
                for ref in result['evidence']['facts']:
                    if ref in result['report']:
                        self.assertIn(ref, report)

    @unittest.skipUnless((ROOT/'traditional_analysis/outputs/orders_prepared.csv').exists(),
                         'Local generated datasets required for dashboard integration')
    def test_app(self):
        test_dashboard_language_switch_all_pages()
