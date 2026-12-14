"""Run the deterministic investigation by default; --mode crew requires a configured model."""
import argparse
import os
from pathlib import Path
from .diagnosis import DiagnosisRequest,run_reference,save_run

from .paths import AGENT_ROOT, ANALYSIS_OUTPUTS, RUN_OUTPUTS, ANALYSIS_RUN_OUTPUTS, SUPERVISED_RUN_OUTPUTS

def main():
    parser=argparse.ArgumentParser(description='传统证据分析：月度诊断或六角色顺序分析，默认不调用模型')
    parser.add_argument('--workflow',choices=['diagnosis','analysis','supervised'],default='diagnosis')
    parser.add_argument('--question',help='supervised必填：由规则主管识别并分派的问题')
    parser.add_argument('--month',help='月度诊断必填YYYY-MM；全局六角色分析不接受该参数')
    parser.add_argument('--state',action='append',default=[])
    parser.add_argument('--category',action='append',default=[])
    parser.add_argument('--mode',choices=['reference','rules','crew'],help='diagnosis默认reference；analysis默认rules且不支持模型模式')
    parser.add_argument('--language', choices=['zh','fr'], help='月度诊断输出语言，默认 zh')
    args=parser.parse_args()
    if args.language and args.workflow != 'diagnosis':
        parser.error('--language 仅用于月度诊断')
    language = args.language or 'zh'
    if args.workflow=='supervised':
        if args.mode not in (None,'rules'):
            parser.error('主管按问题分派目前只支持rules无模型后端')
        if not args.question or args.month or args.state or args.category:
            parser.error('主管分派需要--question，且目前不接受月份/州/品类筛选参数')
        from .supervised_workflow import run_supervised_workflow
        result=run_supervised_workflow(ANALYSIS_OUTPUTS,args.question)
        target=save_run(result,SUPERVISED_RUN_OUTPUTS)
        print(result['report'])
        print(f'\n保存至：{target}')
        if result['status']!='completed':
            parser.exit(2,'问题尚未完成，范围限制、缺项或失败原因已保存。\n')
        return
    if args.question:
        parser.error('--question仅用于--workflow supervised')
    if args.workflow=='analysis':
        if args.mode not in (None,'rules'):
            parser.error('六角色全局分析当前仅支持rules无模型后端')
        if args.month or args.state or args.category:
            parser.error('六角色分析使用全局已保存证据，不接受月份/州/品类筛选；局部诊断请使用--workflow diagnosis')
        from .analysis_workflow import run_analysis_workflow
        result=run_analysis_workflow(ANALYSIS_OUTPUTS)
        target=save_run(result,ANALYSIS_RUN_OUTPUTS)
        print(result['report'])
        print(f'\n保存至：{target}')
        if result['status']!='completed':
            parser.exit(2,'六角色顺序分析失败，详情已保存。\n')
        return
    if not args.month:
        parser.error('月度诊断需要--month YYYY-MM')
    if args.mode=='rules':
        parser.error('rules用于--workflow analysis；月度诊断使用reference或crew')
    request=DiagnosisRequest(args.month,tuple(args.state),tuple(args.category))
    if args.mode=='crew':
        # Opt-out of optional runtime telemetry for this local project.
        os.environ.setdefault('OTEL_SDK_DISABLED','true')
        os.environ.setdefault('CREWAI_TRACING_ENABLED','false')
        try:
            from dotenv import load_dotenv
            load_dotenv(AGENT_ROOT/'.env',override=False)
            from .crew import run_monthly_crew
            result=run_monthly_crew(request,ANALYSIS_OUTPUTS,language=language)
        except (ImportError,RuntimeError,ValueError) as exc:
            parser.exit(2,f'CrewAI流程未完成：{exc}\n请核对模型与数据配置；可用 --mode reference 单独运行确定性统计。\n')
    else:
        result=run_reference(ANALYSIS_OUTPUTS,request,language)
    target=save_run(result,RUN_OUTPUTS)
    print(result['report'])
    print(f'\nEnregistré dans : {target}' if language == 'fr' else f'\n保存至：{target}')

if __name__=='__main__':
    main()
