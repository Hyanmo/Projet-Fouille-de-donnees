"""Paths shared by the CLI and dashboard; independent of the working directory."""
from pathlib import Path
AGENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = AGENT_ROOT.parent
ANALYSIS_OUTPUTS = PROJECT_ROOT / 'traditional_analysis' / 'outputs'
RUN_OUTPUTS = AGENT_ROOT / 'outputs' / 'sales_diagnosis'
ANALYSIS_RUN_OUTPUTS = AGENT_ROOT / 'outputs' / 'analysis_workflow'
SUPERVISED_RUN_OUTPUTS = AGENT_ROOT / 'outputs' / 'supervised_workflow'
