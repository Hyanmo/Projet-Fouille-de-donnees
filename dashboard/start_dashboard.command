#!/bin/zsh
set -e
board_dir="${0:A:h}"
cd "$board_dir"
if [[ ! -x .venv/bin/python ]]; then
  print '请先按 dashboard/README.md 创建看板环境并安装依赖。'
  read '?按回车退出'
  exit 1
fi
exec .venv/bin/python -m streamlit run app.py --server.address=127.0.0.1 --server.headless=false --browser.gatherUsageStats=false
