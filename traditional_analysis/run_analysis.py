#!/usr/bin/env python3
"""Usage: python run_analysis.py --raw-dir data/raw --output-dir outputs"""
from pathlib import Path
import argparse
from olist_analysis.pipeline import run


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Olist 传统数据分析（无需大模型）')
    parser.add_argument('--raw-dir', type=Path, default=root / 'data' / 'raw')
    parser.add_argument('--output-dir', type=Path, default=root / 'outputs')
    parser.add_argument('--model-start', default='2017-01', help='建模起始月份 YYYY-MM')
    parser.add_argument('--model-end', default='2018-07', help='建模结束月份 YYYY-MM')
    args = parser.parse_args()
    try:
        results, _, _ = run(args.raw_dir, args.output_dir, args.model_start, args.model_end)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f'{error}\n')
    print(f'完成：{len(results)} 份分析表；输出目录：{args.output_dir.resolve()}')
    print(f'中文报告：{(args.output_dir / "report_zh.md").resolve()}')


if __name__ == '__main__':
    main()
