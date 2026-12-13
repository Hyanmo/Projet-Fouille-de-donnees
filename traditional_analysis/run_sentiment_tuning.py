#!/usr/bin/env python3
"""Run the predefined 18-trial CPU tuning experiment; --resume continues interrupted runs."""
from pathlib import Path
import argparse
from olist_analysis.data import load_tables, prepare
from olist_analysis.tuning import run_tuning


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='情感分类：初始化、学习率与验证集早停调优')
    parser.add_argument('--raw-dir', type=Path, default=root/'data/raw')
    parser.add_argument('--output-dir', type=Path, default=root/'outputs/tuning')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    tables, _ = load_tables(args.raw_dir)
    orders, _, _ = prepare(tables)
    _, validation, test = run_tuning(orders, args.output_dir, resume=args.resume, baseline_dir=root/'outputs')
    print('\nValidation results:\n',validation.to_string(index=False))
    print('\nTest results:\n',test[['model','variant','accuracy','macro_f1','selected']].to_string(index=False))
    print('Saved:',args.output_dir.resolve())


if __name__ == '__main__':
    main()
