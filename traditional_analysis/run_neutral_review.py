#!/usr/bin/env python3
from pathlib import Path
import argparse
from olist_analysis.neutral_review import run_neutral_review,render_samples
from olist_analysis.data import load_tables,prepare


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='中性类权重/边界调优与评论人工复核')
    parser.add_argument('--raw-dir',type=Path,default=root/'data/raw')
    parser.add_argument('--output-dir',type=Path,default=root/'outputs/neutral_review')
    parser.add_argument('--render-only',action='store_true',help='仅更新CSV中的译文，不覆盖人工标注')
    args = parser.parse_args()
    if args.render_only:
        print('Updated sample rows:',len(render_samples(args.output_dir)))
        return
    tables,_ = load_tables(args.raw_dir)
    orders,_,_ = prepare(tables)
    result = run_neutral_review(orders,args.output_dir,root/'outputs/svm_earlystop')
    print(result.to_string(index=False))
    print('Saved:',args.output_dir.resolve())


if __name__ == '__main__':
    main()
