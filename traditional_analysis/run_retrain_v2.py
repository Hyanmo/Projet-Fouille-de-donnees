#!/usr/bin/env python3
from pathlib import Path
import argparse
from olist_analysis.data import load_tables,prepare
from olist_analysis.retrain_v2 import run_retrain_v2


def main():
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description='使用V2人工情感方向重训固定模型配置')
    parser.add_argument('--annotations',type=Path,default=root/'outputs/neutral_review/review_samples.csv')
    parser.add_argument('--output-dir',type=Path,default=root/'outputs/retrain_v2')
    args=parser.parse_args()
    tables,_=load_tables(root/'data/raw')
    orders,_,_=prepare(tables)
    result=run_retrain_v2(orders,args.annotations,root/'outputs',args.output_dir)
    print(result[['model','label_policy','accuracy','macro_f1']].to_string(index=False))
    print('Saved:',args.output_dir.resolve())


if __name__=='__main__':
    main()
