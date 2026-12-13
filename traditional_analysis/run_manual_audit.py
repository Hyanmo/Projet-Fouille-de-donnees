#!/usr/bin/env python3
from pathlib import Path
import argparse
from olist_analysis.data import load_tables,prepare
from olist_analysis.manual_audit import run_manual_audit


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='融合人工判断，核对预测并用固定测试集复评')
    parser.add_argument('--annotations',type=Path,default=root/'outputs/neutral_review/review_samples.csv')
    parser.add_argument('--output-dir',type=Path,default=root/'outputs/manual_review_audit')
    args = parser.parse_args()
    tables,_ = load_tables(root/'data/raw')
    orders,_,_ = prepare(tables)
    manual,test = run_manual_audit(orders,args.annotations,root/'outputs/neutral_review',args.output_dir)
    print('Manual audit:\n',manual[['policy','model','rows','accuracy']].to_string(index=False))
    print('Fixed weak-label test:\n',test[['rule','version','accuracy','macro_f1','neutral_f1']].to_string(index=False))
    print('Saved:',args.output_dir.resolve())


if __name__ == '__main__':
    main()
