#!/usr/bin/env python3
from pathlib import Path
import argparse
from olist_analysis.data import load_tables,prepare
from olist_analysis.svm_earlystop import run_comparison


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='SVM调参及CNN/GRU宽松早停对照')
    parser.add_argument('--raw-dir',type=Path,default=root/'data/raw')
    parser.add_argument('--output-dir',type=Path,default=root/'outputs/svm_earlystop')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    tables,_ = load_tables(args.raw_dir)
    orders,_,_ = prepare(tables)
    validation,test = run_comparison(orders,args.output_dir,root/'outputs/tuning',root/'outputs',args.resume)
    print('\nValidation:\n',validation.to_string(index=False))
    print('\nTest:\n',test[['model','variant','accuracy','macro_f1','selected']].to_string(index=False))
    print('Saved:',args.output_dir.resolve())



if __name__ == '__main__':
    main()
