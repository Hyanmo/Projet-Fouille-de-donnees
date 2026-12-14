#!/usr/bin/env python3
from pathlib import Path
import argparse
from olist_analysis.data import load_tables,prepare
from olist_analysis.retrain_v2 import run_retrain_v2
from olist_analysis.annotation_schema import VERSION
from olist_analysis.sentiment import prepare_comments, chronological_split
import pandas as pd


def main():
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description='使用V2人工情感方向重训固定模型配置')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--annotations',type=Path,help='本地 V2 人工标注 CSV，须含已核对的评论原文')
    mode.add_argument('--prepare-annotations',type=Path,help='从非测试数据抽样，创建新的待人工标注 CSV')
    parser.add_argument('--include-neural', action='store_true', help='同时重跑 V2 的 MLP、TextCNN 和 GRU')
    parser.add_argument('--raw-dir',type=Path,default=root/'data/raw')
    parser.add_argument('--output-dir',type=Path,default=root/'outputs/retrain_v2')
    args=parser.parse_args()
    tables,_=load_tables(args.raw_dir)
    orders,_,_=prepare(tables)
    if args.prepare_annotations:
        train,validation,_=chronological_split(prepare_comments(orders))
        available=pd.concat([train,validation])
        samples=pd.concat([group.sample(min(len(group), 12),random_state=42)
                           for _,group in available.groupby('sentiment_label')])
        samples=samples.sample(frac=1,random_state=42)
        args.prepare_annotations.parent.mkdir(parents=True,exist_ok=True)
        with args.prepare_annotations.open('x',encoding='utf-8-sig',newline='') as dest:
            samples[['order_id','review_comment_message']].assign(
                manual_polarity_v2='',sentiment_intensity='',mixed_or_uncertain='uncertain',
                annotation_schema=VERSION).to_csv(dest,index=False)
        print(f'待人工判读：{len(samples)} 条；未填入方向和强度。')
        return
    result=run_retrain_v2(orders,args.annotations,args.output_dir,include_neural=args.include_neural)
    print(result[['model','label_policy','accuracy','macro_f1']].to_string(index=False))
    print('Saved:',args.output_dir.resolve())


if __name__=='__main__':
    main()
