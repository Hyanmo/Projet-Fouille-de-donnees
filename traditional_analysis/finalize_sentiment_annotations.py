#!/usr/bin/env python3
from pathlib import Path
import argparse
from olist_analysis.annotation_schema import upgrade_annotations


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='添加情感方向/强度与混合标记，保留原始人工判断')
    parser.add_argument('--source',type=Path,default=root/'outputs/neutral_review/review_samples.csv')
    parser.add_argument('--output-dir',type=Path,default=root/'outputs/annotation_schema_v2')
    args = parser.parse_args()
    table,manifest = upgrade_annotations(args.source,args.output_dir)
    print(table[['sample_number','manual_label','manual_polarity_v2','sentiment_intensity','mixed_or_uncertain','annotation_status_v2']].to_string(index=False))
    print('Saved:',args.output_dir.resolve())


if __name__ == '__main__':
    main()
