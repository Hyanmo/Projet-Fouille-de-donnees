"""Versioned human polarity/intensity fields, without guessing intensity from stars."""
from pathlib import Path
import hashlib
import json
import shutil
import pandas as pd

VERSION = 'polarity_intensity_v2'
FIELDS = ['manual_polarity_v2','sentiment_intensity','mixed_or_uncertain',
          'annotation_status_v2','intensity_source','annotation_schema']


def derive_fields(raw_label):
    raw = str(raw_label).strip()
    low = raw.lower()
    polarity,intensity,flag,status,source = '','','uncertain','unlabeled','unlabeled'
    if raw:
        if low in ['mixed','混合'] or any(x in raw for x in ['正负混合','褒贬参半']):
            flag,status,source = 'mixed','mixed_pending','needs_review'
        elif low in ['unsure','uncertain'] or any(x in raw for x in ['不确定','无法判断','无法确定']):
            status,source = 'needs_review','needs_review'
        else:
            negative = '负面' in raw or low=='negative'
            positive = '正面' in raw or low=='positive'
            if negative and positive:
                flag,status,source = 'mixed','mixed_pending','needs_review'
            else:
                if negative:
                    polarity = 'negative'
                elif positive:
                    polarity = 'positive'
                elif '中性' in raw or low=='neutral':
                    polarity = 'neutral'
                if polarity:
                    flag = 'none'
                    if polarity=='neutral':
                        intensity,status,source = 'none','labeled','not_applicable_neutral'
                    elif any(x in raw for x in ['情绪不大','轻微','弱','略微','有点']) or 'weak' in low:
                        intensity,status,source = 'weak','labeled','explicit_manual_weak'
                    elif any(x in raw for x in ['强烈','非常强','极强']) or 'strong' in low:
                        intensity,status,source = 'strong','labeled','explicit_manual_strong'
                    elif '中等' in raw or 'medium' in low:
                        intensity,status,source = 'medium','labeled','explicit_manual_medium'
                    else:
                        intensity,status,source = 'unspecified','intensity_pending','needs_confirmation'
                else:
                    status,source = 'needs_review','needs_review'
    return dict(zip(FIELDS,[polarity,intensity,flag,status,source,VERSION]))


def upgrade_annotations(source_path,output_dir):
    source,output = Path(source_path),Path(output_dir)
    if output.exists():
        raise ValueError('标注版本目录已存在，请指定新目录，避免覆盖备份')
    before = pd.read_csv(source,keep_default_na=False)
    if before['order_id'].duplicated().any():
        raise ValueError('order_id重复，不能安全更新标注')
    if any(field in before for field in FIELDS):
        raise ValueError('此CSV已含新版标注字段，拒绝覆盖人工可能补充的内容')
    output.mkdir(parents=True)
    backup = output/'review_samples_before.csv'
    shutil.copy2(source,backup)
    derived = pd.DataFrame([derive_fields(value) for value in before['manual_label']])
    after = pd.concat([before.reset_index(drop=True),derived],axis=1)
    # Check every existing value before changing the source; original bytes remain in backup.
    pd.testing.assert_frame_equal(before.reset_index(drop=True),after[before.columns])
    after.to_csv(source,index=False,encoding='utf-8-sig')
    core = ['sample_number','order_id','review_score','translation_zh','manual_label','reviewer_note']+FIELDS
    after[core].to_csv(output/'review_annotations_v2.csv',index=False,encoding='utf-8-sig')
    converted_count = int((before['manual_label'].str.startswith('中性')
        & derived['manual_polarity_v2'].eq('negative')
        & derived['sentiment_intensity'].eq('weak')).sum())
    counts = {'converted_weak_negative':converted_count,'rows':len(after),'polarity':after['manual_polarity_v2'].value_counts(dropna=False).to_dict(),
              'intensity':after['sentiment_intensity'].value_counts(dropna=False).to_dict(),
              'status':after['annotation_status_v2'].value_counts(dropna=False).to_dict()}
    manifest = {'schema':VERSION,'source':str(source.resolve()),'backup':str(backup.resolve()),
        'backup_sha256':hashlib.sha256(backup.read_bytes()).hexdigest(),
        'updated_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'old_columns_preserved':True,'models_retrained':False,'historical_metrics_recomputed':False,
        'counts':counts}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return after,manifest
