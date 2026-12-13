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
    guide = '''# 情感方向与强度：最终标注规范 v2

方向、强度、混合/不确定分别保存。此规范适用于人工复核，不是已训练的强度预测器。

| 字段 | 允许值 | 含义 |
|---|---|---|
| manual_polarity_v2 | positive / negative / neutral / 空 | 文本评价方向；明确弱正面仍为正面，弱负面仍为负面 |
| sentiment_intensity | weak / medium / strong / none / unspecified / 空 | 弱、中、强；中性为none；方向明确但未说明强度为unspecified；未标注留空 |
| mixed_or_uncertain | none / mixed / uncertain | 是否正负混合或无法判断，不与中性混为一类 |
| annotation_status_v2 | labeled / intensity_pending / mixed_pending / needs_review / unlabeled | 当前标注完成程度 |
| intensity_source | explicit_manual_weak / explicit_manual_medium / explicit_manual_strong / not_applicable_neutral / needs_confirmation / needs_review / unlabeled | 推导依据或待确认原因 |

## 使用规则

- “中性，但偏向负面，情绪不大”按新规范记为negative + weak；原中文判断完整保存在manual_label。
- 只有“偏负面”或“负面”，没有明确强度描述时，记为negative + unspecified，不凭措辞猜强度。
- “正面”同理，强度未说明就待确认；不根据review_score或reviewer_note中的1～5分推断强弱。
- 明确中性记为neutral + none；正负混合单独标mixed，方向暂留空待复核；无法理解或未标注也不强行当中性。
- 不从模型置信度或SVM分数推导强度；置信度表示对类别判断的把握，强度是文字表达的程度。
- 当前没有逐条重新解读评论或覆盖你的原判断，只把明确写出的方向/强度结构化。
- 现有三分类模型、星级弱标签、所有旧实验和历史分数保持不变；这次不重新训练或计算“强度准确率”。

## 版本与历史结果

旧manual_label、reviewer_note以及全部原字段保留；更新前原CSV字节备份为review_samples_before.csv。
旧manual_review_audit报告采用当时“中性但偏负面按主标签中性”的v1口径，仅作为历史结果，不能当作本v2规范的评估。
后续如需按v2训练，应显式使用manual_polarity_v2，并另建实验和评估划分；现有审计脚本仍复现历史v1口径。

## 标注示例

| 文字 | 方向 | 强度/状态 |
|---|---|---|
| 有些瑕疵，有点介意 | negative | weak |
| 挺满意 | positive | 需要标注者确认强度 |
| 昨天收到包裹 | neutral | none |
| 商品很好，但发错颜色 | 待整体判断 | mixed |
| 错字太多，无法确定句意 | 空 | uncertain |

这部分分析到此收尾；以后补充强度时，可直接在review_samples.csv的新版列中填写，不必修改原中文判断。

参考：[Stanford情感树库论文](https://aclanthology.org/D13-1170.pdf)、[AWS中性与混合定义](https://docs.aws.amazon.com/comprehend/latest/dg/how-sentiment.html)。
'''
    (output/'annotation_guide_zh.md').write_text(guide,encoding='utf-8')
    lines = ['# 情感强度字段更新完成','',
        f'- 共{len(after)}条复核记录，原判断与备注全部保留。',
        f'- 强度weak：{counts["intensity"].get("weak",0)}条；中性none：{counts["intensity"].get("none",0)}条。',
        f'- 强度待确认unspecified：{counts["intensity"].get("unspecified",0)}条；未标注：{counts["status"].get("unlabeled",0)}条。',
        f'- {converted_count}条明确写“偏负面、情绪不大”的记录按v2结构化为负面、强度弱；旧文字不变。',
        '- 没有从星级或模型置信度猜测强度，没有重训或重算旧指标。',
        '- 新字段已加入原review_samples.csv，另有简化视图review_annotations_v2.csv。',
        '- 旧实验保留其原口径；新字段和原备份分别带版本记录。','']
    (output/'summary_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    write_reading(after,output)
    return after,manifest



def write_reading(table,output_dir):
    output = Path(output_dir)
    direction = {'positive':'正面','negative':'负面','neutral':'中性','':'待确认'}
    intensity = {'weak':'弱','medium':'中','strong':'强','none':'无明显情绪',
                 'unspecified':'强度待确认','':'未标注'}
    lines = ['# 人工复核：方向与强度 v2','',
        '保留你的原判断与备注；新规范把明确弱负面归为负面、强度弱。没有说明强度的记录不根据星级猜测。',
        '旧模型预测仅作查看，历史分数未按本规范重算。','']
    for row in table.to_dict('records'):
        text = str(row.get('review_comment_message','')).replace('\r',' ').replace('\n',' ')
        lines += [f'## 样本{row["sample_number"]}',
            f'- 你的原判断：{row["manual_label"] or "未填写"}；备注：{row["reviewer_note"] or "未填写"}',
            f'- v2方向：{direction[row["manual_polarity_v2"]]}；强度：{intensity[row["sentiment_intensity"]]}；混合/不确定：{row["mixed_or_uncertain"]}',
            '',f'> {text}','',f'中文参考：{row.get("translation_zh", "")}', '']
    (output/'review_samples_reading_zh.md').write_text('\n'.join(lines),encoding='utf-8')
