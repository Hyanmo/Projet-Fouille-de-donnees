"""Audit human labels and refit frozen SVM configurations without test-label leakage."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix
from .sentiment import prepare_comments,chronological_split,scores,LABELS,predict_sentiment_bundle
from .svm_earlystop import make_features
from .neutral_review import fit_weighted_svm,neutral_metrics
from .neutral_rules import neutral_bias_predict
from .tuning import fingerprint,save_json


def same_review_text(a,b):
    # Spreadsheet editors commonly convert CRLF inside CSV cells to LF.
    def canonical(value):
        return str(value).replace('\r\n','\n').replace('\r','\n')
    return canonical(a)==canonical(b)


def normalize_annotation(value):
    raw = str(value).strip()
    if not raw:
        return {'manual_primary':'','secondary_label':'','ambiguous':False,'status':'missing','allowed_labels':[]}
    low = raw.lower()
    primary = ''
    if raw.startswith('中性') or low=='neutral':
        primary = 'neutral'
    elif raw.startswith(('负面','偏负面')) or low=='negative':
        primary = 'negative'
    elif raw.startswith(('正面','偏正面')) or low=='positive':
        primary = 'positive'
    secondary = ''
    if primary == 'neutral':
        if '负面' in raw:
            secondary = 'negative'
        elif '正面' in raw:
            secondary = 'positive'
    allowed = [primary] if primary else []
    if secondary:
        allowed.append(secondary)
    return {'manual_primary':primary,'secondary_label':secondary,'ambiguous':bool(secondary),
            'status':'labeled' if primary else 'unmapped','allowed_labels':allowed}


def annotation_table(samples):
    if samples['order_id'].duplicated().any():
        raise ValueError('人工标注中order_id重复，请先核对')
    original = samples.copy()
    original['manual_label_raw'] = original['manual_label']
    parsed = pd.DataFrame([normalize_annotation(value) for value in original['manual_label']])
    original = pd.concat([original.reset_index(drop=True),parsed],axis=1)
    original['differs_from_rating_label'] = (original['status'].eq('labeled')
        & original['manual_primary'].ne(original['sentiment_label']))
    original['allowed_labels_json'] = original['allowed_labels'].apply(json.dumps)
    return original


def audit_stored_predictions(annotations):
    labeled = annotations.loc[annotations['status'].eq('labeled')].copy()
    metrics,details = [],[]
    policies = [('primary',labeled),('clear_only',labeled.loc[~labeled['ambiguous']])]
    for policy,frame in policies:
        if frame.empty:
            continue
        for name,column in [('original_svm','baseline_prediction'),('neutral_adjusted','prediction')]:
            report = neutral_metrics(frame['manual_primary'],frame[column])
            metrics.append({'policy':policy,'model':name,'rows':len(frame),**report})
            per_class = pd.DataFrame(classification_report(frame['manual_primary'],frame[column],
                labels=LABELS,output_dict=True,zero_division=0)).T.reset_index(names='label')
            details.append(per_class.assign(policy=policy,model=name))
    for name,column in [('original_svm','baseline_prediction'),('neutral_adjusted','prediction')]:
        acceptable = [pred in allowed for pred,allowed in zip(labeled[column],labeled['allowed_labels'])]
        metrics.append({'policy':'allow_primary_or_secondary','model':name,'rows':len(labeled),
                        'accuracy':float(np.mean(acceptable)) if acceptable else np.nan})
    labeled['original_correct_primary'] = labeled['baseline_prediction'].eq(labeled['manual_primary'])
    labeled['adjusted_correct_primary'] = labeled['prediction'].eq(labeled['manual_primary'])
    labeled['comparison'] = np.select([
        ~labeled['original_correct_primary'] & labeled['adjusted_correct_primary'],
        labeled['original_correct_primary'] & ~labeled['adjusted_correct_primary']],
        ['improved','regressed'],default='unchanged')
    return pd.DataFrame(metrics),pd.concat(details,ignore_index=True),labeled


def run_manual_audit(orders,annotation_path,previous_dir,output_dir):
    output,previous,annotation_path = Path(output_dir),Path(previous_dir),Path(annotation_path)
    if (output/'manifest.json').exists():
        raise ValueError('人工复核审计目录已存在，请指定新输出目录，不覆盖已有实验')
    (output/'models').mkdir(parents=True,exist_ok=True)
    samples = pd.read_csv(annotation_path,keep_default_na=False)
    annotations = annotation_table(samples)
    if annotations['status'].eq('unmapped').any():
        unknown = annotations.loc[annotations['status'].eq('unmapped'),'manual_label_raw'].tolist()
        raise ValueError(f'不能安全映射的人工标签：{unknown}')
    metrics,class_metrics,labeled = audit_stored_predictions(annotations)
    comments = prepare_comments(orders)
    train,validation,test = chronological_split(comments)
    allowed_ids = set(train['order_id']) | set(validation['order_id'])
    if not set(labeled['order_id']) <= allowed_ids:
        raise ValueError('人工标注含测试或未知记录，不能加入训练后复用原测试集')
    frozen_predictions = pd.read_csv(previous/'validation_neutral_cases.csv').set_index('order_id')
    for row in samples.itertuples():
        if row.order_id not in frozen_predictions.index:
            raise ValueError('复核样本不是既有验证集记录')
        for col in ['baseline_prediction','prediction']:
            if getattr(row,col) != frozen_predictions.loc[row.order_id,col]:
                raise ValueError('历史预测列被更改，不能用于人工复核对照')
    original_comments = comments.set_index('order_id')
    for row in samples.itertuples():
        if row.order_id not in original_comments.index:
            raise ValueError('人工复核文件包含未知订单')
        record = original_comments.loc[row.order_id]
        if not same_review_text(row.review_comment_message,record['review_comment_message']) or row.sentiment_label != record['sentiment_label']:
            raise ValueError('复核文本或原标签发生变化，必须先核对数据来源')
    manifest = {'annotation_path':str(annotation_path.resolve()),
        'annotation_sha256':hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'data_fingerprint':fingerprint(comments),
        'mapping_policy':'Chinese neutral-leading-negative remains primary neutral; secondary retained',
        'labeled':len(labeled),'missing':int(annotations['status'].eq('missing').sum()),
        'ambiguous':int(labeled['ambiguous'].sum()),'label_changes':int(labeled['differs_from_rating_label'].sum()),
        'no_test_annotations_used':True,'hyperparameters_frozen':True,
        'splits':{name:{'rows':len(f),'fingerprint':fingerprint(f)} for name,f in
                  [('train',train),('validation',validation),('test',test)]}}
    save_json(output/'manifest.json',manifest)
    annotations.drop(columns='allowed_labels').to_csv(output/'normalized_annotations.csv',index=False,encoding='utf-8-sig')
    metrics.to_csv(output/'manual_sample_metrics.csv',index=False,encoding='utf-8-sig')
    class_metrics.to_csv(output/'manual_class_metrics.csv',index=False,encoding='utf-8-sig')
    labeled.drop(columns='allowed_labels').to_csv(output/'manual_prediction_comparison.csv',index=False,encoding='utf-8-sig')
    combined = pd.concat([train,validation]).copy()
    corrections = labeled.set_index('order_id')['manual_primary']
    mask = combined['order_id'].isin(corrections.index)
    combined['training_label'] = combined['sentiment_label']
    combined.loc[mask,'training_label'] = combined.loc[mask,'order_id'].map(corrections)
    changes = combined.loc[combined['training_label'].ne(combined['sentiment_label']),
        ['order_id','text_date','review_comment_message','sentiment_label','training_label']]
    assert len(changes)==manifest['label_changes']
    changes.to_csv(output/'applied_label_changes.csv',index=False,encoding='utf-8-sig')
    features = make_features('word_char')
    x = features.fit_transform(combined['normalized_text'])
    xt = features.transform(test['normalized_text'])
    rules = json.loads((previous/'selected_rules.json').read_text())['rules']
    old_test = pd.read_csv(previous/'test_predictions.csv')
    old_metrics = pd.read_csv(previous/'test_comparison.csv')
    test_rows,predictions,reports,confusions = [],[],[],[]
    for rule in ['baseline','neutral_focused']:
        setting = rules[rule]
        model,seconds,converged = fit_weighted_svm(x,combined['training_label'],setting['neutral_multiplier'])
        predicted = neutral_bias_predict(model.decision_function(xt),model.classes_,setting['bias'])
        old = old_test.loc[old_test['rule'].eq(rule)]
        if old['order_id'].tolist() != test['order_id'].tolist() or old['sentiment_label'].tolist() != test['sentiment_label'].tolist():
            raise ValueError('原测试记录或原测试标签不一致')
        prior = old_metrics.loc[old_metrics['rule'].eq(rule)].iloc[0].to_dict()
        prior.update(version='before_manual',rule=rule)
        test_rows.append(prior)
        test_rows.append({'rule':rule,'version':'after_manual',
            **neutral_metrics(test['sentiment_label'],predicted),'fit_seconds':seconds,'converged':converged,
            'changed_predictions':int((predicted!=old['prediction'].to_numpy()).sum())})
        bundle = {'model_name':'svm_with_manual_labels','vectorizer':features,'classifier':model,
            'input_kind':'tfidf','decision_rule':{'kind':'neutral_bias','bias':setting['bias']},
            'neutral_multiplier':setting['neutral_multiplier'],'rule':rule,
            'annotation_sha256':manifest['annotation_sha256'],'label_changes':len(changes),
            'training_end':str(combined['text_date'].max())}
        joblib.dump(bundle,output/'models'/f'{rule}.joblib')
        frame = test[['order_id','text_date','sentiment_label','review_comment_message']].copy()
        frame['rule'],frame['prediction'] = rule,predicted
        predictions.append(frame)
        report = pd.DataFrame(classification_report(test['sentiment_label'],predicted,labels=LABELS,
             output_dict=True,zero_division=0)).T.reset_index(names='label')
        reports.append(report.assign(rule=rule))
        confusion = pd.DataFrame(confusion_matrix(test['sentiment_label'],predicted,labels=LABELS),
             index=LABELS,columns=LABELS).reset_index(names='actual')
        confusions.append(confusion.assign(rule=rule))
        print(f'{rule}: {len(changes)} manual changes, fit={seconds:.1f}s, test macro F1={test_rows[-1]["macro_f1"]:.4f}',flush=True)
    comparison = pd.DataFrame(test_rows)
    comparison.to_csv(output/'fixed_test_comparison.csv',index=False,encoding='utf-8-sig')
    pd.concat(predictions,ignore_index=True).to_csv(output/'test_predictions.csv',index=False,encoding='utf-8-sig')
    pd.concat(reports,ignore_index=True).to_csv(output/'test_class_metrics.csv',index=False,encoding='utf-8-sig')
    pd.concat(confusions,ignore_index=True).to_csv(output/'test_confusion.csv',index=False,encoding='utf-8-sig')
    write_report(output,manifest,metrics,labeled,comparison)
    save_json(output/'completion.json',{'status':'complete','annotation_sha256':manifest['annotation_sha256']})
    # The user's annotation CSV is read-only throughout.
    assert hashlib.sha256(annotation_path.read_bytes()).hexdigest()==manifest['annotation_sha256']
    return metrics,comparison


def write_report(output,manifest,metrics,labeled,comparison):
    names = {'negative':'负面','neutral':'中性','positive':'正面','':'未填写'}
    lines = ['# 人工判断融合与提升核对','',
        f'- 已填写{manifest["labeled"]}条，留空{manifest["missing"]}条；其中{manifest["ambiguous"]}条标为中性但偏负面。',
        '- “中性但偏负面”按你写的主标签中性统计，同时保留负面次标签；没有将这些判断静默改成负面。',
        f'- {manifest["label_changes"]}条人工主标签与原评分弱标签不同；只在派生训练表中更正，未改动用户CSV或原始数据。',
        '- 样本来自之前按误判类型和长度抽出的验证集，已被用于边界选择，不是独立、随机的人工测试集。','',
        '## 原预测与人工判断的符合程度','']
    for policy,title in [('primary','按主标签'),('clear_only','仅明确标签，排除偏负面边界项'),
                         ('allow_primary_or_secondary','边界项允许主/次标签均可')]:
        lines.append(f'### {title}')
        for row in metrics.loc[metrics['policy'].eq(policy)].itertuples():
            lines.append(f'- {row.model}: {row.rows}条，符合率={row.accuracy:.2%}。')
        lines.append('')
    lines += ['这三种口径用于保留你判断中的边界信息，不能挑最高分口径作为模型泛化成绩。',
              '', '## 将人工主标签用于重训后的固定测试复评','',
              '- 这些人工记录都位于原训练/验证部分；重训沿用前80%的文本、固定SVM参数和分数偏置，测试记录和星级弱标签保持不变。',
              '- 既然人工样本已参与重训，就不使用它们在重训后的命中率证明提升。',
              '- 以下仍是6988条原评分标签测试，不是人工情感真值测试；少量更正导致的小幅波动不能证明真实情感识别整体提升。','']
    for row in comparison.itertuples():
        lines.append(f'- {row.rule} / {row.version}: Accuracy={row.accuracy:.2%}，宏F1={row.macro_f1:.4f}，中性F1={row.neutral_f1:.4f}。')
    lines += ['','## 逐条核对','']
    for row in labeled.itertuples():
        lines += [f'### 样本{row.sample_number}',f'- 你的原判断：{row.manual_label_raw}；备注：{row.reviewer_note}',
            f'- 统计主标签：{names[row.manual_primary]}；原模型：{names[row.baseline_prediction]}；中性调整版：{names[row.prediction]}；对比：{row.comparison}',
            f'- 中文参考：{row.translation_zh}',f'- 原文：{str(row.review_comment_message).replace(chr(10)," ").replace(chr(13)," ")}', '']
    lines += ['## 后续使用','',
        '- models/包含融合人工主标签后的两个SVM模型，可用predict_sentiment_bundle推理；旧模型全部保留。',
        '- normalized_annotations.csv保留原始文字判断、主标签、次标签和是否存在边界含义。',
        '- applied_label_changes.csv只列实际改动的训练目标；不更改review_score。',
        '- 建议先明确“中性但偏负面”是否应作为单独的轻微负面/混合类别，再扩大、随机抽取标注样本并留出新的人工评估集。','']
    (output/'report_zh.md').write_text('\n'.join(lines),encoding='utf-8')
