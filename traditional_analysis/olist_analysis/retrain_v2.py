"""Refit frozen polarity models using explicit V2 human labels, keeping test labels fixed."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix
from .annotation_schema import VERSION
from .manual_audit import same_review_text
from .sentiment import prepare_comments,chronological_split,vectorizer,LABELS
from .neutral_review import fit_weighted_svm,neutral_metrics
from .neutral_rules import neutral_bias_predict
from .svm_earlystop import make_features
from .textcnn import train_textcnn
from .textrnn import train_gru
from .tuning import train_mlp,fingerprint,save_json


def parse_v2_annotations(samples):
    required = {'order_id','manual_polarity_v2','sentiment_intensity','mixed_or_uncertain','annotation_schema'}
    if required-set(samples):
        raise ValueError(f'缺少V2字段：{sorted(required-set(samples))}')
    if samples['order_id'].duplicated().any():
        raise ValueError('V2标注order_id重复')
    result = samples.copy()
    for col in ['manual_polarity_v2','sentiment_intensity','mixed_or_uncertain']:
        result[col] = result[col].astype(str).str.strip().str.lower()
    if not result['annotation_schema'].eq(VERSION).all():
        raise ValueError('不支持的标注版本')
    values = {'manual_polarity_v2':set(LABELS)|{''},
              'sentiment_intensity':{'weak','medium','strong','none','unspecified',''},
              'mixed_or_uncertain':{'none','mixed','uncertain'}}
    for col,allowed in values.items():
        if not result[col].isin(allowed).all():
            raise ValueError(f'{col}存在未知值，请核对标注')
    if (result['manual_polarity_v2'].eq('neutral') & ~result['sentiment_intensity'].eq('none')).any():
        raise ValueError('中性强度应为none，不可标成弱正面或弱负面')
    if (result['manual_polarity_v2'].isin(['positive','negative']) & result['sentiment_intensity'].eq('none')).any():
        raise ValueError('有正负方向但未确认强度时应使用unspecified，不是none')
    result['eligible_for_polarity'] = (result['manual_polarity_v2'].isin(LABELS)
                                       & result['mixed_or_uncertain'].eq('none'))
    result['skip_reason'] = np.select([
        result['manual_polarity_v2'].eq(''), result['mixed_or_uncertain'].eq('mixed'),
        result['mixed_or_uncertain'].eq('uncertain')],
        ['polarity_missing','mixed_pending','uncertain_pending'],default='')
    return result


def apply_v2_labels(training,annotations,test_ids):
    eligible = annotations.loc[annotations['eligible_for_polarity']]
    ids = set(eligible['order_id'])
    if ids & set(test_ids):
        raise ValueError('V2人工标签含测试记录，禁止加入训练')
    if not ids <= set(training['order_id']):
        raise ValueError('V2人工标签有未知训练记录')
    excluded = set(annotations.loc[~annotations['eligible_for_polarity'],'order_id'])
    result = training.loc[~training['order_id'].isin(excluded)].copy()
    result['training_label_v2'] = result['sentiment_label']
    result['label_source'] = 'rating_weak'
    result['manual_intensity'] = ''
    lookup = eligible.set_index('order_id')
    mask = result['order_id'].isin(ids)
    result.loc[mask,'training_label_v2'] = result.loc[mask,'order_id'].map(lookup['manual_polarity_v2'])
    result.loc[mask,'manual_intensity'] = result.loc[mask,'order_id'].map(lookup['sentiment_intensity'])
    result.loc[mask,'label_source'] = 'human_v2'
    return result


def run_retrain_v2(orders,annotation_path,outputs_dir,output_dir):
    outputs,output,annotation_path = Path(outputs_dir),Path(output_dir),Path(annotation_path)
    if (output/'manifest.json').exists():
        raise ValueError('V2实验目录已存在，请指定新目录以保留历史结果')
    raw_samples = pd.read_csv(annotation_path,keep_default_na=False)
    annotations = parse_v2_annotations(raw_samples)
    comments = prepare_comments(orders)
    train,validation,test = chronological_split(comments)
    prior_manifest = json.loads((outputs/'neutral_review/manifest.json').read_text())
    if fingerprint(comments)!=prior_manifest['data_fingerprint']:
        raise ValueError('原实验数据发生变化，不能仅归因于V2标签更正')
    lookup = comments.set_index('order_id')
    for row in annotations.itertuples():
        if row.order_id not in lookup.index:
            raise ValueError('V2标注含未知订单')
        original = lookup.loc[row.order_id]
        if not same_review_text(row.review_comment_message,original['review_comment_message']):
            raise ValueError('V2评论原文发生变化，请先核对')
    combined = apply_v2_labels(pd.concat([train,validation]),annotations,test['order_id'])
    changed = combined.loc[combined['training_label_v2'].ne(combined['sentiment_label'])].copy()
    eligible = annotations.loc[annotations['eligible_for_polarity']]
    old_v1 = pd.read_csv(outputs/'manual_review_audit/normalized_annotations.csv',keep_default_na=False)
    agreement = eligible.merge(old_v1[['order_id','manual_primary']],on='order_id',how='left',validate='one_to_one')
    changed_from_v1 = int((agreement['manual_polarity_v2']!=agreement['manual_primary']).sum())
    tuning = json.loads((outputs/'tuning/selected_configs.json').read_text())['models']
    neural_settings = json.loads((outputs/'svm_earlystop/selected_configs.json').read_text())['neural']
    rules = json.loads((outputs/'neutral_review/selected_rules.json').read_text())['rules']
    configs = {'svm_baseline':rules['baseline'],'svm_neutral_adjusted':rules['neutral_focused'],
               'mlp_tuned':tuning['mlp'],'textcnn_tuned':neural_settings['textcnn'],'gru_tuned':neural_settings['gru']}
    manifest = {'label_schema':VERSION,'annotation_path':str(annotation_path.resolve()),
        'annotation_sha256':hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'data_fingerprint':fingerprint(comments),
        'versions':{name:importlib.metadata.version(name) for name in ['numpy','pandas','scikit-learn','torch']},
        'human_polarity_rows':len(eligible),'skipped_rows':len(annotations)-len(eligible),
        'excluded_reviewed_ids':annotations.loc[~annotations['eligible_for_polarity'],'order_id'].tolist(),
        'excluded_reviewed_rows':len(train)+len(validation)-len(combined),
        'changed_from_rating_labels':len(changed),'changed_from_v1_human':changed_from_v1,
        'training_rows':len(combined),'remaining_rating_weak_rows':int(combined['label_source'].eq('rating_weak').sum()),
        'configs_frozen_before_test':True,'hyperparameter_search':False,
        'intensity_model_trained':False,'intensity_reason':'Only weak/none labels present; medium/strong not annotated',
        'intensity_counts':eligible['sentiment_intensity'].value_counts().to_dict(),
        'polarity_counts':eligible['manual_polarity_v2'].value_counts().to_dict(),
        'default_model':'svm_neutral_adjusted','default_selection':'Frozen from preceding neutral-focus experiment; not chosen by new test scores',
        'configs':configs,'splits':{name:{'rows':len(f),'fingerprint':fingerprint(f)} for name,f in
             [('train',train),('validation',validation),('test',test)]}}
    (output/'models').mkdir(parents=True,exist_ok=True)
    save_json(output/'manifest.json',manifest)
    annotations.to_csv(output/'v2_annotations_used.csv',index=False,encoding='utf-8-sig')
    cols = ['order_id','sentiment_label','training_label_v2','label_source','manual_intensity']
    combined[cols].to_csv(output/'training_label_provenance.csv',index=False,encoding='utf-8-sig')
    changed[['order_id','review_comment_message','review_score']+cols[1:]].to_csv(output/'applied_label_changes.csv',index=False,encoding='utf-8-sig')
    features = make_features('word_char')
    x_svm = features.fit_transform(combined['normalized_text'])
    xt_svm = features.transform(test['normalized_text'])
    mlp_features = vectorizer()
    x_mlp = mlp_features.fit_transform(combined['normalized_text'])
    xt_mlp = mlp_features.transform(test['normalized_text'])
    rows,predictions,reports,confusions,histories = [],[],[],[],[]
    for name in configs:
        print('V2 retraining:',name,flush=True)
        if name.startswith('svm_'):
            setting = configs[name]
            model,seconds,converged = fit_weighted_svm(x_svm,combined['training_label_v2'],setting['neutral_multiplier'])
            predicted = neutral_bias_predict(model.decision_function(xt_svm),model.classes_,setting['bias'])
            bundle = {'classifier':model,'vectorizer':features,'input_kind':'tfidf',
                      'decision_rule':{'kind':'neutral_bias','bias':setting['bias']},'neutral_multiplier':setting['neutral_multiplier']}
            epochs = None
        elif name=='mlp_tuned':
            setting = configs[name]
            model,h,epochs,seconds = train_mlp(x_mlp,combined['training_label_v2'],setting['config'],epochs=setting['epochs'])
            predicted = model.predict(xt_mlp)
            bundle = {'classifier':model,'vectorizer':mlp_features,'input_kind':'tfidf'}
            histories.append(pd.DataFrame(h).assign(model=name))
        else:
            setting = configs[name]
            trainer = train_textcnn if name=='textcnn_tuned' else train_gru
            model,h,seconds = trainer(combined['normalized_text'],combined['training_label_v2'],
                epochs=setting['epochs'],config=setting['config'])
            epochs = model.epochs
            predicted = model.predict(test['normalized_text'])
            model.save(output/'models'/f'{name}.pt')
            bundle = {'classifier':model,'vectorizer':None,'input_kind':'sequence'}
            histories.append(pd.DataFrame(h).assign(model=name))
        bundle.update(model_name=name,label_schema=VERSION,
            annotation_sha256=manifest['annotation_sha256'],training_label_changes=len(changed),
            intensity_mode='manual_metadata_only',training_end=str(combined['text_date'].max()))
        joblib.dump(bundle,output/'models'/f'{name}.joblib')
        if name==manifest['default_model']:
            joblib.dump(bundle,output/'models/sentiment_selected.joblib')
        rows.append({'model':name,'label_policy':'human_v2','fit_seconds':seconds,'epochs':epochs,
                     **neutral_metrics(test['sentiment_label'],predicted)})
        frame = test[['order_id','text_date','review_score','sentiment_label','review_comment_message']].copy()
        frame['model'],frame['prediction'] = name,predicted
        predictions.append(frame)
        report = pd.DataFrame(classification_report(test['sentiment_label'],predicted,labels=LABELS,
             output_dict=True,zero_division=0)).T.reset_index(names='label')
        reports.append(report.assign(model=name))
        confusion = pd.DataFrame(confusion_matrix(test['sentiment_label'],predicted,labels=LABELS),
             index=LABELS,columns=LABELS).reset_index(names='actual')
        confusions.append(confusion.assign(model=name))
    current = pd.DataFrame(rows)
    # Read historical evaluation tables only after the new fits; do not select a model by test scores.
    old = pd.read_csv(outputs/'neutral_review/test_comparison.csv')
    historical=[]
    for rule,name in [('baseline','svm_baseline'),('neutral_focused','svm_neutral_adjusted')]:
        row=old.loc[old['rule'].eq(rule)].iloc[0].to_dict()
        row.update(model=name,label_policy='rating_weak_only')
        historical.append(row)
    old_neural = pd.read_csv(outputs/'tuning/test_comparison.csv')
    for model,name in [('mlp','mlp_tuned'),('textcnn','textcnn_tuned'),('gru','gru_tuned')]:
        row=old_neural.loc[old_neural['model'].eq(model)&old_neural['variant'].eq('tuned')].iloc[0].to_dict()
        row.update(model=name,label_policy='rating_weak_only')
        historical.append(row)
    old_manual = pd.read_csv(outputs/'manual_review_audit/fixed_test_comparison.csv')
    for rule,name in [('baseline','svm_baseline'),('neutral_focused','svm_neutral_adjusted')]:
        row=old_manual.loc[old_manual['rule'].eq(rule)&old_manual['version'].eq('after_manual')].iloc[0].to_dict()
        row.update(model=name,label_policy='human_v1')
        historical.append(row)
    original_test = pd.read_csv(outputs/'neutral_review/test_predictions.csv').query("rule == 'baseline'")
    if original_test['order_id'].tolist()!=test['order_id'].tolist() or original_test['sentiment_label'].tolist()!=test['sentiment_label'].tolist():
        raise ValueError('历史测试记录或标签不同，不能比较')
    comparison = pd.concat([pd.DataFrame(historical),current],ignore_index=True)
    comparison.to_csv(output/'test_comparison.csv',index=False,encoding='utf-8-sig')
    current.to_csv(output/'v2_test_metrics.csv',index=False,encoding='utf-8-sig')
    pd.concat(predictions,ignore_index=True).to_csv(output/'test_predictions.csv',index=False,encoding='utf-8-sig')
    pd.concat(reports,ignore_index=True).to_csv(output/'class_metrics.csv',index=False,encoding='utf-8-sig')
    pd.concat(confusions,ignore_index=True).to_csv(output/'confusion.csv',index=False,encoding='utf-8-sig')
    pd.concat(histories,ignore_index=True).to_csv(output/'training_history.csv',index=False,encoding='utf-8-sig')
    if hashlib.sha256(annotation_path.read_bytes()).hexdigest()!=manifest['annotation_sha256']:
        raise ValueError('训练期间标注文件变化，请重新建立实验')
    save_json(output/'completion.json',{'status':'complete','models':len(current),'label_schema':VERSION})
    return comparison
