"""Neutral review inspection and validation-only class-weight/margin search."""
from pathlib import Path
from time import perf_counter
import hashlib
import importlib.metadata
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import precision_recall_fscore_support,classification_report,confusion_matrix
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits
from .sentiment import prepare_comments,chronological_split,scores,LABELS
from .svm_earlystop import make_features
from .neutral_rules import neutral_bias_predict
from .tuning import fingerprint,save_json

MULTIPLIERS = [0.5,1.,1.5,2.,3.]
BIASES = [-0.4,-0.2,0.,0.2,0.4,0.6,0.8]


def neutral_metrics(actual,predicted):
    precision,recall,f1,support = precision_recall_fscore_support(
        actual,predicted,labels=['neutral'],zero_division=0)
    return {**scores(actual,predicted),'neutral_precision':float(precision[0]),
            'neutral_recall':float(recall[0]),'neutral_f1':float(f1[0]),'neutral_support':int(support[0])}


def choose_rules(grid,max_macro_drop=0.01,max_accuracy_drop=0.03):
    base = grid.loc[grid['neutral_multiplier'].eq(1.) & grid['bias'].eq(0.)].iloc[0]
    result = grid.copy()
    result['eligible'] = (result['macro_f1'].ge(base['macro_f1']-max_macro_drop-1e-12)
                          & result['accuracy'].ge(base['accuracy']-max_accuracy_drop-1e-12))
    available = result.loc[result['eligible']]
    macro = available.sort_values(['macro_f1','neutral_f1','trial_id'],ascending=[False,False,True]).iloc[0]
    focused = available.sort_values(['neutral_f1','macro_f1','trial_id'],ascending=[False,False,True]).iloc[0]
    return result,{'baseline':base.to_dict(),'macro_balanced':macro.to_dict(),'neutral_focused':focused.to_dict()}


def fit_weighted_svm(x,y,multiplier):
    if multiplier == 1.:
        weights = 'balanced'
    else:
        classes = np.unique(y)
        weights = dict(zip(classes,compute_class_weight('balanced',classes=classes,y=np.asarray(y))))
        weights['neutral'] *= multiplier
    model = LinearSVC(C=0.1,class_weight=weights,random_state=42,max_iter=10000)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=2):
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(x,y)
    return model,perf_counter()-start,not any(issubclass(w.category,ConvergenceWarning) for w in caught)


def add_scores(frame,model,features,bias):
    result = frame.copy()
    decision = model.decision_function(features)
    for i,label in enumerate(model.classes_):
        result[f'score_{label}'] = decision[:,i]
    result['prediction'] = neutral_bias_predict(decision,model.classes_,bias)
    result['neutral_gap'] = np.maximum(result['score_negative'],result['score_positive'])-result['score_neutral']
    return result


def select_review_samples(frame,per_group=6):
    # Validation-only inspection, with a documented readability filter; not a prevalence sample.
    readable = frame.loc[frame['review_comment_message'].str.len().between(8,240)].copy()
    groups = [
        ('3星：原模型判中性',readable.loc[readable['sentiment_label'].eq('neutral') & readable['baseline_prediction'].eq('neutral')]),
        ('3星：原模型判负面',readable.loc[readable['sentiment_label'].eq('neutral') & readable['baseline_prediction'].eq('negative')]),
        ('3星：原模型判正面',readable.loc[readable['sentiment_label'].eq('neutral') & readable['baseline_prediction'].eq('positive')]),
    ]
    samples = []
    for group,subset in groups:
        samples.append(subset.sample(n=min(per_group,len(subset)),random_state=42).assign(sample_group=group))
    for label in ['negative','positive']:
        subset = readable.loc[readable['sentiment_label'].eq(label) & readable['prediction'].eq('neutral')]
        samples.append(subset.sample(n=min(per_group//2,len(subset)),random_state=42).assign(
            sample_group='非3星：新规则判中性'))
    result = pd.concat(samples,ignore_index=True).drop_duplicates('order_id')
    result.insert(0,'sample_number',range(1,len(result)+1))
    for col in ['translation_zh','manual_label','reviewer_note']:
        result[col] = ''
    return result


def render_samples(output_dir):
    output = Path(output_dir)
    path = output/'review_samples.csv'
    samples = pd.read_csv(path,keep_default_na=False)
    translation_path = output/'review_translations_zh.json'
    translations = json.loads(translation_path.read_text()) if translation_path.exists() else {}
    unknown = set(translations)-set(samples['order_id'])
    if unknown:
        raise ValueError('翻译文件含不属于当前样本的order_id')
    samples['translation_zh'] = [translations.get(key,current) for key,current in
                                 zip(samples['order_id'],samples['translation_zh'])]
    samples.to_csv(path,index=False,encoding='utf-8-sig')
    return samples


def run_neutral_review(orders,output_dir,previous_dir):
    output,previous = Path(output_dir),Path(previous_dir)
    if (output/'manifest.json').exists():
        raise ValueError('输出目录已有实验，为保护人工标注请指定新目录；补翻译可用 --render-only')
    (output/'models').mkdir(parents=True,exist_ok=True)
    comments = prepare_comments(orders)
    old_manifest = json.loads((previous/'manifest.json').read_text())
    if fingerprint(comments) != old_manifest['data_fingerprint']:
        raise ValueError('数据不同，不能直接比较先前SVM结果')
    train,validation,test = chronological_split(comments)
    manifest = {'data_fingerprint':fingerprint(comments),
        'code_fingerprint':hashlib.sha256(''.join(Path(__file__).with_name(p).read_text() for p in
            ['neutral_review.py','neutral_rules.py','sentiment.py','svm_earlystop.py']).encode()).hexdigest(),
        'versions':{name:importlib.metadata.version(name) for name in ['numpy','pandas','scikit-learn']},
        'multipliers':MULTIPLIERS,'biases':BIASES,'C':0.1,'representation':'word_char',
        'selection':'neutral_f1 with validation macro-F1 drop <=0.01 and accuracy drop <=0.03',
        'splits':{name:{'rows':len(f),'fingerprint':fingerprint(f)} for name,f in
                  [('train',train),('validation',validation),('test',test)]}}
    save_json(output/'manifest.json',manifest)
    features = make_features('word_char')
    x = features.fit_transform(train['normalized_text'])
    xv = features.transform(validation['normalized_text'])
    rows,validation_models = [],{}
    for weight in MULTIPLIERS:
        model,seconds,converged = fit_weighted_svm(x,train['sentiment_label'],weight)
        validation_models[weight] = model
        decision = model.decision_function(xv)
        for bias in BIASES:
            predicted = neutral_bias_predict(decision,model.classes_,bias)
            row = {'trial_id':f'w{weight:g}_b{bias:g}','neutral_multiplier':weight,'bias':bias,
                   'fit_seconds':seconds,'converged':converged,
                   **neutral_metrics(validation['sentiment_label'],predicted)}
            rows.append(row)
        print(f'Neutral weight multiplier={weight:g}, fit={seconds:.1f}s, converged={converged}',flush=True)
    grid,rules = choose_rules(pd.DataFrame(rows))
    grid.to_csv(output/'validation_grid.csv',index=False,encoding='utf-8-sig')
    settings = {name:{k:row[k] for k in ['trial_id','neutral_multiplier','bias']} for name,row in rules.items()}
    save_json(output/'selected_rules.json',{'primary':'neutral_focused','rules':settings})
    focused = settings['neutral_focused']
    base_model = validation_models[1.]
    validation_view = add_scores(validation,validation_models[focused['neutral_multiplier']],xv,focused['bias'])
    validation_view['baseline_prediction'] = base_model.predict(xv)
    validation_view['split'] = 'validation'
    validation_view['prediction_context'] = 'out_of_sample: model trained on first 60%'
    relevant = validation_view.loc[validation_view['sentiment_label'].eq('neutral')
        | validation_view['baseline_prediction'].eq('neutral') | validation_view['prediction'].eq('neutral')]
    columns = ['order_id','text_date','review_score','sentiment_label','review_comment_message',
               'baseline_prediction','prediction','score_negative','score_neutral','score_positive',
               'neutral_gap','split','prediction_context']
    relevant[columns].to_csv(output/'validation_neutral_cases.csv',index=False,encoding='utf-8-sig')
    sample = select_review_samples(validation_view)
    sample[['sample_number','sample_group']+columns+['translation_zh','manual_label','reviewer_note']].to_csv(
        output/'review_samples.csv',index=False,encoding='utf-8-sig')
    role = pd.concat([frame.assign(split=name) for name,frame in [('train',train),('validation',validation),('test',test)]])
    three = role.loc[role['sentiment_label'].eq('neutral'),
                     ['order_id','split','text_date','review_score','review_comment_message']].copy()
    three['manual_label'],three['reviewer_note'] = '',''
    three.to_csv(output/'all_three_star_reviews.csv',index=False,encoding='utf-8-sig')
    # Choices are frozen. Refit on first 80%; reuse one fitted model per selected weight.
    combined = pd.concat([train,validation])
    final_features = make_features('word_char')
    xc = final_features.fit_transform(combined['normalized_text'])
    xt = final_features.transform(test['normalized_text'])
    refitted = {}
    test_rows,predictions,reports,confusions = [],[],[],[]
    for name,setting in settings.items():
        weight,bias = setting['neutral_multiplier'],setting['bias']
        if weight not in refitted:
            refitted[weight],_,_ = fit_weighted_svm(xc,combined['sentiment_label'],weight)
        model = refitted[weight]
        predicted = neutral_bias_predict(model.decision_function(xt),model.classes_,bias)
        test_rows.append({'rule':name,**setting,**neutral_metrics(test['sentiment_label'],predicted)})
        bundle = {'model_name':'linear_svm_neutral','vectorizer':final_features,'classifier':model,
                  'input_kind':'tfidf','decision_rule':{'kind':'neutral_bias','bias':bias},
                  'neutral_multiplier':weight,'selection_rule':name,
                  'training_end':str(combined['text_date'].max())}
        joblib.dump(bundle,output/'models'/f'{name}.joblib')
        if name == 'neutral_focused':
            joblib.dump(bundle,output/'models/sentiment_selected.joblib')
        frame = test[['order_id','text_date','review_score','sentiment_label','review_comment_message']].copy()
        frame['rule'],frame['prediction'] = name,predicted
        predictions.append(frame)
        report = pd.DataFrame(classification_report(test['sentiment_label'],predicted,labels=LABELS,
             output_dict=True,zero_division=0)).T.reset_index(names='label')
        reports.append(report.assign(rule=name))
        confusion = pd.DataFrame(confusion_matrix(test['sentiment_label'],predicted,labels=LABELS),
            index=LABELS,columns=LABELS).reset_index(names='actual')
        confusions.append(confusion.assign(rule=name))
    comparison = pd.DataFrame(test_rows)
    comparison.to_csv(output/'test_comparison.csv',index=False,encoding='utf-8-sig')
    pd.concat(predictions,ignore_index=True).to_csv(output/'test_predictions.csv',index=False,encoding='utf-8-sig')
    pd.concat(reports,ignore_index=True).to_csv(output/'class_metrics.csv',index=False,encoding='utf-8-sig')
    pd.concat(confusions,ignore_index=True).to_csv(output/'confusion.csv',index=False,encoding='utf-8-sig')
    original = pd.read_csv(previous/'test_predictions.csv').query("model == 'linear_svm'")
    fresh = predictions[0]
    if fresh['order_id'].tolist() != original['order_id'].tolist():
        raise ValueError('原SVM与新实验测试记录不一致')
    np.testing.assert_array_equal(fresh['prediction'],original['predicted_sentiment'])
    render_samples(output)
    plot_neutral_tradeoff(output,grid)
    save_json(output/'completion.json',{'status':'complete','trials':len(grid),'samples':len(sample),'three_star_reviews':len(three)})
    return comparison


def plot_neutral_tradeoff(output,grid):
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'olist-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(8,5))
    scatter = ax.scatter(grid['neutral_recall'],grid['neutral_precision'],c=grid['bias'],cmap='viridis',s=50)
    ax.set_xlabel('Validation neutral recall')
    ax.set_ylabel('Validation neutral precision')
    ax.set_title('Neutral-class weight and margin trade-offs')
    fig.colorbar(scatter,ax=ax,label='Neutral margin bias (not probability)')
    fig.tight_layout()
    fig.savefig(output/'neutral_tradeoff.png',dpi=150)
    plt.close(fig)
