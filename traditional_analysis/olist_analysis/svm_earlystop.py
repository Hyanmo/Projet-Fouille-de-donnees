"""Linear SVM search and longer neural observation, on fixed chronological splits."""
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits
from .sentiment import prepare_comments, chronological_split, scores, fit_classifier, vectorizer, LABELS
from .tuning import fingerprint, save_json


def make_features(representation):
    common = dict(min_df=2, sublinear_tf=True, strip_accents='unicode', dtype=np.float32)
    word = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), **common)
    char = TfidfVectorizer(max_features=30000, analyzer='char_wb', ngram_range=(3, 5), **common)
    if representation == 'word':
        return word
    if representation == 'char':
        return char
    if representation == 'word_char':
        return make_pipeline(FeatureUnion([('word', word), ('char', char)]), Normalizer())
    raise ValueError('Unknown representation')


def svm_plan():
    return [{'trial_id': f'{representation}_C{c}_{weight}', 'representation': representation,
             'C': c, 'class_weight': weight}
            for representation in ['word', 'char', 'word_char']
            for c in [0.01, 0.1, 1., 10.]
            for weight in ['none', 'balanced']]


def fit_svm(x, y, config):
    model = LinearSVC(C=config['C'], class_weight=None if config['class_weight']=='none' else 'balanced',
                      random_state=42, max_iter=10000)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y)
    return model, perf_counter()-start, not any(issubclass(w.category,ConvergenceWarning) for w in caught)


def run_comparison(orders, output_dir, previous_dir, baseline_dir, resume=False):
    output, previous, baseline = Path(output_dir), Path(previous_dir), Path(baseline_dir)
    output.mkdir(parents=True, exist_ok=True)
    models = output/'models'
    models.mkdir(exist_ok=True)
    comments = prepare_comments(orders)
    if len(comments) < 200:
        raise ValueError('有效评论不足200条')
    train, validation, test = chronological_split(comments)
    old_manifest = json.loads((previous/'manifest.json').read_text())
    if old_manifest['data_fingerprint'] != fingerprint(comments):
        raise ValueError('旧调参数据与当前数据不同，不能复用旧模型或直接比较')
    previous_settings = json.loads((previous/'selected_configs.json').read_text())['models']
    neural_configs = {}
    for name in ['textcnn', 'gru']:
        config = dict(previous_settings[name]['config'])
        config.pop('learning_rate_schedule', None)
        config.update(max_epochs=40, min_epochs=10, patience=10,
                      lr_grace_epochs=5, lr_cooldown=5, scheduler='plateau', lr_patience=1)
        neural_configs[name] = config
    plan = svm_plan()
    code = ''.join(Path(__file__).with_name(p).read_text() for p in [
        'svm_earlystop.py','sentiment.py','textcnn.py','textrnn.py','tuning.py'])
    manifest = {'data_fingerprint': fingerprint(comments),
        'code_fingerprint': hashlib.sha256(code.encode()).hexdigest(),
        'svm_plan': plan, 'neural_configs': neural_configs,
        'versions': {p: importlib.metadata.version(p) for p in ['pandas','numpy','scikit-learn','torch']},
        'splits': {name: {'rows': len(frame), 'fingerprint': fingerprint(frame),
                          'start': str(frame['text_date'].min()), 'end': str(frame['text_date'].max())}
                   for name, frame in [('train',train),('validation',validation),('test',test)]}}
    path = output/'manifest.json'
    if path.exists():
        if not resume or json.loads(path.read_text()) != manifest:
            raise ValueError('已有实验：请用 --resume；如数据/代码变化，请指定新输出目录')
        if (output/'completion.json').exists():
            print('Experiment already complete; reusing verified outputs.',flush=True)
            return pd.read_csv(output/'validation_summary.csv'), pd.read_csv(output/'test_comparison.csv')
    else:
        save_json(path,manifest)
    trials_path = output/'svm_trials.csv'
    rows = pd.read_csv(trials_path).to_dict('records') if resume and trials_path.exists() else []
    done = {r['trial_id'] for r in rows}
    for representation in ['word','char','word_char']:
        subset = [p for p in plan if p['representation']==representation and p['trial_id'] not in done]
        if not subset:
            continue
        features = make_features(representation)
        x = features.fit_transform(train['normalized_text'])
        xv = features.transform(validation['normalized_text'])
        for config in subset:
            model, seconds, converged = fit_svm(x,train['sentiment_label'],config)
            row = {**config, **scores(validation['sentiment_label'],model.predict(xv)),
                   'features': x.shape[1], 'fit_seconds': seconds, 'converged': converged}
            rows.append(row)
            pd.DataFrame(rows).to_csv(trials_path,index=False,encoding='utf-8-sig')
            print(f'SVM {config["trial_id"]}: validation macro F1={row["macro_f1"]:.4f}, {seconds:.1f}s, converged={converged}',flush=True)
    trials = pd.DataFrame(rows)
    best_svm = trials.sort_values(['macro_f1','trial_id'],ascending=[False,True]).iloc[0].to_dict()
    neural_path, history_path = output/'neural_validation.csv', output/'neural_history.csv'
    neural_rows = pd.read_csv(neural_path).to_dict('records') if resume and neural_path.exists() else []
    histories = [pd.read_csv(history_path)] if resume and history_path.exists() else []
    done = {r['model'] for r in neural_rows}
    from .textcnn import train_textcnn
    from .textrnn import train_gru

    trainers = {'textcnn':train_textcnn,'gru':train_gru}
    for name, trainer in trainers.items():
        if name in done:
            continue
        print('Long observation:',name,json.dumps(neural_configs[name]),flush=True)
        model,history,seconds = trainer(train['normalized_text'],train['sentiment_label'],
            validation['normalized_text'],validation['sentiment_label'],config=neural_configs[name])
        model.save(models/f'{name}_validation.pt')
        neural_rows.append({'model':name, 'epochs':model.epochs, 'epochs_run':len(history),
            'config_json':json.dumps(model.config), 'fit_seconds':seconds,
            **scores(validation['sentiment_label'],model.predict(validation['normalized_text']))})
        histories.append(pd.DataFrame(history).assign(model=name))
        pd.DataFrame(neural_rows).to_csv(neural_path,index=False,encoding='utf-8-sig')
        pd.concat(histories,ignore_index=True).to_csv(history_path,index=False,encoding='utf-8-sig')
    neural_validation = pd.DataFrame(neural_rows)
    history = pd.concat(histories,ignore_index=True)
    selected_neural = {}
    for row in neural_rows:
        config = json.loads(row['config_json'])
        epochs = int(row['epochs'])
        h = history.loc[history['model'].eq(row['model'])].sort_values('epoch')
        config['learning_rate_schedule'] = h.loc[h['epoch'].le(epochs),'learning_rate'].tolist()
        selected_neural[row['model']] = {'config':config,'epochs':epochs,'epochs_observed':int(row['epochs_run'])}
    word = vectorizer()
    x, xv = word.fit_transform(train['normalized_text']), word.transform(validation['normalized_text'])
    lr, seconds, _ = fit_classifier('logistic_regression',x,train['sentiment_label'])
    prior_mlp = pd.read_csv(previous/'validation_summary.csv').query("model == 'mlp'").iloc[0]
    validation_summary = pd.DataFrame([
        {'model':'linear_svm','variant':'tuned',**{k:best_svm[k] for k in ['accuracy','macro_f1','weighted_f1','balanced_accuracy']}},
        *[{'model':r['model'],'variant':'long_earlystop',**{k:r[k] for k in ['accuracy','macro_f1','weighted_f1','balanced_accuracy']}} for r in neural_rows],
        {'model':'mlp_previous','variant':'previous_tuned',**{k:prior_mlp[k] for k in ['accuracy','macro_f1','weighted_f1','balanced_accuracy']}},
        {'model':'logistic_regression','variant':'baseline',**scores(validation['sentiment_label'],lr.predict(xv))}
    ]).sort_values('macro_f1',ascending=False)
    chosen = validation_summary.iloc[0]['model']
    validation_summary['selected'] = validation_summary['model'].eq(chosen)
    validation_summary.to_csv(output/'validation_summary.csv',index=False,encoding='utf-8-sig')
    svm_config = {k:best_svm[k] for k in ['representation','C','class_weight']}
    save_json(output/'selected_configs.json',{'chosen_model':chosen,'svm':svm_config,'neural':selected_neural})
    # All choices and learning-rate paths are now frozen, before test transformation.
    combined = pd.concat([train,validation])
    results, predictions, bundles, refit_history = [], [], {}, []
    for name in ['linear_svm','textcnn','gru','mlp_previous','logistic_regression']:
        print('Final evaluation:',name,flush=True)
        start = perf_counter()
        if name == 'linear_svm':
            features = make_features(svm_config['representation'])
            xc = features.fit_transform(combined['normalized_text'])
            xt = features.transform(test['normalized_text'])
            model,_,converged = fit_svm(xc,combined['sentiment_label'],svm_config)
            predicted = model.predict(xt)
            bundle = {'model_name':name,'vectorizer':features,'classifier':model,'input_kind':'tfidf'}
            variant = 'tuned'
        elif name in trainers:
            setting = selected_neural[name]
            model,h,_ = trainers[name](combined['normalized_text'],combined['sentiment_label'],
                epochs=setting['epochs'],config=setting['config'])
            model.save(models/f'{name}_long.pt')
            predicted = model.predict(test['normalized_text'])
            refit_history.append(pd.DataFrame(h).assign(model=name))
            bundle = {'model_name':name,'vectorizer':None,'classifier':model,'input_kind':'sequence'}
            variant = 'long_earlystop'
        elif name == 'mlp_previous':
            bundle = joblib.load(previous/'models/mlp.joblib')
            predicted = bundle['classifier'].predict(bundle['vectorizer'].transform(test['normalized_text']))
            variant = 'previous_tuned'
        else:
            features = vectorizer()
            xc = features.fit_transform(combined['normalized_text'])
            model,_,_ = fit_classifier(name,xc,combined['sentiment_label'])
            predicted = model.predict(features.transform(test['normalized_text']))
            bundle = {'model_name':name,'vectorizer':features,'classifier':model,'input_kind':'tfidf'}
            variant = 'baseline'
        bundles[name] = bundle
        joblib.dump(bundle,models/f'{name}.joblib')
        results.append({'model':name,'variant':variant,**scores(test['sentiment_label'],predicted),
                        'seconds':perf_counter()-start,'selected':name==chosen})
        frame = test[['order_id','text_date','sentiment_label','review_comment_message']].copy()
        frame['model'],frame['predicted_sentiment'] = name,predicted
        predictions.append(frame)
    joblib.dump(bundles[chosen],models/'sentiment_selected.joblib')
    comparison = pd.DataFrame(results)
    original = pd.read_csv(baseline/'sentiment_test_predictions.csv')
    for _,frame in original.groupby('model',sort=False):
        if frame['order_id'].tolist() != test['order_id'].tolist() or frame['sentiment_label'].tolist() != test['sentiment_label'].tolist():
            raise ValueError('历史测试评论不一致，禁止直接比较')
    old_svm = pd.read_csv(baseline/'sentiment_model_comparison.csv').query("model == 'linear_svm'").copy()
    old_svm['variant'],old_svm['selected'] = 'baseline',False
    old_neural = pd.read_csv(previous/'test_comparison.csv').query("variant == 'tuned' and model in ['textcnn','gru']").copy()
    old_neural['variant'],old_neural['selected'] = 'short_earlystop',False
    comparison = pd.concat([comparison,old_svm,old_neural],ignore_index=True)
    comparison.to_csv(output/'test_comparison.csv',index=False,encoding='utf-8-sig')
    prediction_table = pd.concat(predictions,ignore_index=True)
    prediction_table.to_csv(output/'test_predictions.csv',index=False,encoding='utf-8-sig')
    pd.concat(refit_history,ignore_index=True).to_csv(output/'refit_history.csv',index=False,encoding='utf-8-sig')
    reports,confusions = [],[]
    for name,frame in prediction_table.groupby('model',sort=False):
        report = pd.DataFrame(classification_report(frame['sentiment_label'],frame['predicted_sentiment'],
            labels=LABELS,output_dict=True,zero_division=0)).T.reset_index(names='label')
        reports.append(report.assign(model=name))
        confusion = pd.DataFrame(confusion_matrix(frame['sentiment_label'],frame['predicted_sentiment'],
            labels=LABELS),index=LABELS,columns=LABELS).reset_index(names='actual')
        confusions.append(confusion.assign(model=name))
    pd.concat(reports,ignore_index=True).to_csv(output/'class_metrics.csv',index=False,encoding='utf-8-sig')
    pd.concat(confusions,ignore_index=True).to_csv(output/'confusion.csv',index=False,encoding='utf-8-sig')
    plot_experiment(output,trials,neural_validation,history)
    save_json(output/'completion.json',{'status':'complete','svm_trials':len(trials),'chosen_model':chosen})
    return validation_summary,comparison


def plot_experiment(output,trials,neural,history):
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'olist-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = output/'figures'
    figures.mkdir(exist_ok=True)
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    for ax,weight in zip(axes,['none','balanced']):
        table = trials.loc[trials['class_weight'].eq(weight)].pivot(index='representation',columns='C',values='macro_f1')
        im = ax.imshow(table.to_numpy(),vmin=0.5,vmax=0.75,cmap='viridis')
        ax.set_xticks(range(len(table.columns)),table.columns)
        ax.set_yticks(range(len(table.index)),table.index)
        for i in range(len(table)):
            for j in range(len(table.columns)):
                ax.text(j,i,f'{table.iloc[i,j]:.3f}',ha='center',va='center',color='white')
        ax.set_title(f'SVM validation Macro F1; weight={weight}')
        ax.set_xlabel('C')
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=0.8)
    fig.savefig(figures/'svm_search.png',dpi=150,bbox_inches='tight')
    plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(11,7))
    for col,name in enumerate(['textcnn','gru']):
        h = history.loc[history['model'].eq(name)]
        best = neural.loc[neural['model'].eq(name),'epochs'].iloc[0]
        axes[0,col].plot(h['epoch'],h['validation_macro_f1'])
        axes[0,col].set_ylabel('Validation Macro F1')
        axes[0,col].set_title(f'{name}: observe >=10 epochs; patience=10')
        axes[1,col].plot(h['epoch'],h['learning_rate'])
        axes[1,col].set_yscale('log')
        axes[1,col].set_ylabel('Learning rate')
        for ax in axes[:,col]:
            ax.axvline(best,color='red',linestyle='--',label='Best checkpoint')
            ax.axvline(10,color='gray',linestyle=':',label='Minimum observation')
            ax.set_xlabel('Epoch')
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures/'long_observation.png',dpi=150)
    plt.close(fig)
