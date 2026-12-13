"""Validation-only tuning of fixed-size MLP, TextCNN and GRU architectures."""
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits
from .sentiment import (prepare_comments, chronological_split, vectorizer, make_classifier,
                        fit_classifier, scores, LABELS)
from .textcnn import train_textcnn, TextCNNClassifier
from .textrnn import train_gru, GRUClassifier


def trial_plan():
    plan = []
    for name in ['textcnn', 'gru']:
        for initialization in ['default', 'small_embedding_gated']:
            for rate in [0.0003, 0.001, 0.003]:
                plan.append({'model': name, 'config': {
                    'initialization': initialization, 'learning_rate': rate,
                    'scheduler': 'plateau', 'lr_patience': 1,
                    'max_epochs': 12, 'patience': 3, 'seed': 42}})
    for seed in [42, 137]:
        for rate in [0.0003, 0.001, 0.003]:
            plan.append({'model': 'mlp', 'config': {'seed': seed,
                'learning_rate': rate, 'max_epochs': 100, 'patience': 8}})
    for i, trial in enumerate(plan, start=1):
        trial['trial_id'] = f'{i:02d}_{trial["model"]}'
    return plan


def train_mlp(x, y, config, validation_x=None, validation_y=None, epochs=None):
    if (validation_x is None) != (validation_y is None):
        raise ValueError('Both validation arrays must be supplied')
    if validation_x is None and epochs is None:
        raise ValueError('Validation data or fixed refit epochs are required')
    model = make_classifier('mlp').set_params(
        learning_rate_init=config['learning_rate'], max_iter=1, batch_size=min(256, len(y)),
        random_state=np.random.RandomState(config['seed']))
    weights = compute_sample_weight('balanced', y)
    history, best, best_score, stale, best_epoch = [], None, -1., 0, 0
    start = perf_counter()
    with threadpool_limits(limits=2):
        for epoch in range(1, (epochs or config['max_epochs'])+1):
            model.partial_fit(x, y, classes=np.asarray(LABELS), sample_weight=weights)
            row = {'epoch': epoch, 'training_loss': model.loss_,
                   'learning_rate': config['learning_rate']}
            if validation_x is not None:
                value = scores(validation_y, model.predict(validation_x))['macro_f1']
                row['validation_macro_f1'] = value
                if value > best_score+1e-4:
                    best, best_score, best_epoch, stale = deepcopy(model), value, epoch, 0
                else:
                    stale += 1
            history.append(row)
            if validation_x is not None and stale >= config['patience']:
                break
    return (best if validation_x is not None else model), history, (
        best_epoch if validation_x is not None else epochs), perf_counter()-start


def fingerprint(frame):
    values = frame[['order_id', 'normalized_text', 'sentiment_label', 'text_date']]
    return hashlib.sha256(pd.util.hash_pandas_object(values, index=False).values.tobytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def run_tuning(orders, output_dir, resume=False, baseline_dir=None):
    output = Path(output_dir)
    models = output/'models'
    models.mkdir(parents=True, exist_ok=True)
    comments = prepare_comments(orders)
    if len(comments) < 200:
        raise ValueError('调参需要至少200条去重后的有效评论')
    train, validation, test = chronological_split(comments)
    if min(map(len, [train, validation, test])) == 0:
        raise ValueError('按日期划分后的训练、验证或测试集为空')
    plan = trial_plan()
    code = ''.join(Path(__file__).with_name(name).read_text() for name in [
        'tuning.py', 'sentiment.py', 'textcnn.py', 'textrnn.py'])
    manifest = {'plan': plan, 'data_fingerprint': fingerprint(comments),
        'code_fingerprint': hashlib.sha256(code.encode()).hexdigest(),
        'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'scikit-learn', 'torch']},
        'splits': {name: {'rows': len(frame), 'fingerprint': fingerprint(frame),
                         'start': str(frame['text_date'].min()), 'end': str(frame['text_date'].max())}
                   for name, frame in [('train', train), ('validation', validation), ('test', test)]}}
    manifest_path = output/'manifest.json'
    if manifest_path.exists():
        if not resume:
            raise ValueError('调参目录已有实验，请使用 --resume 续跑，或指定新的 --output-dir')
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('数据、代码、依赖或搜索配置已变化，不能复用旧实验；请换输出目录')
    else:
        save_json(manifest_path, manifest)
    trials_path, history_path = output/'trials.csv', output/'trial_history.csv'
    rows = pd.read_csv(trials_path).to_dict('records') if resume and trials_path.exists() else []
    histories = [pd.read_csv(history_path)] if resume and history_path.exists() else []
    completed = {row['trial_id'] for row in rows}
    vocab = vectorizer()
    x_train = vocab.fit_transform(train['normalized_text'])
    x_validation = vocab.transform(validation['normalized_text'])
    trainers = {'textcnn': train_textcnn, 'gru': train_gru}
    for trial in plan:
        trial_id, name, config = trial['trial_id'], trial['model'], trial['config']
        if trial_id in completed:
            print('Resume: skipping', trial_id, flush=True)
            continue
        print(f'\nTRIAL {trial_id}: {json.dumps(config)}', flush=True)
        if name == 'mlp':
            model, history, epochs, seconds = train_mlp(x_train, train['sentiment_label'], config,
                validation_x=x_validation, validation_y=validation['sentiment_label'])
            predicted = model.predict(x_validation)
            joblib.dump(model, models/f'{trial_id}.joblib')
            full_config = config
        else:
            model, history, seconds = trainers[name](train['normalized_text'], train['sentiment_label'],
                validation['normalized_text'], validation['sentiment_label'], config=config)
            predicted = model.predict(validation['normalized_text'])
            epochs, full_config = model.epochs, model.config
            model.save(models/f'{trial_id}.pt')
        row = {'trial_id': trial_id, 'model': name, 'config_json': json.dumps(full_config),
               'epochs': epochs, 'epochs_run': len(history), 'fit_seconds': seconds,
               **scores(validation['sentiment_label'], predicted)}
        rows.append(row)
        histories.append(pd.DataFrame(history).assign(trial_id=trial_id, model=name))
        pd.DataFrame(rows).to_csv(trials_path, index=False, encoding='utf-8-sig')
        pd.concat(histories, ignore_index=True).to_csv(history_path, index=False, encoding='utf-8-sig')
        print(f'FINISHED {trial_id}: validation macro F1={row["macro_f1"]:.4f}, epoch={epochs}, {seconds:.1f}s', flush=True)
    trials = pd.DataFrame(rows)
    all_history = pd.concat(histories, ignore_index=True)
    winners = trials.sort_values(['macro_f1', 'trial_id'], ascending=[False, True]).groupby('model', sort=False).head(1)
    selected = {}
    for row in winners.to_dict('records'):
        config = json.loads(row['config_json'])
        epochs = int(row['epochs'])
        if row['model'] != 'mlp':
            history = all_history.loc[all_history['trial_id'].eq(row['trial_id'])].sort_values('epoch')
            config['learning_rate_schedule'] = history.loc[history['epoch'].le(epochs), 'learning_rate'].tolist()
        selected[row['model']] = {'trial_id': row['trial_id'], 'config': config,
                                  'epochs': epochs, 'validation_macro_f1': row['macro_f1']}
    # Baseline LR is judged on the same validation split, before test evaluation.
    lr, seconds, converged = fit_classifier('logistic_regression', x_train, train['sentiment_label'])
    lr_validation = {'model': 'logistic_regression', 'variant': 'baseline',
        **scores(validation['sentiment_label'], lr.predict(x_validation)), 'fit_seconds': seconds}
    validation_summary = pd.DataFrame([lr_validation]+[
        {'model': row['model'], 'variant': 'tuned', **{k: row[k] for k in [
            'accuracy', 'macro_f1', 'weighted_f1', 'balanced_accuracy', 'fit_seconds']}}
        for row in winners.to_dict('records')]).sort_values('macro_f1', ascending=False)
    chosen = validation_summary.iloc[0]['model']
    validation_summary['selected'] = validation_summary['model'].eq(chosen)
    validation_summary.to_csv(output/'validation_summary.csv', index=False, encoding='utf-8-sig')
    # Lock every config, epoch count, LR replay and overall choice before touching test features.
    save_json(output/'selected_configs.json', {'chosen_model': chosen, 'models': selected})
    combined = pd.concat([train, validation])
    vocab_final = vectorizer()
    x_combined = vocab_final.fit_transform(combined['normalized_text'])
    x_test = vocab_final.transform(test['normalized_text'])
    fitted, refit_rows, test_rows, predictions = {}, [], [], []
    for name in ['textcnn', 'gru', 'mlp', 'logistic_regression']:
        print('REFIT selected config:', name, flush=True)
        if name == 'logistic_regression':
            model, seconds, _ = fit_classifier(name, x_combined, combined['sentiment_label'])
            predicted = model.predict(x_test)
            epochs = None
        elif name == 'mlp':
            setting = selected[name]
            model, history, epochs, seconds = train_mlp(x_combined, combined['sentiment_label'],
                setting['config'], epochs=setting['epochs'])
            predicted = model.predict(x_test)
            refit_rows.append(pd.DataFrame(history).assign(model=name, stage='refit'))
        else:
            setting = selected[name]
            model, history, seconds = trainers[name](combined['normalized_text'], combined['sentiment_label'],
                epochs=setting['epochs'], config=setting['config'])
            epochs = model.epochs
            predicted = model.predict(test['normalized_text'])
            model.save(models/f'{name}_tuned.pt')
            refit_rows.append(pd.DataFrame(history).assign(model=name, stage='refit'))
        fitted[name] = model
        test_rows.append({'model': name, 'variant': 'baseline' if name == 'logistic_regression' else 'tuned',
            **scores(test['sentiment_label'], predicted), 'epochs': epochs,
            'fit_seconds': seconds, 'selected': name == chosen})
        frame = test[['order_id', 'text_date', 'sentiment_label', 'review_comment_message']].copy()
        frame['model'], frame['predicted_sentiment'] = name, predicted
        predictions.append(frame)
        if name in ['mlp', 'logistic_regression']:
            joblib.dump({'vectorizer': vocab_final, 'classifier': model, 'model_name': name,
                         'input_kind': 'tfidf'}, models/f'{name}.joblib')
    joblib.dump({'vectorizer': None if chosen in trainers else vocab_final, 'classifier': fitted[chosen],
                'model_name': chosen, 'input_kind': 'sequence' if chosen in trainers else 'tfidf',
                'training_end': str(combined['text_date'].max()),
                'test_start': str(test['text_date'].min())}, models/'sentiment_selected.joblib')
    test_comparison = pd.DataFrame(test_rows)
    # Historical test scores are read only after tuning/selection and evaluation are complete.
    if baseline_dir is not None:
        baseline_dir = Path(baseline_dir)
        original_predictions = pd.read_csv(baseline_dir/'sentiment_test_predictions.csv')
        expected = test['order_id'].tolist()
        for name, group in original_predictions.groupby('model', sort=False):
            if group['order_id'].tolist() != expected:
                raise ValueError('旧结果与本次测试集不同，不能直接比较')
        old = pd.read_csv(baseline_dir/'sentiment_model_comparison.csv')
        old = old.loc[old['model'].isin(['mlp', 'textcnn', 'gru'])].copy()
        old['variant'], old['selected'] = 'baseline', False
        test_comparison = pd.concat([test_comparison, old], ignore_index=True)
    test_comparison.to_csv(output/'test_comparison.csv', index=False, encoding='utf-8-sig')
    prediction_table = pd.concat(predictions, ignore_index=True)
    prediction_table.to_csv(output/'test_predictions.csv', index=False, encoding='utf-8-sig')
    reports, confusions = [], []
    for name, frame in prediction_table.groupby('model', sort=False):
        report = pd.DataFrame(classification_report(frame['sentiment_label'], frame['predicted_sentiment'],
            labels=LABELS, output_dict=True, zero_division=0)).T.reset_index(names='label')
        reports.append(report.assign(model=name))
        confusion = pd.DataFrame(confusion_matrix(frame['sentiment_label'], frame['predicted_sentiment'],
            labels=LABELS), index=LABELS, columns=LABELS).reset_index(names='actual')
        confusions.append(confusion.assign(model=name))
    pd.concat(reports, ignore_index=True).to_csv(output/'class_metrics.csv', index=False, encoding='utf-8-sig')
    pd.concat(confusions, ignore_index=True).to_csv(output/'confusion.csv', index=False, encoding='utf-8-sig')
    pd.concat(refit_rows, ignore_index=True).to_csv(output/'refit_history.csv', index=False, encoding='utf-8-sig')
    write_tuning_summary(output, trials, all_history, selected, validation_summary, test_comparison, chosen)
    save_json(output/'completion.json', {'status': 'complete', 'trials': len(trials), 'chosen_model': chosen})
    return trials, validation_summary, test_comparison



def write_tuning_summary(output, trials, history, selected, validation, comparison, chosen):
    import os
    import tempfile
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'olist-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = output/'figures'
    figures.mkdir(exist_ok=True)
    pairs = comparison.loc[comparison['model'].isin(['mlp', 'textcnn', 'gru'])].pivot(
        index='model', columns='variant', values='macro_f1')
    fig, ax = plt.subplots(figsize=(8, 4))
    pairs.plot.bar(ax=ax, rot=0)
    reference = comparison.loc[comparison['model'].eq('logistic_regression'), 'macro_f1'].iloc[0]
    ax.axhline(reference, color='black', linestyle='--', label='Logistic regression')
    ax.set_ylim(0, 1)
    ax.set_ylabel('Test Macro F1')
    ax.set_title('Original vs validation-tuned configurations')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures/'before_after.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, setting in selected.items():
        frame = history.loc[history['trial_id'].eq(setting['trial_id'])].sort_values('epoch')
        axes[0].plot(frame['epoch'], frame['validation_macro_f1'], label=name)
        axes[1].plot(frame['epoch'], frame['learning_rate'], label=name)
    axes[0].set_ylabel('Validation Macro F1')
    axes[0].set_title('Selected trials: validation scores')
    axes[1].set_yscale('log')
    axes[1].set_ylabel('Learning rate (log scale)')
    axes[1].set_title('Selected trials: learning-rate paths')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.legend()
    fig.tight_layout()
    fig.savefig(figures/'selected_training.png', dpi=150)
    plt.close(fig)
    lines = ['# 情感分类初始化与学习率调优', '',
        f'- 完成 {len(trials)} 组预先定义的配置；选中的整体模型：{chosen}。',
        '- 训练、验证、测试记录与原实验一致。仅用验证集宏平均F1选择参数、轮数和整体模型。',
        '- 网络容量保持不变：MLP隐藏层32单元，CNN词向量32维/每窗口16通道，GRU词向量和隐藏状态均32维。',
        '- CNN/GRU：默认初始化与小词向量+专用权重初始化，各比较0.0003/0.001/0.003三个初始学习率；种子42。',
        '- 自定义初始化：词向量N(0,0.05)，CNN卷积Kaiming，输出层Xavier；GRU输入门Xavier、循环门正交、更新门输入偏置1。',
        '- CNN/GRU最多12轮、验证F1早停耐心3轮；停滞时学习率乘0.5，最终重训回放最佳轮之前的学习率路径。',
        '- MLP：比较种子42/137及三个学习率；种子同时控制初始化和批次随机顺序。最多100轮，以验证F1早停，耐心8轮。',
        '- MLP保留sklearn自带初始化方法，比较随机状态，不修改私有初始化接口。',
        '- 所有模型保留类别平衡处理；不使用测试集寻找参数，不保证所有模型的测试指标都提高。', '',
        '## 验证集选出的配置', '']
    for name, setting in selected.items():
        config = setting['config']
        lines.append(f'- {name}: 初始化={config.get("initialization", "sklearn默认")}，'
                     f'种子={config["seed"]}，初始学习率={config["learning_rate"]}，'
                     f'轮数={setting["epochs"]}，验证宏平均F1={setting["validation_macro_f1"]:.4f}。')
    lines += ['', '## 同一历史测试集上的复评', '']
    for row in comparison.sort_values(['model','variant']).itertuples():
        lines.append(f'- {row.model} ({row.variant}): Accuracy={row.accuracy:.2%}，宏平均F1={row.macro_f1:.4f}。')
    lines += ['', '## 限制与复现', '',
        '- 测试集此前已在多次实验中查看；本次没有用其分数搜索配置，但仍是同一历史测试集上的复评。最终泛化结论需要新增独立数据。',
        '- 标签来自评分而非人工情感标注；中性类别稀少且存在文字与评分不一致。',
        '- 这是一轮有界搜索，神经网络只用一个种子比较两种初始化；不是对所有参数的全局最优搜索或多种子显著性检验。',
        '- 原基线结果保留在上一级outputs目录；调优模型和结果保存在本目录，不覆盖基线。',
        '- 运行 run_sentiment_tuning.py；中断后加 --resume。续跑会核对数据、代码、配置和依赖版本指纹。',
        '- manifest.json记录划分与搜索计划；trials.csv记录全部验证结果；selected_configs.json记录测试前锁定的配置与学习率路径。',
        '- models/sentiment_selected.joblib保存整体选中模型；可用predict_sentiment_bundle统一推理。',
        '', '## 方法参考', '',
        '- [PyTorch初始化](https://docs.pytorch.org/docs/stable/nn.init.html)',
        '- [PyTorch学习率调度](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html)', '']
    (output/'report_zh.md').write_text('\n'.join(lines), encoding='utf-8')
