"""UCI SMS Spam Collection experiment; run from backend: python -m ml.train."""
import argparse
import hashlib
import io
import json
import os
import platform
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA_URL = 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
SOURCE = 'https://doi.org/10.24432/C5CC84'
SEED = 42

ENGINEERED_FEATURES = [
    'length',
    'word_count',
    'avg_word_length',
    'digit_count',
    'uppercase_count',
    'uppercase_ratio',
    'exclamation_count',
    'has_currency',
    'has_url',
]


def download_dataset(path=ROOT / 'data' / 'SMSSpamCollection'):
    """Download and extract the official UCI SMS Spam Collection file if absent."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            data = response.read(5_000_000)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            member = next(n for n in archive.namelist() if Path(n).name == 'SMSSpamCollection')
            path.write_bytes(archive.read(member))
    return path


def extract_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute interpretable numerical and lexical characteristics for each SMS."""
    texts = df['text'].fillna('')
    df['length'] = texts.str.len()
    df['word_count'] = texts.str.split().str.len()
    df['avg_word_length'] = (df['length'] / df['word_count'].clip(lower=1)).round(2)
    df['digit_count'] = texts.str.count(r'\d')
    df['uppercase_count'] = texts.str.count(r'[A-Z]')
    df['uppercase_ratio'] = (df['uppercase_count'] / df['length'].clip(lower=1)).round(4)
    df['exclamation_count'] = texts.str.count(r'!')
    df['has_currency'] = texts.str.contains(r'[£$€₹]|\b(?:rs\.?|inr|usd)\b', case=False, regex=True).astype(int)
    df['has_url'] = texts.str.contains(r'https?://|www\.|\.(?:com|co\.uk|net|org|xyz|tk)\b', case=False, regex=True).astype(int)
    return df


def load_clean(path):
    """Load, validate, normalize, deduplicate, and featurize UCI SMS records."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = raw.decode('latin-1')

    # Parse label-prefixed records; retain any embedded newlines as part of a message.
    records = []
    for line in text.splitlines():
        match = re.match(r'^(ham|spam)\t(.*)$', line)
        if match:
            records.append(list(match.groups()))
        elif records:
            records[-1][1] += '\n' + line
        elif line.strip():
            raise ValueError('Dataset must contain ham/spam tab-separated records')

    df = pd.DataFrame(records, columns=['label', 'text'])
    n_raw = len(df)
    missing_values_detected = int(df.isna().sum().sum())
    df = df.dropna(subset=['label', 'text']).copy()

    df['text'] = df['text'].str.strip()
    df = df[df.text.ne('')].copy()
    n_nonempty = len(df)

    # Normalize case and whitespace to detect exact & near-identical duplicates.
    df['key'] = df.text.str.casefold().str.replace(r'\s+', ' ', regex=True)
    conflicts = df.groupby('key').label.nunique()
    df = df[~df.key.isin(conflicts[conflicts > 1].index)].copy()
    n_nonconflict = len(df)

    df = df.drop_duplicates('key').drop(columns='key').reset_index(drop=True)
    df['target'] = df.label.map({'ham': 0, 'spam': 1})
    df = extract_text_features(df)

    if df.target.nunique() != 2 or df.target.value_counts().min() < 10:
        raise ValueError('Need at least 10 unique messages in each class')

    ham_count = int((df['target'] == 0).sum())
    spam_count = int((df['target'] == 1).sum())
    clean_records = len(df)

    audit = dict(
        raw_records=n_raw,
        missing_values_detected=missing_values_detected,
        empty_removed=n_raw - n_nonempty,
        conflicting_records_removed=n_nonempty - n_nonconflict,
        duplicates_removed=n_nonconflict - clean_records,
        clean_records=clean_records,
        ham_count=ham_count,
        spam_count=spam_count,
        ham_percentage=round((ham_count / clean_records) * 100, 2),
        spam_percentage=round((spam_count / clean_records) * 100, 2),
        imbalance_ratio=round(ham_count / max(spam_count, 1), 2),
        engineered_features=ENGINEERED_FEATURES,
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    return df, audit


def model_candidates():
    """Return scikit-learn Pipelines with TF-IDF fitted cleanly inside each fold."""
    def pipe(model):
        return Pipeline([
            (
                'tfidf',
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    strip_accents='unicode',
                    sublinear_tf=True,
                    max_features=40000,
                ),
            ),
            ('classifier', model),
        ])

    return {
        'majority_baseline': pipe(DummyClassifier(strategy='most_frequent')),
        'naive_bayes': pipe(MultinomialNB(alpha=0.5)),
        'logistic_regression': pipe(
            LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED)
        ),
        'linear_svm': pipe(
            CalibratedClassifierCV(
                LinearSVC(class_weight='balanced', random_state=SEED), cv=3
            )
        ),
    }


def _compute_metrics(y_true, y_pred):
    """Compute classification metrics and error rates from predictions."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        confusion_matrix=cm.tolist(),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        false_positive_rate=round(fpr, 6),
        false_negative_rate=round(fnr, 6),
    )


def _measure_inference_latency(model, X_test):
    """Measure per-message inference latency on held-out test messages."""
    samples = list(X_test)[:500]
    if not samples:
        return {}
    # Warm up pipeline before timing
    for msg in samples[: min(5, len(samples))]:
        model.predict_proba([msg])

    latencies_ms = []
    batch_start = time.perf_counter()
    for msg in samples:
        t0 = time.perf_counter()
        model.predict_proba([msg])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    batch_total_ms = (time.perf_counter() - batch_start) * 1000.0

    arr = np.array(latencies_ms)
    return dict(
        sample_count=len(samples),
        mean_ms=round(float(np.mean(arr)), 4),
        median_ms=round(float(np.median(arr)), 4),
        p95_ms=round(float(np.percentile(arr, 95)), 4),
        batch_total_ms=round(float(batch_total_ms), 2),
        throughput_msgs_per_sec=round(float(len(samples) / (batch_total_ms / 1000.0)), 1)
        if batch_total_ms > 0
        else 0.0,
        methodology='Single-message predict_proba() timed sequentially with time.perf_counter() after 5-message warmup.',
    )


def _generate_eda_charts(train_df: pd.DataFrame, output: Path):
    """Generate Seaborn & Matplotlib EDA charts strictly from training data."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    try:
        import seaborn as sns
        sns.set_theme(style='whitegrid')
        has_sns = True
    except ImportError:
        has_sns = False

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = train_df['label'].value_counts().reindex(['ham', 'spam'])
    if has_sns:
        sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=['#10b981', '#f43f5e'], legend=False, ax=ax)
    else:
        counts.plot.bar(ax=ax, color=['#10b981', '#f43f5e'])
    ax.set_title('Training Set Class Distribution (80% Stratified Split)')
    ax.set_ylabel('Message Count')
    ax.set_xlabel('Class Label')
    for idx, val in enumerate(counts.values):
        pct = (val / len(train_df)) * 100
        ax.text(idx, val + max(counts.values) * 0.015, f'{val} ({pct:.1f}%)', ha='center', fontweight='bold')
    fig.tight_layout()
    fig.savefig(output / 'class_distribution.png', dpi=150)
    plt.close(fig)

    # 2. Message character length & word count distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, color in [('ham', '#10b981'), ('spam', '#f43f5e')]:
        subset = train_df[train_df['label'] == label]
        axes[0].hist(subset['length'], bins=35, alpha=0.6, label=label, color=color)
        axes[1].hist(subset['word_count'], bins=30, alpha=0.6, label=label, color=color)
    axes[0].set(xlabel='Characters per SMS', ylabel='Messages', title='Training Character Length Distribution')
    axes[0].legend()
    axes[1].set(xlabel='Words per SMS', ylabel='Messages', title='Training Word Count Distribution')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / 'message_lengths.png', dpi=150)
    plt.close(fig)

    # 3. Feature correlation heatmap
    corr_cols = ['target', 'length', 'word_count', 'digit_count', 'uppercase_ratio', 'exclamation_count', 'has_currency', 'has_url']
    corr_matrix = train_df[corr_cols].corr().round(3)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    if has_sns:
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True, ax=ax)
    else:
        im = ax.imshow(corr_matrix.values, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=45, ha='right')
        ax.set_yticks(range(len(corr_cols)), corr_cols)
        fig.colorbar(im, ax=ax)
    ax.set_title('Training Numerical Feature Correlation Matrix')
    fig.tight_layout()
    fig.savefig(output / 'feature_correlation.png', dpi=150)
    plt.close(fig)

    return corr_matrix


def _generate_word_chart(word_df: pd.DataFrame, output: Path):
    """Plot top 15 non-stopword terms for ham and spam messages."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, label, color in [(axes[0], 'ham', '#10b981'), (axes[1], 'spam', '#f43f5e')]:
        sub = word_df[word_df['label'] == label].sort_values('count', ascending=True)
        ax.barh(sub['word'], sub['count'], color=color, alpha=0.85)
        ax.set_title(f'Top {len(sub)} Words in {label.upper()} (Training Split)')
        ax.set_xlabel('Frequency')
    fig.tight_layout()
    fig.savefig(output / 'top_words.png', dpi=150)
    plt.close(fig)


def run_experiment(df, audit, output, *, source=SOURCE):
    """Run leakage-free train/test split, training-only EDA, 5-fold CV, and holdout eval."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    # Fix the holdout before inspecting data or selecting models. EDA uses training only.
    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.target, test_size=0.2, random_state=SEED, stratify=df.target
    )
    train_df = df.loc[X_train.index].copy()

    # EDA summaries (training split only)
    groups = train_df.groupby('label')[['length', 'word_count', 'digit_count']].agg(
        ['count', 'mean', 'median', 'std', 'min', 'max']
    ).round(2)
    groups.columns = ['_'.join(col) for col in groups.columns]
    groups.to_csv(output / 'eda_summary.csv')

    length_summary = train_df.groupby('label')['length'].agg(['count', 'mean', 'median', 'std']).round(2)
    word_summary = train_df.groupby('label')['word_count'].agg(['count', 'mean', 'median', 'std']).round(2)
    digit_summary = train_df.groupby('label')['digit_count'].agg(['mean', 'median']).round(2)
    feature_means = train_df.groupby('label')[['has_currency', 'has_url', 'uppercase_ratio', 'exclamation_count']].mean().round(4)

    corr_matrix = _generate_eda_charts(train_df, output)
    target_correlations = corr_matrix['target'].drop('target').sort_values(ascending=False).to_dict()

    word_rows = []
    for label, group in train_df.groupby('label'):
        v = CountVectorizer(stop_words='english', min_df=1, max_features=20000)
        mat = v.fit_transform(group.text)
        counts = np.asarray(mat.sum(axis=0)).ravel()
        for idx in np.argsort(counts)[-15:][::-1]:
            word_rows.append(
                {'label': label, 'word': v.get_feature_names_out()[idx], 'count': int(counts[idx])}
            )
    word_df = pd.DataFrame(word_rows)
    word_df.to_csv(output / 'word_frequencies.csv', index=False)
    _generate_word_chart(word_df, output)

    # 5-fold stratified CV inside training split
    models = model_candidates()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models.items():
        cv_t0 = time.perf_counter()
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring={
                'f1': 'f1',
                'precision': make_scorer(precision_score, zero_division=0),
                'recall': 'recall',
                'accuracy': 'accuracy',
            },
            error_score='raise',
        )
        cv_elapsed = time.perf_counter() - cv_t0
        rows.append({
            'model': name,
            **{k: round(float(np.mean(scores['test_' + k])), 6) for k in ('f1', 'precision', 'recall', 'accuracy')},
            'f1_std': round(float(np.std(scores['test_f1'])), 6),
            'cv_fold_f1s': [round(float(x), 6) for x in scores['test_f1']],
            'cv_total_fit_time_sec': round(float(cv_elapsed), 4),
            'mean_fold_fit_time_sec': round(float(np.mean(scores['fit_time'])), 4),
        })

    results = pd.DataFrame(rows).sort_values('f1', ascending=False)
    results.drop(columns=['cv_fold_f1s']).to_csv(output / 'cv_results.csv', index=False)

    # Model comparison chart
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    chart_df = results.set_index('model')[['f1', 'precision', 'recall', 'accuracy']]
    chart_df.plot.bar(ax=ax, ylim=(0, 1.08), rot=15)
    ax.set_title('5-Fold Stratified CV Performance Comparison (Training Split)')
    ax.set_ylabel('Score')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(output / 'model_comparison.png', dpi=150)
    plt.close(fig)

    # Select winning non-baseline model strictly from CV F1
    winner = results[results.model != 'majority_baseline'].iloc[0].model

    fit_t0 = time.perf_counter()
    model = models[winner].fit(X_train, y_train)
    winner_fit_time = round(time.perf_counter() - fit_t0, 4)

    base_t0 = time.perf_counter()
    baseline_model = models['majority_baseline'].fit(X_train, y_train)
    baseline_fit_time = round(time.perf_counter() - base_t0, 4)

    predicted = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    baseline_pred = baseline_model.predict(X_test)

    winner_test_metrics = _compute_metrics(y_test, predicted)
    winner_test_metrics['fit_time_seconds'] = winner_fit_time

    baseline_test_metrics = _compute_metrics(y_test, baseline_pred)
    baseline_test_metrics['fit_time_seconds'] = baseline_fit_time

    latency_stats = _measure_inference_latency(model, X_test)
    vocab_size = int(len(model.named_steps['tfidf'].vocabulary_))

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(
        np.array(winner_test_metrics['confusion_matrix']), display_labels=['ham', 'spam']
    ).plot(ax=ax, cmap='Blues')
    ax.set_title(f'Held-Out Test Confusion Matrix ({winner})')
    fig.tight_layout()
    fig.savefig(output / 'confusion_matrix.png', dpi=150)
    plt.close(fig)

    # Derive genuine analytical findings directly from observed statistics
    spam_med_len = float(length_summary.loc['spam', 'median'])
    ham_med_len = float(length_summary.loc['ham', 'median'])
    spam_mean_words = float(word_summary.loc['spam', 'mean'])
    ham_mean_words = float(word_summary.loc['ham', 'mean'])
    spam_mean_digits = float(digit_summary.loc['spam', 'mean'])
    ham_mean_digits = float(digit_summary.loc['ham', 'mean'])
    spam_curr_pct = float(feature_means.loc['spam', 'has_currency']) * 100
    ham_curr_pct = float(feature_means.loc['ham', 'has_currency']) * 100
    spam_url_pct = float(feature_means.loc['spam', 'has_url']) * 100
    ham_url_pct = float(feature_means.loc['ham', 'has_url']) * 100

    analytical_findings = [
        {
            'title': 'Spam messages are substantially longer and denser than legitimate SMS',
            'detail': (
                f"On the training split (n={len(X_train)}), spam messages have a median length of "
                f"{spam_med_len:g} characters ({spam_mean_words:.1f} mean words) versus {ham_med_len:g} "
                f"characters ({ham_mean_words:.1f} mean words) for legitimate ham messages—a "
                f"{spam_med_len - ham_med_len:+g} character median difference."
            ),
        },
        {
            'title': 'Numeric digits, currency symbols, and URLs strongly correlate with spam',
            'detail': (
                f"Training spam messages average {spam_mean_digits:.2f} digits per message vs "
                f"{ham_mean_digits:.2f} for ham (r={target_correlations.get('digit_count', 0):.3f} with spam). "
                f"Currency indicators appear in {spam_curr_pct:.1f}% of spam vs {ham_curr_pct:.1f}% of ham, "
                f"and URLs appear in {spam_url_pct:.1f}% of spam vs {ham_url_pct:.1f}% of ham."
            ),
        },
        {
            'title': 'Class imbalance makes accuracy misleading without F1-score and recall',
            'detail': (
                f"After removing {audit['duplicates_removed']} duplicates and "
                f"{audit['conflicting_records_removed']} conflicting records, spam accounts for only "
                f"{audit['spam_percentage']}% of the cleaned dataset ({audit['spam_count']} of "
                f"{audit['clean_records']}). The majority-class baseline reaches "
                f"{baseline_test_metrics['accuracy'] * 100:.2f}% test accuracy while detecting 0% of spam "
                f"(F1=0.000), whereas {winner} achieves F1={winner_test_metrics['f1']:.4f} "
                f"(Precision={winner_test_metrics['precision']:.4f}, Recall={winner_test_metrics['recall']:.4f})."
            ),
        },
    ]

    report = dict(
        source=source,
        random_seed=SEED,
        audit=audit,
        training_size=int(len(X_train)),
        test_size=int(len(X_test)),
        train_spam_count=int(y_train.sum()),
        train_ham_count=int((y_train == 0).sum()),
        test_spam_count=int(y_test.sum()),
        test_ham_count=int((y_test == 0).sum()),
        tfidf_vocabulary_size=vocab_size,
        selected_model=winner,
        selection='Highest mean spam F1-score on 5-fold stratified training CV; no holdout tuning',
        cv=rows,
        test=winner_test_metrics,
        test_average_precision=round(float(average_precision_score(y_test, probs)), 6),
        baseline_test=baseline_test_metrics,
        inference_latency=latency_stats,
        training_length_summary=length_summary.to_dict(orient='index'),
        training_word_count_summary=word_summary.to_dict(orient='index'),
        training_digit_summary=digit_summary.to_dict(orient='index'),
        training_feature_prevalence=feature_means.to_dict(orient='index'),
        target_correlations={k: round(float(v), 4) for k, v in target_correlations.items()},
        top_words={
            lbl: word_df[word_df['label'] == lbl][['word', 'count']].to_dict(orient='records')
            for lbl in ('ham', 'spam')
        },
        analytical_findings=analytical_findings,
        runtime_environment=dict(
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            processor=platform.processor() or platform.machine(),
            cpu_count=os.cpu_count(),
            sklearn_version=sklearn.__version__,
            pandas_version=pd.__version__,
            numpy_version=np.__version__,
        ),
        sklearn_version=sklearn.__version__,
    )

    (output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    joblib.dump(
        {
            'pipeline': model,
            'model_name': winner,
            'sklearn_version': sklearn.__version__,
            'source': source,
            'dataset_sha256': audit['sha256'],
            'vocabulary_size': vocab_size,
            'clean_records': audit['clean_records'],
            'training_size': int(len(X_train)),
            'test_size': int(len(X_test)),
            'test_f1': round(winner_test_metrics['f1'], 4),
        },
        output / 'spam_model.joblib',
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data',
        type=Path,
        default=None,
        help='Local UCI SMSSpamCollection file; default downloads official archive',
    )
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts')
    parser.add_argument(
        '--save-report',
        action='store_true',
        help='Also write sanitized aggregate metrics to backend/ml/reports/experiment_summary.json',
    )
    args = parser.parse_args()
    path = args.data if args.data else download_dataset()
    df, audit = load_clean(path)
    report = run_experiment(df, audit, args.output)
    if args.save_report:
        reports_dir = ROOT / 'reports'
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / 'experiment_summary.json').write_text(
            json.dumps(report, indent=2), encoding='utf-8'
        )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
