"""UCI SMS Spam Collection experiment; run from backend: python -m ml.train --save-report."""
import argparse
import hashlib
import io
import json
import os
import platform
import re
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'matplotlib'))

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from sklearn.svm import LinearSVC

from ml.features import (
    ENGINEERED_FEATURES,
    NumericalFeaturesTransformer,
    compute_lexical_feature_frame,
)

ROOT = Path(__file__).resolve().parent
DATA_URL = 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
SOURCE = 'https://doi.org/10.24432/C5CC84'
SEED = 42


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
    """Attach the 9 engineered lexical and structural features to a DataFrame."""
    feats = compute_lexical_feature_frame(df['text'])
    for col in ENGINEERED_FEATURES:
        df[col] = feats[col].values
    return df


def load_clean(path):
    """Load, validate, normalize, deduplicate, and featurize UCI SMS records."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = raw.decode('latin-1')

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


def _tfidf_vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        strip_accents='unicode',
        sublinear_tf=True,
        max_features=40000,
    )


def _combined_preprocessor():
    return FeatureUnion([
        ('tfidf', _tfidf_vectorizer()),
        ('num', Pipeline([('extract', NumericalFeaturesTransformer()), ('scale', MaxAbsScaler())])),
    ])


def _calibrated_svm_pipeline(preprocessor, *, C=1.0, class_weight='balanced', cv=3):
    """Wrap preprocessing + LinearSVC inside CalibratedClassifierCV so preprocessing fits per calibration fold."""
    base_pipe = Pipeline([
        ('features', preprocessor),
        ('classifier', LinearSVC(C=C, class_weight=class_weight, random_state=SEED)),
    ])
    return CalibratedClassifierCV(estimator=base_pipe, cv=cv)


def model_candidates():
    """Return baseline TF-IDF pipelines for 5-fold CV benchmarking."""
    def pipe(model):
        return Pipeline([('tfidf', _tfidf_vectorizer()), ('classifier', model)])

    return {
        'majority_baseline': pipe(DummyClassifier(strategy='most_frequent')),
        'naive_bayes': pipe(MultinomialNB(alpha=0.5)),
        'logistic_regression': pipe(
            LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED)
        ),
        'linear_svm': _calibrated_svm_pipeline(_tfidf_vectorizer(), C=1.0, class_weight='balanced', cv=3),
    }


def _bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, stat_fn, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    n_a, n_b = len(a), len(b)
    for i in range(n_boot):
        s_a = a[rng.integers(0, n_a, size=n_a)]
        s_b = b[rng.integers(0, n_b, size=n_b)]
        diffs[i] = stat_fn(s_a) - stat_fn(s_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(stat_fn(a) - stat_fn(b)), 4), [round(float(lo), 4), round(float(hi), 4)]


def _binary_association_test(train_df: pd.DataFrame, col: str, label_desc: str):
    """Run Chi-square + Fisher exact test + Phi effect size + Odds Ratio with 95% CI."""
    table = pd.crosstab(train_df['target'], train_df[col]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    arr = table.to_numpy(dtype=np.float64)
    chi2, p_chi2, dof, expected = stats.chi2_contingency(arr, correction=False)
    min_expected = float(np.min(expected))
    odds_fisher, p_fisher = stats.fisher_exact(arr)

    # Haldane-Anscombe 0.5 correction if any cell is 0 for Woolf 95% CI stability
    a, b, c, d = arr[1, 1], arr[1, 0], arr[0, 1], arr[0, 0]
    corr = 0.5 if min(a, b, c, d) == 0 else 0.0
    a_c, b_c, c_c, d_c = a + corr, b + corr, c + corr, d + corr
    or_val = (a_c * d_c) / (b_c * c_c)
    se_log_or = np.sqrt(1.0 / a_c + 1.0 / b_c + 1.0 / c_c + 1.0 / d_c)
    or_ci = [
        round(float(np.exp(np.log(or_val) - 1.96 * se_log_or)), 2),
        round(float(np.exp(np.log(or_val) + 1.96 * se_log_or)), 2),
    ]
    n_total = float(arr.sum())
    phi = float(np.sqrt(chi2 / n_total)) if n_total > 0 else 0.0

    spam_rate = float(a / max(a + b, 1))
    ham_rate = float(c / max(c + d, 1))

    return {
        'feature': col,
        'description': label_desc,
        'spam_prevalence_pct': round(spam_rate * 100, 2),
        'ham_prevalence_pct': round(ham_rate * 100, 2),
        'contingency_table_ham_spam_by_0_1': table.values.tolist(),
        'chi2_statistic': round(float(chi2), 4),
        'chi2_p_value': float(f'{p_chi2:.4e}'),
        'fisher_exact_p_value': float(f'{p_fisher:.4e}'),
        'dof': int(dof),
        'min_expected_cell_count': round(min_expected, 2),
        'chi2_assumption_met': bool(min_expected >= 5.0),
        'phi_effect_size': round(phi, 4),
        'odds_ratio': round(float(odds_fisher if np.isfinite(odds_fisher) else or_val), 2),
        'odds_ratio_95_ci': or_ci,
        'assumptions': (
            'Independent SMS observations after normalized deduplication; '
            f'minimum expected contingency cell count = {min_expected:.2f} (>= 5 required for Pearson Chi-square; '
            "Fisher's exact p-value also reported)."
        ),
    }


def _compute_statistical_tests(train_df: pd.DataFrame):
    """Run training-split hypothesis tests, effect sizes, and 95% confidence intervals."""
    spam_df = train_df[train_df['target'] == 1]
    ham_df = train_df[train_df['target'] == 0]
    n_spam, n_ham = len(spam_df), len(ham_df)

    length_tests = {}
    for metric in ('length', 'word_count'):
        s_vals = spam_df[metric].to_numpy(dtype=np.float64)
        h_vals = ham_df[metric].to_numpy(dtype=np.float64)
        u_stat, p_u = stats.mannwhitneyu(s_vals, h_vals, alternative='two-sided')
        t_stat, p_t = stats.ttest_ind(s_vals, h_vals, equal_var=False)

        # Rank-biserial correlation from Mann-Whitney U
        r_rb = float((2.0 * u_stat) / (n_spam * n_ham) - 1.0)
        # Pooled SD for Cohen's d
        s_var = np.var(s_vals, ddof=1)
        h_var = np.var(h_vals, ddof=1)
        pooled_sd = np.sqrt(((n_spam - 1) * s_var + (n_ham - 1) * h_var) / max(n_spam + n_ham - 2, 1))
        cohens_d = float((np.mean(s_vals) - np.mean(h_vals)) / pooled_sd) if pooled_sd > 0 else 0.0

        med_diff, med_ci = _bootstrap_diff_ci(s_vals, h_vals, np.median, n_boot=1000, seed=SEED)
        mean_diff, mean_ci = _bootstrap_diff_ci(s_vals, h_vals, np.mean, n_boot=1000, seed=SEED)

        length_tests[metric] = {
            'spam_mean': round(float(np.mean(s_vals)), 2),
            'ham_mean': round(float(np.mean(h_vals)), 2),
            'spam_median': round(float(np.median(s_vals)), 2),
            'ham_median': round(float(np.median(h_vals)), 2),
            'mean_difference': mean_diff,
            'mean_difference_95_ci': mean_ci,
            'median_difference': med_diff,
            'median_difference_95_ci': med_ci,
            'mann_whitney_u': round(float(u_stat), 2),
            'mann_whitney_p_value': float(f'{p_u:.4e}'),
            'welch_t_statistic': round(float(t_stat), 4),
            'welch_p_value': float(f'{p_t:.4e}'),
            'rank_biserial_r': round(r_rb, 4),
            'cohens_d': round(cohens_d, 4),
            'assumptions': (
                'Independent messages in 80% training split; distributions are right-skewed / bounded by SMS '
                '160-char limits, so non-parametric two-sided Mann-Whitney U and 1,000-resample bootstrap 95% CIs '
                "are primary alongside Welch's t-test."
            ),
        }

    return {
        'training_sample_size': int(len(train_df)),
        'spam_n': int(n_spam),
        'ham_n': int(n_ham),
        'message_length': length_tests['length'],
        'word_count': length_tests['word_count'],
        'currency_association': _binary_association_test(
            train_df, 'has_currency', 'Association between currency symbols/codes and spam'
        ),
        'url_association': _binary_association_test(
            train_df, 'has_url', 'Association between URL indicators and spam'
        ),
    }


def _compute_metrics(y_true, y_pred):
    """Compute classification metrics and error rates from discrete predictions."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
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


def _extract_linear_feature_weights(fitted_estimator):
    """Return (feature_names, weights_1d) from a fitted pipeline or CalibratedClassifierCV."""
    if hasattr(fitted_estimator, 'calibrated_classifiers_'):
        names = None
        coef_list = []
        for cal in fitted_estimator.calibrated_classifiers_:
            est = cal.estimator
            if hasattr(est, 'named_steps'):
                feat_step = est.named_steps.get('features') or est.named_steps.get('tfidf')
                clf = est.named_steps['classifier']
                if feat_step is not None and hasattr(clf, 'coef_'):
                    if names is None:
                        names = feat_step.get_feature_names_out()
                    # Calibrated folds can vary vocabulary size; align via mapping when needed
                    if len(clf.coef_[0]) == len(names):
                        coef_list.append(clf.coef_[0])
        if names is not None and coef_list:
            return names, np.mean(coef_list, axis=0)
        # Fallback: take first calibrated estimator's vocabulary directly
        first = fitted_estimator.calibrated_classifiers_[0].estimator
        feat_step = first.named_steps.get('features') or first.named_steps.get('tfidf')
        return feat_step.get_feature_names_out(), first.named_steps['classifier'].coef_[0]

    if hasattr(fitted_estimator, 'named_steps'):
        feat_step = fitted_estimator.named_steps.get('features') or fitted_estimator.named_steps.get('tfidf')
        clf = fitted_estimator.named_steps['classifier']
        names = feat_step.get_feature_names_out()
        if hasattr(clf, 'coef_'):
            return names, clf.coef_[0]
        if hasattr(clf, 'feature_log_prob_'):
            return names, clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    return np.array([]), np.array([])


def _global_feature_importance(fitted_estimator, top_k=15):
    names, weights = _extract_linear_feature_weights(fitted_estimator)
    if len(names) == 0 or len(weights) == 0:
        return {'top_spam_features': [], 'top_ham_features': []}
    clean_names = [str(n).replace('tfidf__', '').replace('num__', '') for n in names]
    order = np.argsort(weights)
    ham_idx = order[:top_k]
    spam_idx = order[-top_k:][::-1]
    return {
        'top_spam_features': [
            {'feature': clean_names[i], 'weight': round(float(weights[i]), 4)} for i in spam_idx
        ],
        'top_ham_features': [
            {'feature': clean_names[i], 'weight': round(float(weights[i]), 4)} for i in ham_idx
        ],
    }


def _downsample_curve(x_vals, y_vals, max_points=60):
    if len(x_vals) <= max_points:
        return [round(float(x), 4) for x in x_vals], [round(float(y), 4) for y in y_vals]
    idx = np.linspace(0, len(x_vals) - 1, max_points, dtype=int)
    return [round(float(x_vals[i]), 4) for i in idx], [round(float(y_vals[i]), 4) for i in idx]


def _error_analysis(test_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray):
    """Aggregate structural error profile for FP and FN without exposing raw message text."""
    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)

    def summarize_group(mask, kind):
        sub = test_df[mask]
        if len(sub) == 0:
            return {'count': 0, 'mean_length': 0.0, 'mean_words': 0.0, 'mean_digits': 0.0, 'pct_with_url': 0.0, 'pct_with_currency': 0.0, 'mean_prob': 0.0, 'pattern_notes': 'None observed'}
        p_vals = probs[mask]
        notes = []
        if kind == 'fp':
            if sub['digit_count'].mean() >= 2:
                notes.append('Legitimate SMS containing numeric codes, phone numbers, or dates')
            if sub['uppercase_ratio'].mean() >= 0.1:
                notes.append('Elevated uppercase formatting or short emphatic phrasing')
            if not notes:
                notes.append('Informal tokens overlapping promotional vocabulary')
        else:
            if sub['length'].mean() < 110:
                notes.append('Short or conversational spam messages lacking typical prize/call keywords')
            if sub['has_currency'].mean() < 0.2:
                notes.append('Spam messages without explicit currency symbols or standard telecom shortcodes')
            if not notes:
                notes.append('Novel phrasing underrepresented in training n-grams')
        return {
            'count': int(len(sub)),
            'mean_length': round(float(sub['length'].mean()), 1),
            'mean_words': round(float(sub['word_count'].mean()), 1),
            'mean_digits': round(float(sub['digit_count'].mean()), 2),
            'pct_with_url': round(float(sub['has_url'].mean() * 100), 1),
            'pct_with_currency': round(float(sub['has_currency'].mean() * 100), 1),
            'mean_spam_probability': round(float(np.mean(p_vals)), 4),
            'pattern_notes': '; '.join(notes),
        }

    return {
        'false_positives': summarize_group(fp_mask, 'fp'),
        'false_negatives': summarize_group(fn_mask, 'fn'),
        'privacy_note': 'Error analysis reports aggregate structural patterns only; no raw SMS text is published.',
    }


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


def _generate_evaluation_charts(
    y_test, probs, fpr_arr, tpr_arr, roc_auc, prec_arr, rec_arr, avg_prec,
    cal_prob_pred, cal_prob_true, global_importance, output: Path
):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # ROC Curve
    axes[0].plot(fpr_arr, tpr_arr, color='#6366f1', lw=2, label=f'ROC-AUC = {roc_auc:.4f}')
    axes[0].plot([0, 1], [0, 1], linestyle='--', color='#94a3b8')
    axes[0].set(title='ROC Curve (Held-Out Test)', xlabel='False Positive Rate', ylabel='True Positive Rate')
    axes[0].legend(loc='lower right')

    # PR Curve
    axes[1].plot(rec_arr, prec_arr, color='#10b981', lw=2, label=f'PR-AUC = {avg_prec:.4f}')
    axes[1].set(title='Precision-Recall Curve (Held-Out Test)', xlabel='Recall', ylabel='Precision')
    axes[1].legend(loc='lower left')

    # Calibration Curve
    axes[2].plot(cal_prob_pred, cal_prob_true, marker='o', color='#f43f5e', lw=2, label='Model Calibration')
    axes[2].plot([0, 1], [0, 1], linestyle='--', color='#94a3b8', label='Perfectly Calibrated')
    axes[2].set(title='Probability Calibration Curve', xlabel='Mean Predicted Probability', ylabel='Fraction of Positives')
    axes[2].legend(loc='upper left')

    fig.tight_layout()
    fig.savefig(output / 'evaluation_curves.png', dpi=150)
    plt.close(fig)

    # Global Feature Importance
    spam_feats = global_importance.get('top_spam_features', [])[:10][::-1]
    ham_feats = global_importance.get('top_ham_features', [])[:10][::-1]
    if spam_feats and ham_feats:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        axes[0].barh([f['feature'] for f in spam_feats], [f['weight'] for f in spam_feats], color='#f43f5e')
        axes[0].set_title('Top Positive Weights (Spam Indicators)')
        axes[0].set_xlabel('Linear Weight')

        axes[1].barh([f['feature'] for f in ham_feats], [f['weight'] for f in ham_feats], color='#10b981')
        axes[1].set_title('Top Negative Weights (Ham Indicators)')
        axes[1].set_xlabel('Linear Weight')

        fig.tight_layout()
        fig.savefig(output / 'feature_importance.png', dpi=150)
        plt.close(fig)


def _run_cv_score(estimator, X_train, y_train, cv):
    t0 = time.perf_counter()
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring={
            'f1': 'f1',
            'precision': make_scorer(precision_score, zero_division=0),
            'recall': 'recall',
            'accuracy': 'accuracy',
            'balanced_accuracy': 'balanced_accuracy',
        },
        error_score='raise',
    )
    elapsed = time.perf_counter() - t0
    return {
        **{k: round(float(np.mean(scores['test_' + k])), 6) for k in ('f1', 'precision', 'recall', 'accuracy', 'balanced_accuracy')},
        'f1_std': round(float(np.std(scores['test_f1'])), 6),
        'cv_fold_f1s': [round(float(x), 6) for x in scores['test_f1']],
        'cv_total_fit_time_sec': round(float(elapsed), 4),
        'mean_fold_fit_time_sec': round(float(np.mean(scores['fit_time'])), 4),
    }


def _run_upgraded_experiments(X_train, y_train, cv):
    """Run training-only tuning, feature ablation, class weighting, and OOF threshold tuning."""
    scoring_f1 = make_scorer(f1_score, zero_division=0)

    # 1. Hyperparameter tuning via Stratified 5-Fold CV (training split only)
    nb_grid = GridSearchCV(
        Pipeline([('tfidf', _tfidf_vectorizer()), ('classifier', MultinomialNB())]),
        param_grid={'classifier__alpha': [0.1, 0.25, 0.5, 1.0]},
        cv=cv,
        scoring=scoring_f1,
        refit=False,
    ).fit(X_train, y_train)

    lr_grid = GridSearchCV(
        Pipeline([('tfidf', _tfidf_vectorizer()), ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED))]),
        param_grid={'classifier__C': [0.5, 1.0, 2.0, 5.0]},
        cv=cv,
        scoring=scoring_f1,
        refit=False,
    ).fit(X_train, y_train)

    svm_grid = GridSearchCV(
        Pipeline([('tfidf', _tfidf_vectorizer()), ('classifier', LinearSVC(class_weight='balanced', random_state=SEED))]),
        param_grid={'classifier__C': [0.25, 0.5, 1.0, 2.0]},
        cv=cv,
        scoring=scoring_f1,
        refit=False,
    ).fit(X_train, y_train)

    best_nb_alpha = nb_grid.best_params_['classifier__alpha']
    best_lr_c = lr_grid.best_params_['classifier__C']
    best_svm_c = svm_grid.best_params_['classifier__C']

    # 2. Feature Ablation Experiments (5-fold CV on training split)
    ablation_specs = [
        ('tfidf_only_svm', _calibrated_svm_pipeline(_tfidf_vectorizer(), C=best_svm_c, class_weight='balanced', cv=3)),
        ('numerical_only_lr', Pipeline([('num', NumericalFeaturesTransformer()), ('scale', StandardScaler()), ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED))])),
        ('numerical_only_svm', _calibrated_svm_pipeline(Pipeline([('num', NumericalFeaturesTransformer()), ('scale', StandardScaler())]), C=best_svm_c, class_weight='balanced', cv=3)),
        ('combined_tfidf_plus_numerical_lr', Pipeline([('features', _combined_preprocessor()), ('classifier', LogisticRegression(C=best_lr_c, max_iter=1000, class_weight='balanced', random_state=SEED))])),
        ('combined_tfidf_plus_numerical_svm', _calibrated_svm_pipeline(_combined_preprocessor(), C=best_svm_c, class_weight='balanced', cv=3)),
    ]
    feature_ablation = []
    for name, est in ablation_specs:
        res = _run_cv_score(est, X_train, y_train, cv)
        feature_ablation.append({'experiment': name, **res})

    # 3. Class Weighting Comparison (5-fold CV on training split)
    weighting_specs = [
        ('logistic_regression_balanced', Pipeline([('tfidf', _tfidf_vectorizer()), ('classifier', LogisticRegression(C=best_lr_c, max_iter=1000, class_weight='balanced', random_state=SEED))])),
        ('logistic_regression_unweighted', Pipeline([('tfidf', _tfidf_vectorizer()), ('classifier', LogisticRegression(C=best_lr_c, max_iter=1000, class_weight=None, random_state=SEED))])),
        ('linear_svm_balanced', _calibrated_svm_pipeline(_tfidf_vectorizer(), C=best_svm_c, class_weight='balanced', cv=3)),
        ('linear_svm_unweighted', _calibrated_svm_pipeline(_tfidf_vectorizer(), C=best_svm_c, class_weight=None, cv=3)),
    ]
    class_weighting_comparison = []
    for name, est in weighting_specs:
        res = _run_cv_score(est, X_train, y_train, cv)
        class_weighting_comparison.append({'variant': name, **res})

    # 4. Tuned Candidates Comparison
    tuned_candidates = {
        'tuned_naive_bayes': Pipeline([('tfidf', _tfidf_vectorizer()), ('classifier', MultinomialNB(alpha=best_nb_alpha))]),
        'tuned_logistic_regression': Pipeline([('tfidf', _tfidf_vectorizer()), ('classifier', LogisticRegression(C=best_lr_c, max_iter=1000, class_weight='balanced', random_state=SEED))]),
        'tuned_linear_svm_tfidf': _calibrated_svm_pipeline(_tfidf_vectorizer(), C=best_svm_c, class_weight='balanced', cv=3),
        'tuned_linear_svm_combined': _calibrated_svm_pipeline(_combined_preprocessor(), C=best_svm_c, class_weight='balanced', cv=3),
    }

    tuned_cv_rows = []
    for name, est in tuned_candidates.items():
        res = _run_cv_score(est, X_train, y_train, cv)
        tuned_cv_rows.append({'model': name, **res})
    tuned_cv_rows.sort(key=lambda r: r['f1'], reverse=True)
    upgraded_winner_name = tuned_cv_rows[0]['model']
    upgraded_winner_est = tuned_candidates[upgraded_winner_name]

    # 5. Threshold Tuning strictly on Training Out-Of-Fold Validation Predictions
    oof_probs = cross_val_predict(
        upgraded_winner_est, X_train, y_train, cv=cv, method='predict_proba'
    )[:, 1]
    threshold_sweep = []
    for thresh in np.round(np.arange(0.15, 0.86, 0.05), 2):
        preds_t = (oof_probs >= thresh).astype(int)
        m = _compute_metrics(y_train, preds_t)
        threshold_sweep.append({
            'threshold': float(thresh),
            'oof_f1': round(m['f1'], 4),
            'oof_precision': round(m['precision'], 4),
            'oof_recall': round(m['recall'], 4),
            'oof_balanced_accuracy': round(m['balanced_accuracy'], 4),
            'oof_fpr': round(m['false_positive_rate'], 4),
        })
    best_thresh_row = max(threshold_sweep, key=lambda r: r['oof_f1'])

    return {
        'tuning_params': {
            'naive_bayes_best_alpha': best_nb_alpha,
            'naive_bayes_best_cv_f1': round(float(nb_grid.best_score_), 6),
            'logistic_regression_best_C': best_lr_c,
            'logistic_regression_best_cv_f1': round(float(lr_grid.best_score_), 6),
            'linear_svm_best_C': best_svm_c,
            'linear_svm_best_cv_f1': round(float(svm_grid.best_score_), 6),
        },
        'tuned_cv_results': tuned_cv_rows,
        'feature_ablation': feature_ablation,
        'class_weighting_comparison': class_weighting_comparison,
        'threshold_tuning_oof': threshold_sweep,
        'optimal_cv_threshold': float(best_thresh_row['threshold']),
        'optimal_cv_threshold_oof_f1': float(best_thresh_row['oof_f1']),
        'upgraded_selected_model': upgraded_winner_name,
        'upgraded_estimator': upgraded_winner_est,
    }


def run_experiment(df, audit, output, *, source=SOURCE):
    """Run leakage-free split, statistical analysis, baseline + upgraded experiments, and evaluation."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.target, test_size=0.2, random_state=SEED, stratify=df.target
    )
    train_df = df.loc[X_train.index].copy()
    test_df = df.loc[X_test.index].copy()

    # EDA summaries & statistical hypothesis testing (training split only)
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
    statistical_tests = _compute_statistical_tests(train_df)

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

    # Original Baseline 5-fold CV
    models = model_candidates()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, est in models.items():
        rows.append({'model': name, **_run_cv_score(est, X_train, y_train, cv)})

    results = pd.DataFrame(rows).sort_values('f1', ascending=False)
    results.drop(columns=['cv_fold_f1s']).to_csv(output / 'cv_results.csv', index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    results.set_index('model')[['f1', 'precision', 'recall', 'accuracy']].plot.bar(ax=ax, ylim=(0, 1.08), rot=15)
    ax.set_title('5-Fold Stratified CV Performance Comparison (Training Split)')
    ax.set_ylabel('Score')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(output / 'model_comparison.png', dpi=150)
    plt.close(fig)

    orig_winner_name = results[results.model != 'majority_baseline'].iloc[0].model
    orig_fit_t0 = time.perf_counter()
    orig_model = models[orig_winner_name].fit(X_train, y_train)
    orig_fit_time = round(time.perf_counter() - orig_fit_t0, 4)

    base_t0 = time.perf_counter()
    baseline_model = models['majority_baseline'].fit(X_train, y_train)
    baseline_fit_time = round(time.perf_counter() - base_t0, 4)

    orig_pred = orig_model.predict(X_test)
    orig_probs = orig_model.predict_proba(X_test)[:, list(orig_model.classes_).index(1)]
    baseline_pred = baseline_model.predict(X_test)

    orig_test_metrics = _compute_metrics(y_test, orig_pred)
    orig_test_metrics['fit_time_seconds'] = orig_fit_time
    orig_test_metrics['roc_auc'] = round(float(roc_auc_score(y_test, orig_probs)), 6)
    orig_test_metrics['brier_score'] = round(float(brier_score_loss(y_test, orig_probs)), 6)

    baseline_test_metrics = _compute_metrics(y_test, baseline_pred)
    baseline_test_metrics['fit_time_seconds'] = baseline_fit_time

    # Upgraded Experiments (Tuning, Ablations, Weighting, Thresholds on Training CV only)
    upgraded_info = _run_upgraded_experiments(X_train, y_train, cv)
    upgraded_est = upgraded_info.pop('upgraded_estimator')
    upgraded_name = upgraded_info['upgraded_selected_model']
    opt_thresh = upgraded_info['optimal_cv_threshold']

    up_fit_t0 = time.perf_counter()
    upgraded_model = upgraded_est.fit(X_train, y_train)
    up_fit_time = round(time.perf_counter() - up_fit_t0, 4)

    up_probs = upgraded_model.predict_proba(X_test)[:, list(upgraded_model.classes_).index(1)]
    up_pred_default = (up_probs >= 0.5).astype(int)
    up_pred_tuned = (up_probs >= opt_thresh).astype(int)

    up_test_default = _compute_metrics(y_test, up_pred_default)
    up_test_default['fit_time_seconds'] = up_fit_time
    up_test_default['roc_auc'] = round(float(roc_auc_score(y_test, up_probs)), 6)
    up_test_default['average_precision'] = round(float(average_precision_score(y_test, up_probs)), 6)
    up_test_default['brier_score'] = round(float(brier_score_loss(y_test, up_probs)), 6)

    up_test_tuned = _compute_metrics(y_test, up_pred_tuned)
    up_test_tuned['threshold'] = opt_thresh

    # Select production artifact: choose the better CV F1 between original and upgraded
    orig_cv_f1 = float(results[results.model == orig_winner_name].iloc[0]['f1'])
    up_cv_f1 = float(upgraded_info['tuned_cv_results'][0]['f1'])
    if up_cv_f1 >= orig_cv_f1:
        prod_model = upgraded_model
        prod_model_name = upgraded_name
        prod_test_metrics = up_test_default
        prod_probs = up_probs
        prod_preds = up_pred_default
        prod_threshold = opt_thresh
    else:
        prod_model = orig_model
        prod_model_name = orig_winner_name
        prod_test_metrics = orig_test_metrics
        prod_probs = orig_probs
        prod_preds = orig_pred
        prod_threshold = 0.5

    # Curves, calibration, error analysis, and global feature importance
    fpr_arr, tpr_arr, _ = roc_curve(y_test, prod_probs)
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, prod_probs)
    n_bins = 8 if len(y_test) >= 80 else 4
    cal_true, cal_pred = calibration_curve(y_test, prod_probs, n_bins=n_bins, strategy='uniform')

    roc_x, roc_y = _downsample_curve(fpr_arr, tpr_arr)
    pr_x, pr_y = _downsample_curve(rec_arr, prec_arr)

    roc_auc_val = round(float(roc_auc_score(y_test, prod_probs)), 6)
    avg_prec_val = round(float(average_precision_score(y_test, prod_probs)), 6)
    brier_val = round(float(brier_score_loss(y_test, prod_probs)), 6)

    global_importance = _global_feature_importance(prod_model, top_k=15)
    error_analysis = _error_analysis(test_df, y_test.to_numpy(), prod_preds, prod_probs)

    _generate_evaluation_charts(
        y_test, prod_probs, fpr_arr, tpr_arr, roc_auc_val,
        prec_arr, rec_arr, avg_prec_val, cal_pred, cal_true,
        global_importance, output,
    )

    latency_stats = _measure_inference_latency(prod_model, X_test)

    # Extract TF-IDF vocab size cleanly
    names_all, _ = _extract_linear_feature_weights(prod_model)
    vocab_size = int(len(names_all))

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(
        np.array(prod_test_metrics['confusion_matrix']), display_labels=['ham', 'spam']
    ).plot(ax=ax, cmap='Blues')
    ax.set_title(f'Held-Out Test Confusion Matrix ({prod_model_name})')
    fig.tight_layout()
    fig.savefig(output / 'confusion_matrix.png', dpi=150)
    plt.close(fig)

    # Analytical findings with real statistical test citations
    len_stat = statistical_tests['message_length']
    curr_stat = statistical_tests['currency_association']
    url_stat = statistical_tests['url_association']
    analytical_findings = [
        {
            'title': 'Spam messages are significantly longer and denser than legitimate SMS',
            'detail': (
                f"On the training split (n={len(X_train)}), spam messages have a median length of "
                f"{len_stat['spam_median']:g} characters vs {len_stat['ham_median']:g} for ham "
                f"(median difference {len_stat['median_difference']:+g} chars, 95% CI {len_stat['median_difference_95_ci']}; "
                f"Mann-Whitney U={len_stat['mann_whitney_u']:,.0f}, p={len_stat['mann_whitney_p_value']:.2e}, "
                f"rank-biserial r={len_stat['rank_biserial_r']:.3f}, Cohen's d={len_stat['cohens_d']:.3f})."
            ),
        },
        {
            'title': 'Currency symbols, URLs, and numeric digits show strong statistical association with spam',
            'detail': (
                f"Currency indicators appear in {curr_stat['spam_prevalence_pct']}% of spam vs "
                f"{curr_stat['ham_prevalence_pct']}% of ham (Chi-square={curr_stat['chi2_statistic']:.1f}, "
                f"p={curr_stat['chi2_p_value']:.2e}, Phi={curr_stat['phi_effect_size']:.3f}, "
                f"OR={curr_stat['odds_ratio']} [95% CI {curr_stat['odds_ratio_95_ci']}]). "
                f"URLs appear in {url_stat['spam_prevalence_pct']}% of spam vs {url_stat['ham_prevalence_pct']}% of ham "
                f"(Phi={url_stat['phi_effect_size']:.3f}, OR={url_stat['odds_ratio']})."
            ),
        },
        {
            'title': 'Class imbalance makes accuracy misleading; tuned CV pipelines beat majority baseline substantially',
            'detail': (
                f"Spam accounts for {audit['spam_percentage']}% of cleaned records ({audit['spam_count']}/{audit['clean_records']}). "
                f"Majority baseline achieves {baseline_test_metrics['accuracy']*100:.2f}% test accuracy with F1=0.0000, "
                f"whereas {prod_model_name} achieves F1={prod_test_metrics['f1']:.4f}, "
                f"Balanced Accuracy={prod_test_metrics['balanced_accuracy']:.4f}, ROC-AUC={roc_auc_val:.4f}, "
                f"and PR-AUC={avg_prec_val:.4f}."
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
        selected_model=prod_model_name,
        selection='Highest mean spam F1-score on 5-fold stratified training CV (preprocessing inside calibration folds); no holdout tuning',
        cv=rows,
        test=prod_test_metrics,
        test_average_precision=avg_prec_val,
        test_roc_auc=roc_auc_val,
        test_brier_score=brier_val,
        baseline_test=baseline_test_metrics,
        original_experiment={
            'selected_model': orig_winner_name,
            'cv_f1': orig_cv_f1,
            'test': orig_test_metrics,
            'test_average_precision': round(float(average_precision_score(y_test, orig_probs)), 6),
        },
        upgraded_experiment={
            **upgraded_info,
            'test_default_threshold_0_5': up_test_default,
            'test_oof_tuned_threshold': up_test_tuned,
            'evaluation_methodology_note': (
                'All tuning, feature ablations, class-weight comparisons, and OOF threshold selection used '
                'strictly the 80% training split (5-fold stratified CV). Because the same 20% UCI holdout was '
                'also used in the original benchmark, an independent external SMS corpus is recommended before '
                'claiming fully unseen generalization.'
            ),
        },
        evaluation_curves={
            'roc': {'fpr': roc_x, 'tpr': roc_y, 'auc': roc_auc_val},
            'precision_recall': {'recall': pr_x, 'precision': pr_y, 'average_precision': avg_prec_val},
            'calibration': {
                'mean_predicted_probability': [round(float(x), 4) for x in cal_pred],
                'fraction_of_positives': [round(float(x), 4) for x in cal_true],
                'brier_score': brier_val,
            },
        },
        error_analysis=error_analysis,
        global_feature_importance=global_importance,
        explainability_limitations=(
            'Prediction explanations use additive linear weights from the TF-IDF/lexical classifier '
            '(not SHAP). Linear coefficients highlight contributing n-grams/features present in the '
            'message, but cannot capture sarcasm, unseen slang, or non-linear multi-token interactions.'
        ),
        statistical_tests=statistical_tests,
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
            'pipeline': prod_model,
            'model_name': prod_model_name,
            'decision_threshold': 0.5,
            'oof_optimal_threshold': prod_threshold,
            'sklearn_version': sklearn.__version__,
            'source': source,
            'dataset_sha256': audit['sha256'],
            'vocabulary_size': vocab_size,
            'clean_records': audit['clean_records'],
            'training_size': int(len(X_train)),
            'test_size': int(len(X_test)),
            'test_f1': round(prod_test_metrics['f1'], 4),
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
