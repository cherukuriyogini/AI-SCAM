"""Comprehensive unit tests for UCI SMS data cleaning, statistics, feature pipelines, and inference."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import sklearn

from ml import inference
from ml.features import ENGINEERED_FEATURES, NumericalFeaturesTransformer, compute_lexical_feature_frame
from ml.train import load_clean, run_experiment


def _write_synthetic_dataset(path: Path, n_ham=60, n_spam=30):
    rows = [f'ham\tmeeting lunch schedule colleague item {i}' for i in range(n_ham)]
    rows += [f'spam\tWIN PRIZE cash £500 claim reward http://bit.ly/win{i}!' for i in range(n_spam)]
    # Normalized duplicate, conflicting pair, and empty row
    rows += [
        'ham\t  MEETING   lunch schedule colleague item 0  ',
        'spam\tconflicting entry',
        'ham\tconflicting entry',
        'ham\t   ',
    ]
    path.write_text('\n'.join(rows), encoding='utf-8')


def test_load_clean_deduplication_and_validation(tmp_path):
    data = tmp_path / 'SMSSpamCollection'
    _write_synthetic_dataset(data)

    df, audit = load_clean(data)
    assert len(df) == 90
    assert audit['raw_records'] == 94
    assert audit['missing_values_detected'] == 0
    assert audit['duplicates_removed'] == 1
    assert audit['conflicting_records_removed'] == 2
    assert audit['empty_removed'] == 1
    assert audit['ham_count'] == 60
    assert audit['spam_count'] == 30
    assert audit['imbalance_ratio'] == 2.0


def test_load_clean_rejects_malformed_and_small_datasets(tmp_path):
    bad = tmp_path / 'bad.tsv'
    bad.write_text('not_a_valid_label\thello world\n', encoding='utf-8')
    with pytest.raises(ValueError, match='tab-separated'):
        load_clean(bad)

    tiny = tmp_path / 'tiny.tsv'
    tiny.write_text('ham\thello\nspam\twin prize\n', encoding='utf-8')
    with pytest.raises(ValueError, match='at least 10'):
        load_clean(tiny)


def test_feature_extraction_and_transformer():
    texts = [
        'Hi friend, call me later',
        'URGENT! Win £1000 now at https://example.com!! 9876543210',
    ]
    df = compute_lexical_feature_frame(texts)
    assert list(df.columns) == ENGINEERED_FEATURES
    assert df.loc[0, 'has_currency'] == 0
    assert df.loc[0, 'has_url'] == 0
    assert df.loc[1, 'has_currency'] == 1
    assert df.loc[1, 'has_url'] == 1
    assert df.loc[1, 'digit_count'] >= 14
    assert df.loc[1, 'exclamation_count'] == 3

    transformer = NumericalFeaturesTransformer()
    mat = transformer.fit_transform(texts)
    assert mat.shape == (2, len(ENGINEERED_FEATURES))
    assert list(transformer.get_feature_names_out()) == ENGINEERED_FEATURES


def test_training_pipeline_statistics_evaluation_and_inference(tmp_path):
    data = tmp_path / 'SMSSpamCollection'
    out = tmp_path / 'artifacts'
    _write_synthetic_dataset(data)

    df, audit = load_clean(data)
    report = run_experiment(df, audit, out, source='SYNTHETIC TEST FIXTURE — NOT UCI')

    assert report['training_size'] + report['test_size'] == 90
    assert sum(map(sum, report['test']['confusion_matrix'])) == report['test_size']
    assert 0.0 <= report['test_roc_auc'] <= 1.0
    assert 0.0 <= report['test_brier_score'] <= 1.0
    assert 'statistical_tests' in report
    assert 'mann_whitney_p_value' in report['statistical_tests']['message_length']
    assert 'chi2_p_value' in report['statistical_tests']['currency_association']
    assert 'upgraded_experiment' in report
    assert 'feature_ablation' in report['upgraded_experiment']
    assert 'threshold_tuning_oof' in report['upgraded_experiment']
    assert 'error_analysis' in report
    assert 'global_feature_importance' in report

    for fname in (
        'metrics.json',
        'spam_model.joblib',
        'class_distribution.png',
        'message_lengths.png',
        'feature_correlation.png',
        'top_words.png',
        'model_comparison.png',
        'confusion_matrix.png',
        'evaluation_curves.png',
    ):
        assert (out / fname).is_file(), f'Missing artifact {fname}'

    inference.load_model.cache_clear()
    with patch.object(inference, 'MODEL_PATH', out / 'spam_model.joblib'):
        spam_pred = inference.predict_sms('win cash prize claim £500')
        assert spam_pred['label'] == 'spam'
        assert 0.0 <= spam_pred['spam_probability'] <= 1.0
        assert isinstance(spam_pred['explanation'], str) and len(spam_pred['explanation']) > 10
        assert isinstance(spam_pred['top_signals'], list)

        ham_pred = inference.predict_sms('meeting lunch colleague schedule')
        assert ham_pred['label'] == 'ham'
        assert 0.0 <= ham_pred['spam_probability'] <= 1.0
        assert inference.predict_sms('   ') is None

        batch_res = inference.predict_sms_batch([
            'win £500 cash prize claim now',
            'lunch meeting schedule colleague',
        ])
        assert len(batch_res['predictions']) == 2
        assert batch_res['predictions'][0]['label'] == 'spam'
        assert batch_res['predictions'][1]['label'] == 'ham'
        assert batch_res['batch_latency_ms'] >= 0

        status = inference.get_model_status()
        assert status['model_available'] is True


def test_missing_and_incompatible_model_fallbacks(tmp_path):
    inference.load_model.cache_clear()
    with patch.object(inference, 'MODEL_PATH', tmp_path / 'missing.joblib'):
        assert inference.predict_sms('test message') is None
        status = inference.get_model_status()
        assert status['model_available'] is False
        with pytest.raises(FileNotFoundError):
            inference.predict_sms_batch(['hello'])

    # Simulate incompatible sklearn version bundle
    fake_bundle = tmp_path / 'incompatible.joblib'
    import joblib
    joblib.dump({'pipeline': None, 'sklearn_version': '0.0.0-incompatible'}, fake_bundle)
    inference.load_model.cache_clear()
    with patch.object(inference, 'MODEL_PATH', fake_bundle):
        assert inference.predict_sms('test message') is None
        status = inference.get_model_status()
        assert status['model_available'] is False
        assert 'incompatible' in status['status_detail'].lower() or 'differ' in status['status_detail'].lower()
    inference.load_model.cache_clear()
