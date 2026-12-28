"""Unit tests for UCI SMS data cleaning, feature engineering, training, and inference fallback."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ml import inference
from ml.train import ENGINEERED_FEATURES, load_clean, run_experiment


class TestSMS(unittest.TestCase):
    def test_cleaning_features_pipeline_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'SMSSpamCollection'
            out = root / 'artifacts'
            rows = [f'ham\tmeeting lunch schedule colleague item {i}' for i in range(60)]
            rows += [f'spam\tWIN PRIZE cash £500 claim reward http://bit.ly/win{i}!' for i in range(30)]
            # Add duplicate (different case/spacing), conflicting pair, and empty message
            rows += [
                'ham\t  MEETING   lunch schedule colleague item 0  ',
                'spam\tconflicting entry',
                'ham\tconflicting entry',
                'ham\t   ',
            ]
            data.write_text('\n'.join(rows), encoding='utf-8')

            df, audit = load_clean(data)
            self.assertEqual(len(df), 90)
            self.assertEqual(audit['raw_records'], 94)
            self.assertEqual(audit['duplicates_removed'], 1)
            self.assertEqual(audit['conflicting_records_removed'], 2)
            self.assertEqual(audit['empty_removed'], 1)
            self.assertEqual(audit['ham_count'], 60)
            self.assertEqual(audit['spam_count'], 30)

            # Verify engineered features
            for col in ENGINEERED_FEATURES:
                self.assertIn(col, df.columns)
            spam_row = df[df['label'] == 'spam'].iloc[0]
            self.assertGreater(spam_row['digit_count'], 0)
            self.assertEqual(spam_row['has_currency'], 1)
            self.assertEqual(spam_row['has_url'], 1)
            self.assertGreater(spam_row['exclamation_count'], 0)

            report = run_experiment(df, audit, out, source='SYNTHETIC TEST FIXTURE — NOT UCI')
            self.assertEqual(report['training_size'] + report['test_size'], 90)
            self.assertEqual(sum(map(sum, report['test']['confusion_matrix'])), report['test_size'])
            self.assertIn('false_positive_rate', report['test'])
            self.assertIn('false_negative_rate', report['test'])
            self.assertIn('mean_ms', report['inference_latency'])
            self.assertTrue((out / 'metrics.json').is_file())
            self.assertTrue((out / 'feature_correlation.png').is_file())
            self.assertTrue((out / 'top_words.png').is_file())

            inference.load_model.cache_clear()
            with patch.object(inference, 'MODEL_PATH', out / 'spam_model.joblib'):
                spam_pred = inference.predict_sms('win cash prize claim')
                self.assertEqual(spam_pred['label'], 'spam')
                self.assertIn('explanation', spam_pred)
                self.assertTrue(0 <= spam_pred['spam_probability'] <= 1)

                ham_pred = inference.predict_sms('meeting lunch colleague')
                self.assertEqual(ham_pred['label'], 'ham')
                self.assertIsNone(inference.predict_sms('   '))

            inference.load_model.cache_clear()
            with patch.object(inference, 'MODEL_PATH', root / 'missing.joblib'):
                self.assertIsNone(inference.predict_sms('test message'))
                status = inference.get_model_status()
                self.assertFalse(status['model_available'])


if __name__ == '__main__':
    unittest.main()
