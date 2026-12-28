"""API integration, regression, validation, and missing-model fallback tests."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app
from ml import inference
from routes import ml as ml_routes


class TestApiIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_and_root(self):
        root_res = self.client.get('/')
        self.assertEqual(root_res.status_code, 200)
        self.assertEqual(root_res.json()['status'], 'online')

        health_res = self.client.get('/api/health')
        self.assertEqual(health_res.status_code, 200)
        body = health_res.json()
        self.assertEqual(body['status'], 'online')
        self.assertTrue(body['active_capabilities']['heuristic_nlp'])

    def test_analyze_scam_and_safe_messages_plus_history(self):
        scam_payload = {
            'input_type': 'message',
            'text': (
                'Congratulations! You have been selected for a remote data entry position '
                'with a salary of ₹45,000/month. Pay a refundable registration fee of ₹999 immediately. '
                'Send your Aadhaar, PAN and bank details.'
            ),
            'url': '',
            'use_llm': False,
        }
        res = self.client.post('/api/analyze', json=scam_payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data['risk_level'], 'HIGH')
        self.assertIn('Fake Job', data['category'])
        self.assertGreaterEqual(len(data['indicators']), 3)
        item_id = data['id']

        # If model artifact exists on disk, sms_prediction should be populated with valid fields
        if inference.MODEL_PATH.is_file():
            self.assertIsNotNone(data['sms_prediction'])
            self.assertIn(data['sms_prediction']['label'], ('spam', 'ham'))
            self.assertIsInstance(data['sms_prediction']['explanation'], str)

        # Safe message regression check
        safe_res = self.client.post(
            '/api/analyze',
            json={
                'input_type': 'message',
                'text': 'Hi Mom, I will be home around 6 PM today. Let me know if you need groceries.',
                'url': '',
                'use_llm': False,
            },
        )
        self.assertEqual(safe_res.status_code, 200)
        self.assertIn(safe_res.json()['risk_level'], ('SAFE', 'LOW'))

        # Verify history persisted & clean up synthetic test records
        hist_res = self.client.get('/api/history')
        self.assertEqual(hist_res.status_code, 200)
        self.assertTrue(any(h['id'] == item_id for h in hist_res.json()))
        self.client.delete(f'/api/history/{item_id}')
        self.client.delete(f'/api/history/{safe_res.json()["id"]}')

    def test_analyze_url_and_invalid_inputs(self):
        # URL analysis endpoint
        url_res = self.client.post('/api/analyze-url', json={'url': 'http://sbi-netbanking-verify.xyz/login'})
        self.assertEqual(url_res.status_code, 200)
        self.assertEqual(url_res.json()['risk'], 'HIGH')

        # Empty analyze request -> 400
        empty_res = self.client.post('/api/analyze', json={'input_type': 'message', 'text': '   ', 'url': ''})
        self.assertEqual(empty_res.status_code, 400)

        # Invalid input_type -> 400
        bad_type = self.client.post('/api/analyze', json={'input_type': 'audio', 'text': 'hello'})
        self.assertEqual(bad_type.status_code, 400)

        # Oversized text -> 400
        huge_text = self.client.post('/api/analyze', json={'input_type': 'message', 'text': 'a' * 50001})
        self.assertEqual(huge_text.status_code, 400)

        # Empty URL -> 400
        empty_url = self.client.post('/api/analyze-url', json={'url': '  '})
        self.assertEqual(empty_url.status_code, 400)

    def test_missing_model_fallback_in_api(self):
        inference.load_model.cache_clear()
        with patch.object(inference, 'MODEL_PATH', Path('/nonexistent/spam_model.joblib')):
            res = self.client.post(
                '/api/analyze',
                json={
                    'input_type': 'message',
                    'text': 'URGENT! Your bank account suspended. Share the OTP and pay ₹999 registration fee immediately.',
                    'use_llm': False,
                },
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertIsNone(body['sms_prediction'])
            self.assertEqual(body['risk_level'], 'HIGH')
            self.client.delete(f'/api/history/{body["id"]}')
        inference.load_model.cache_clear()

    def test_ml_endpoints_and_unavailable_fallback(self):
        meta_res = self.client.get('/api/ml/metadata')
        self.assertEqual(meta_res.status_code, 200)
        self.assertIn('model_available', meta_res.json())

        if ml_routes.METRICS_PATH.is_file() or ml_routes.REPORT_PATH.is_file():
            stats_res = self.client.get('/api/ml/dataset-stats')
            self.assertEqual(stats_res.status_code, 200)
            self.assertIn('audit', stats_res.json())

            exp_res = self.client.get('/api/ml/experiments')
            self.assertEqual(exp_res.status_code, 200)
            self.assertIn('cv', exp_res.json())
            self.assertIn('test', exp_res.json())

        # Verify clean 503 when saved experiment reports are absent
        with patch.object(ml_routes, 'METRICS_PATH', Path('/nonexistent/metrics.json')), \
             patch.object(ml_routes, 'REPORT_PATH', Path('/nonexistent/report.json')):
            res_503 = self.client.get('/api/ml/experiments')
            self.assertEqual(res_503.status_code, 503)


if __name__ == '__main__':
    unittest.main()
