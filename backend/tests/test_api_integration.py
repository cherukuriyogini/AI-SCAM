"""API integration, validation, batch prediction, privacy isolation, and fallback tests."""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app
from ml import inference
from routes import ml as ml_routes

client = TestClient(app)


def test_health_and_root():
    root_res = client.get('/')
    assert root_res.status_code == 200
    assert root_res.json()['status'] == 'online'

    health_res = client.get('/api/health')
    assert health_res.status_code == 200
    body = health_res.json()
    assert body['status'] == 'online'
    assert body['active_capabilities']['heuristic_nlp'] is True


def test_analyze_scam_safe_and_session_privacy():
    session_a = {'X-Session-ID': 'test-session-alpha-001'}
    session_b = {'X-Session-ID': 'test-session-beta-002'}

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
    res = client.post('/api/analyze', json=scam_payload, headers=session_a)
    assert res.status_code == 200
    data = res.json()
    assert data['risk_level'] == 'HIGH'
    assert 'Fake Job' in data['category']
    assert len(data['indicators']) >= 3
    item_id = data['id']

    if inference.MODEL_PATH.is_file():
        assert data['sms_prediction'] is not None
        assert data['sms_prediction']['label'] in ('spam', 'ham')
        assert 0.0 <= data['sms_prediction']['spam_probability'] <= 1.0
        assert isinstance(data['sms_prediction']['explanation'], str)

    # Safe message check
    safe_res = client.post(
        '/api/analyze',
        json={
            'input_type': 'message',
            'text': 'Hi Mom, I will be home around 6 PM today. Let me know if you need groceries.',
            'url': '',
            'use_llm': False,
        },
        headers=session_a,
    )
    assert safe_res.status_code == 200
    assert safe_res.json()['risk_level'] in ('SAFE', 'LOW')

    # Session A sees its own history
    hist_a = client.get('/api/history', headers=session_a)
    assert hist_a.status_code == 200
    assert any(h['id'] == item_id for h in hist_a.json())

    # Unscoped caller gets empty list and cannot delete
    assert client.get('/api/history').json() == []
    assert client.delete(f'/api/history/{item_id}').status_code == 403

    # Session B cannot see or delete Session A's private scan history
    hist_b = client.get('/api/history', headers=session_b)
    assert hist_b.status_code == 200
    assert not any(h['id'] == item_id for h in hist_b.json())
    assert client.delete(f'/api/history/{item_id}', headers=session_b).status_code == 404

    # Clear all session history
    assert client.delete('/api/history', headers=session_a).status_code == 200
    assert client.get('/api/history', headers=session_a).json() == []
    assert client.delete('/api/history').status_code == 403


def test_analyze_url_ocr_and_input_validation():
    url_res = client.post('/api/analyze-url', json={'url': 'http://sbi-netbanking-verify.xyz/login'})
    assert url_res.status_code == 200
    assert url_res.json()['risk'] == 'HIGH'

    assert client.post('/api/analyze', json={'input_type': 'message', 'text': '   ', 'url': ''}).status_code == 400
    assert client.post('/api/analyze', json={'input_type': 'audio', 'text': 'hello'}).status_code == 400
    assert client.post('/api/analyze', json={'input_type': 'message', 'text': 'a' * 50001}).status_code == 400
    assert client.post('/api/analyze-url', json={'url': '  '}).status_code == 400

    # Non-image file rejected on /api/ocr
    ocr_bad = client.post('/api/ocr', files={'file': ('notes.txt', b'hello', 'text/plain')})
    assert ocr_bad.status_code == 400


def test_missing_model_fallback_in_api():
    inference.load_model.cache_clear()
    with patch.object(inference, 'MODEL_PATH', Path('/nonexistent/spam_model.joblib')):
        res = client.post(
            '/api/analyze',
            json={
                'input_type': 'message',
                'text': 'URGENT! Your bank account suspended. Share the OTP and pay ₹999 registration fee immediately.',
                'use_llm': False,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body['sms_prediction'] is None
        assert body['risk_level'] == 'HIGH'
    inference.load_model.cache_clear()


def test_ml_telemetry_endpoints_and_unavailable_fallback():
    meta_res = client.get('/api/ml/metadata')
    assert meta_res.status_code == 200
    assert 'model_available' in meta_res.json()

    if ml_routes.METRICS_PATH.is_file() or ml_routes.REPORT_PATH.is_file():
        stats_res = client.get('/api/ml/dataset-stats')
        assert stats_res.status_code == 200
        assert 'audit' in stats_res.json()
        assert 'statistical_tests' in stats_res.json()

        exp_res = client.get('/api/ml/experiments')
        assert exp_res.status_code == 200
        body = exp_res.json()
        assert 'cv' in body and 'test' in body
        assert 'upgraded_experiment' in body
        assert 'evaluation_curves' in body

    with patch.object(ml_routes, 'METRICS_PATH', Path('/nonexistent/metrics.json')), \
         patch.object(ml_routes, 'REPORT_PATH', Path('/nonexistent/report.json')):
        assert client.get('/api/ml/experiments').status_code == 503
        assert client.get('/api/ml/dataset-stats').status_code == 503


def test_batch_predict_csv_validation_and_inference():
    # Invalid file type
    bad_ext = client.post('/api/ml/batch-predict', files={'file': ('data.txt', b'id,text\n1,hi', 'text/plain')})
    assert bad_ext.status_code == 400

    # Empty file
    empty_file = client.post('/api/ml/batch-predict', files={'file': ('empty.csv', b'', 'text/csv')})
    assert empty_file.status_code == 400

    # Missing required text column
    missing_col = client.post('/api/ml/batch-predict', files={'file': ('bad.csv', b'id,author\n1,alice', 'text/csv')})
    assert missing_col.status_code == 400

    # All-empty messages
    all_empty = client.post('/api/ml/batch-predict', files={'file': ('blank.csv', b'id,text\n1,\n2,   \n', 'text/csv')})
    assert all_empty.status_code == 400

    # Custom text_column mismatch & >2000 rows limit
    bad_col_param = client.post('/api/ml/batch-predict?text_column=missing', files={'file': ('ok.csv', b'id,text\n1,hi', 'text/csv')})
    assert bad_col_param.status_code == 400

    too_many = ('id,text\n' + '\n'.join(f'{i},hello' for i in range(2005))).encode('utf-8')
    assert client.post('/api/ml/batch-predict', files={'file': ('big.csv', too_many, 'text/csv')}).status_code == 400

    if inference.MODEL_PATH.is_file():
        csv_body = (
            'id,text\n'
            'm1,"URGENT! Win £1000 cash prize now. Call 08001234567 to claim!"\n'
            'm2,"Hey, are we meeting at 5pm today?"\n'
            'm3,""\n'
        ).encode('utf-8')
        res = client.post('/api/ml/batch-predict', files={'file': ('batch.csv', csv_body, 'text/csv')})
        assert res.status_code == 200
        payload = res.json()
        assert payload['summary']['total_rows'] == 3
        assert payload['summary']['processed_rows'] == 2
        assert payload['summary']['skipped_empty'] == 1
        assert payload['results'][0]['label'] == 'spam'
        assert payload['results'][1]['label'] == 'ham'
        assert payload['results'][2]['status'] == 'skipped_empty'

        # Downloadable CSV mode
        dl_res = client.post('/api/ml/batch-predict?download=true', files={'file': ('batch.csv', csv_body, 'text/csv')})
        assert dl_res.status_code == 200
        assert 'text/csv' in dl_res.headers['content-type']
        assert 'm1,predicted,spam' in dl_res.text
