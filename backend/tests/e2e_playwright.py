"""Playwright end-to-end verification against live FastAPI + built React SPA."""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / 'backend'
DIST_DIR = ROOT / 'frontend' / 'dist'
API_PORT = 8000
WEB_PORT = 5173
API_BASE = f'http://127.0.0.1:{API_PORT}'
WEB_BASE = f'http://127.0.0.1:{WEB_PORT}'


def wait_for_url(url: str, timeout: float = 20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f'Service did not become ready at {url}')


def run_e2e():
    assert (DIST_DIR / 'index.html').is_file(), 'Build frontend first: cd frontend && npm run build'

    env = os.environ.copy()
    env['PYTHONPATH'] = str(BACKEND_DIR)
    api_proc = subprocess.Popen(
        [sys.executable, '-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', str(API_PORT)],
        cwd=str(BACKEND_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    web_proc = subprocess.Popen(
        [sys.executable, '-m', 'http.server', str(WEB_PORT), '--bind', '127.0.0.1'],
        cwd=str(DIST_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for_url(f'{API_BASE}/api/health')
        wait_for_url(f'{WEB_BASE}/index.html')
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()

            page.goto(WEB_BASE, wait_until='networkidle')
            assert 'ScamInvestigation AI' in page.title(), f'Unexpected title: {page.title()}'

            # Wait for live backend badge
            page.get_by_text('ML + AI Backend Active').wait_for(timeout=15000)

            # Submit synthetic spam/scam message
            textarea = page.locator('textarea').first
            textarea.fill(
                'URGENT! You have won £1000 cash prize. Pay ₹999 registration fee at http://sbi-verify.xyz/login'
            )
            page.get_by_role('button', name='Analyze for Scam').click()

            # Verify both Heuristic Result AND Real ML Signal card appear
            page.get_by_text('SMS Spam Classifier Signal').wait_for(timeout=15000)
            page.get_by_text('Spam Predicted').wait_for(timeout=5000)
            page.get_by_text('Estimated Spam Probability').wait_for(timeout=5000)

            # Navigate to Data Science dashboard tab
            page.get_by_role('button', name='Data Science').first.click()
            page.get_by_text('SMS Spam Classification — Statistical EDA, Ablations & Evaluation').wait_for(timeout=10000)
            page.get_by_text('Active Model: Tuned Linear Svm Combined').wait_for(timeout=10000)
            page.get_by_text('5159', exact=True).wait_for(timeout=5000)
            page.get_by_text('Batch SMS CSV Classifier').wait_for(timeout=5000)

            browser.close()
        print('[PASS] Playwright E2E verification completed successfully!')
    finally:
        for proc in (web_proc, api_proc):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == '__main__':
    run_e2e()
