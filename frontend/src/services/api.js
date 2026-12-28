import {
  analyzeUrlOffline,
  runOfflineHeuristicAnalysis,
} from '../utils/offlineAnalyzer';

function resolveApiBaseUrl() {
  const configured = import.meta.env.VITE_API_URL;
  if (configured && String(configured).trim()) {
    const cleaned = String(configured).trim().replace(/\/+$/, '').replace(/\/api$/, '');
    return `${cleaned}/api`;
  }
  if (typeof window !== 'undefined') {
    const host = window.location.hostname;
    if (host === 'localhost' || host === '127.0.0.1') {
      return 'http://localhost:8000/api';
    }
  }
  return '/api';
}

export const API_BASE_URL = resolveApiBaseUrl();

export function getSessionId() {
  if (typeof window === 'undefined' || !window.localStorage) {
    return 'local-session-default';
  }
  const key = 'ai_scam_session_id';
  let id = window.localStorage.getItem(key);
  if (!id || !/^[A-Za-z0-9_-]{8,128}$/.test(id)) {
    id =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `sess-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    window.localStorage.setItem(key, id);
  }
  return id;
}

function sessionHeaders(extra = {}) {
  return {
    'X-Session-ID': getSessionId(),
    ...extra,
  };
}

export async function checkBackendHealth({ retries = 1 } = {}) {
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const res = await fetch(`${API_BASE_URL}/health`, {
        signal: AbortSignal.timeout(attempt === 0 ? 15000 : 25000),
      });
      const ct = res.headers.get('content-type') || '';
      if (!res.ok || !ct.includes('application/json')) {
        return { online: false, waking: false };
      }
      const data = await res.json();
      return { online: true, waking: false, ...data };
    } catch (err) {
      if (attempt < retries && import.meta.env.VITE_API_URL) {
        continue;
      }
      return { online: false, waking: false, error: err.message };
    }
  }
  return { online: false, waking: false };
}

async function fetchSavedReportFallback() {
  const res = await fetch('/ml-report.json', { signal: AbortSignal.timeout(5000) });
  if (!res.ok) {
    throw new Error('Saved experiment report unavailable.');
  }
  return await res.json();
}

async function fetchJsonWithFallback(path, fallbackBuilder) {
  try {
    const res = await fetch(`${API_BASE_URL}${path}`, {
      signal: AbortSignal.timeout(25000),
    });
    const ct = res.headers.get('content-type') || '';
    if (res.ok && ct.includes('application/json')) {
      const payload = await res.json();
      return { ...payload, source_mode: 'live_backend' };
    }
  } catch {
    // Fall back to saved experimental JSON only for read-only Data Science telemetry
  }
  const report = await fetchSavedReportFallback();
  return fallbackBuilder(report);
}

export function fetchMlMetadataApi() {
  return fetchJsonWithFallback('/ml/metadata', (report) => ({
    model_available: false,
    selected_model: report.selected_model,
    selection_criterion: report.selection,
    inference_latency: report.inference_latency,
    runtime_environment: report.runtime_environment,
    clean_records: report.audit?.clean_records,
    training_size: report.training_size,
    test_size: report.test_size,
    tfidf_vocabulary_size: report.tfidf_vocabulary_size,
    source_mode: 'saved_report',
  }));
}

export function fetchDatasetStatsApi() {
  return fetchJsonWithFallback('/ml/dataset-stats', (report) => ({
    source: report.source,
    dataset_name: 'UCI SMS Spam Collection (Almeida & Hidalgo, 2011)',
    random_seed: report.random_seed,
    audit: report.audit,
    split: {
      strategy: '80:20 Stratified Train-Test Split',
      training_size: report.training_size,
      test_size: report.test_size,
      train_ham_count: report.train_ham_count,
      train_spam_count: report.train_spam_count,
      test_ham_count: report.test_ham_count,
      test_spam_count: report.test_spam_count,
    },
    statistical_tests: report.statistical_tests,
    training_length_summary: report.training_length_summary,
    training_word_count_summary: report.training_word_count_summary,
    training_digit_summary: report.training_digit_summary,
    training_feature_prevalence: report.training_feature_prevalence,
    target_correlations: report.target_correlations,
    top_words: report.top_words,
    analytical_findings: report.analytical_findings || [],
    source_mode: 'saved_report',
  }));
}

export function fetchMlExperimentsApi() {
  return fetchJsonWithFallback('/ml/experiments', (report) => ({
    model_available: false,
    source: report.source,
    random_seed: report.random_seed,
    selected_model: report.selected_model,
    selection: report.selection,
    tfidf_vocabulary_size: report.tfidf_vocabulary_size,
    training_size: report.training_size,
    test_size: report.test_size,
    test_spam_count: report.test_spam_count,
    test_ham_count: report.test_ham_count,
    cv: report.cv || [],
    test: report.test,
    test_average_precision: report.test_average_precision,
    baseline_test: report.baseline_test,
    upgraded_experiment: report.upgraded_experiment,
    evaluation_curves: report.evaluation_curves,
    error_analysis: report.error_analysis,
    global_feature_importance: report.global_feature_importance,
    explainability_limitations: report.explainability_limitations,
    inference_latency: report.inference_latency,
    runtime_environment: report.runtime_environment,
    analytical_findings: report.analytical_findings || [],
    limitations: [
      'Historical English SMS dataset (2011) may not reflect modern WhatsApp, UPI, or multilingual scam phrasing.',
      'Near-duplicate messages with minor token edits may still share lexical patterns across splits.',
      'Predicted probabilities are model-calibrated estimates for SMS spam, not proof of financial fraud or safety.',
      'Designed strictly as a supplementary signal alongside AI-SCAM heuristic, URL sandbox, and LLM engines.',
    ],
    source_mode: 'saved_report',
  }));
}

export async function batchPredictCsvApi(file, textColumn = '') {
  const formData = new FormData();
  formData.append('file', file);
  const query = textColumn ? `?text_column=${encodeURIComponent(textColumn)}` : '';
  const res = await fetch(`${API_BASE_URL}/ml/batch-predict${query}`, {
    method: 'POST',
    body: formData,
    signal: AbortSignal.timeout(45000),
  });
  const ct = res.headers.get('content-type') || '';
  if (!ct.includes('application/json')) {
    throw new Error('Live ML backend is required for CSV batch prediction.');
  }
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || data.message || `Batch prediction failed (${res.status})`);
  }
  return data;
}

export async function analyzeContentApi({ input_type = 'message', text = '', url = '', use_llm = true }) {
  try {
    const res = await fetch(`${API_BASE_URL}/analyze`, {
      method: 'POST',
      headers: sessionHeaders({ 'Content-Type': 'application/json' }),
      signal: AbortSignal.timeout(45000),
      body: JSON.stringify({
        input_type,
        text,
        url: url || null,
        use_llm,
      }),
    });

    const ct = res.headers.get('content-type') || '';
    if (!ct.includes('application/json')) {
      throw new Error('Backend API did not return JSON.');
    }

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || errData.message || `Analysis failed (${res.status})`);
    }

    return await res.json();
  } catch (err) {
    console.warn('Backend API unavailable; using input-derived client offline fallback:', err);
    const result = runOfflineHeuristicAnalysis({ input_type, text, url });
    saveLocalHistory(result);
    return result;
  }
}

export async function analyzeUrlDirect(url) {
  try {
    const res = await fetch(`${API_BASE_URL}/analyze-url`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: AbortSignal.timeout(25000),
      body: JSON.stringify({ url }),
    });
    const ct = res.headers.get('content-type') || '';
    if (!res.ok || !ct.includes('application/json')) {
      throw new Error('URL analysis failed');
    }
    return await res.json();
  } catch (err) {
    console.warn('Direct URL API error, using deterministic offline URL analyzer:', err);
    return analyzeUrlOffline(url);
  }
}

export async function fetchHistoryApi({ search = '', risk_level = '', category = '' } = {}) {
  try {
    const params = new URLSearchParams();
    if (search) params.append('search', search);
    if (risk_level) params.append('risk_level', risk_level);
    if (category) params.append('category', category);

    const res = await fetch(`${API_BASE_URL}/history?${params.toString()}`, {
      headers: sessionHeaders(),
      signal: AbortSignal.timeout(20000),
    });
    const ct = res.headers.get('content-type') || '';
    if (!res.ok || !ct.includes('application/json')) return getLocalHistory();
    return await res.json();
  } catch {
    return getLocalHistory();
  }
}

export async function deleteHistoryItemApi(id) {
  try {
    await fetch(`${API_BASE_URL}/history/${id}`, {
      method: 'DELETE',
      headers: sessionHeaders(),
    });
  } catch {
    // ignore network failure and clean local copy
  }
  removeLocalHistoryItem(id);
}

export async function clearAllHistoryApi() {
  try {
    await fetch(`${API_BASE_URL}/history`, {
      method: 'DELETE',
      headers: sessionHeaders(),
    });
  } catch {
    // ignore network failure and clean local copy
  }
  localStorage.removeItem('scam_investigation_history');
}

export function saveLocalHistory(item) {
  try {
    const list = getLocalHistory();
    const filtered = list.filter((x) => x.id !== item.id);
    filtered.unshift(item);
    localStorage.setItem('scam_investigation_history', JSON.stringify(filtered.slice(0, 50)));
  } catch (e) {
    console.error(e);
  }
}

export function getLocalHistory() {
  try {
    const saved = localStorage.getItem('scam_investigation_history');
    return saved ? JSON.parse(saved) : [];
  } catch {
    return [];
  }
}

export function removeLocalHistoryItem(id) {
  try {
    const list = getLocalHistory();
    const updated = list.filter((x) => x.id !== id);
    localStorage.setItem('scam_investigation_history', JSON.stringify(updated));
  } catch (e) {
    console.error(e);
  }
}
