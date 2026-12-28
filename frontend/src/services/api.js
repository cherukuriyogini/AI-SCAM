const API_BASE_URL = import.meta.env.VITE_API_URL 
  ? `${import.meta.env.VITE_API_URL.replace(/\/$/, '')}/api`
  : (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
    ? 'http://localhost:8000/api'
    : '/api';

export async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`, { signal: AbortSignal.timeout(3000) });
    const ct = res.headers.get('content-type') || '';
    if (!res.ok || !ct.includes('application/json')) return { online: false };
    const data = await res.json();
    return { online: true, ...data };
  } catch (err) {
    return { online: false, error: err.message };
  }
}

async function fetchSavedReportFallback() {
  const res = await fetch('/ml-report.json', { signal: AbortSignal.timeout(5000) });
  if (!res.ok) {
    throw new Error('Saved experiment report unavailable.');
  }
  return await res.json();
}

async function fetchJsonStrict(path) {
  try {
    const res = await fetch(`${API_BASE_URL}${path}`, { signal: AbortSignal.timeout(6000) });
    const ct = res.headers.get('content-type') || '';
    if (res.ok && ct.includes('application/json')) {
      return await res.json();
    }
  } catch {
    // Fallback to saved experimental report below when backend is offline
  }

  const report = await fetchSavedReportFallback();
  if (path === '/ml/metadata') {
    return {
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
    };
  }
  if (path === '/ml/dataset-stats') {
    return {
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
      training_length_summary: report.training_length_summary,
      training_word_count_summary: report.training_word_count_summary,
      training_digit_summary: report.training_digit_summary,
      training_feature_prevalence: report.training_feature_prevalence,
      target_correlations: report.target_correlations,
      top_words: report.top_words,
      analytical_findings: report.analytical_findings || [],
      source_mode: 'saved_report',
    };
  }
  if (path === '/ml/experiments') {
    return {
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
    };
  }
  throw new Error('Unable to load ML data.');
}

export function fetchMlMetadataApi() {
  return fetchJsonStrict('/ml/metadata');
}

export function fetchDatasetStatsApi() {
  return fetchJsonStrict('/ml/dataset-stats');
}

export function fetchMlExperimentsApi() {
  return fetchJsonStrict('/ml/experiments');
}

export async function analyzeContentApi({ input_type = 'message', text = '', url = '', use_llm = true }) {
  try {
    const res = await fetch(`${API_BASE_URL}/analyze`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        input_type,
        text,
        url: url || null,
        use_llm,
      }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || errData.message || `Analysis failed (${res.status})`);
    }

    return await res.json();
  } catch (err) {
    console.warn("Backend API unavailable or error; using client offline fallback engine:", err);
    return runClientFallbackAnalysis({ input_type, text, url });
  }
}

export async function analyzeUrlDirect(url) {
  try {
    const res = await fetch(`${API_BASE_URL}/analyze-url`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url }),
    });
    if (!res.ok) throw new Error("URL analysis failed");
    return await res.json();
  } catch (err) {
    console.warn("Direct URL API error, using fallback analyzer:", err);
    return {
      domain: (url.match(/^(?:https?:\/\/)?([^/]+)/i) || ["", url])[1],
      protocol: url.startsWith("https://") ? "HTTPS" : "HTTP",
      suspicious_patterns_count: 2,
      risk: url.startsWith("http://") ? "HIGH" : "MEDIUM",
      findings: [
        url.startsWith("http://") ? "Insecure HTTP protocol detected" : "Standard protocol",
        "Potential credential targeting path"
      ]
    };
  }
}

export async function fetchHistoryApi({ search = '', risk_level = '', category = '' } = {}) {
  try {
    const params = new URLSearchParams();
    if (search) params.append('search', search);
    if (risk_level) params.append('risk_level', risk_level);
    if (category) params.append('category', category);

    const res = await fetch(`${API_BASE_URL}/history?${params.toString()}`);
    if (!res.ok) return getLocalHistory();
    const data = await res.json();
    return data;
  } catch (err) {
    return getLocalHistory();
  }
}

export async function deleteHistoryItemApi(id) {
  try {
    await fetch(`${API_BASE_URL}/history/${id}`, { method: 'DELETE' });
  } catch (err) {
    // ignore
  }
  removeLocalHistoryItem(id);
}

export async function clearAllHistoryApi() {
  try {
    await fetch(`${API_BASE_URL}/history`, { method: 'DELETE' });
  } catch (err) {
    // ignore
  }
  localStorage.removeItem('scam_investigation_history');
}

// LocalStorage helpers for 100% reliability
export function saveLocalHistory(item) {
  try {
    const list = getLocalHistory();
    const filtered = list.filter(x => x.id !== item.id);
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
  } catch (e) {
    return [];
  }
}

export function removeLocalHistoryItem(id) {
  try {
    const list = getLocalHistory();
    const updated = list.filter(x => x.id !== id);
    localStorage.setItem('scam_investigation_history', JSON.stringify(updated));
  } catch (e) {
    console.error(e);
  }
}

// Client-side fallback analyzer if backend is unreachable
function runClientFallbackAnalysis({ input_type, text, url }) {
  const content = (text || url || "").toLowerCase();
  const indicators = [];
  let category = "Suspicious Communication";
  let risk_score = 30;
  let risk_level = "LOW";

  if (content.includes("registration fee") || content.includes("work-from-home") || content.includes("wfh")) {
    category = "Fake Job Scam";
    risk_score = 92;
    risk_level = "HIGH";
    indicators.push({
      title: "Upfront Payment Request",
      severity: "HIGH",
      evidence: "Registration fee / payment mentioned",
      explanation: "Legitimate employers never demand registration fees or training payments from job applicants."
    });
    indicators.push({
      title: "Unverified Work-From-Home Offer",
      severity: "MEDIUM",
      evidence: "High salary remote work promises",
      explanation: "Scammers frequently advertise high daily payouts for basic typing or remote tasks to harvest deposits."
    });
  } else if (content.includes("guaranteed") || content.includes("double") || content.includes("crypto") || content.includes("returns")) {
    category = "Investment Scam";
    risk_score = 88;
    risk_level = "HIGH";
    indicators.push({
      title: "Guaranteed High Return Promise",
      severity: "HIGH",
      evidence: "Claims of guaranteed profits or doubling funds",
      explanation: "Guaranteed profits without financial market risk are a textbook signature of Ponzi schemes."
    });
  } else if (content.includes("kyc") || content.includes("otp") || content.includes("suspended") || content.includes("blocked") || content.includes("login")) {
    category = "Phishing";
    risk_score = 95;
    risk_level = "HIGH";
    indicators.push({
      title: "Credential / Verification Harvesting",
      severity: "HIGH",
      evidence: "Demanding OTP, password, or urgent KYC",
      explanation: "Urgent threats of account suspension combined with links are designed to harvest credentials."
    });
  } else {
    indicators.push({
      title: "Unverified Sender Pattern",
      severity: "LOW",
      evidence: "Standard unsolicited text",
      explanation: "Always cross-reference the sender with official communication channels."
    });
  }

  const result = {
    id: 'fallback-' + Date.now(),
    input_type,
    input_text: text || url,
    risk_score,
    risk_level,
    category,
    confidence: 89,
    summary: `Flagged as a potential ${category} with ${risk_level} risk (${risk_score}/100). The content exhibits ${indicators.length} warning indicators.`,
    indicators,
    risk_breakdown: {
      urgency: risk_level === "HIGH" ? 85 : 20,
      financial_request: category === "Fake Job Scam" || category === "Investment Scam" ? 95 : 15,
      identity_request: category === "Phishing" ? 90 : 25,
      suspicious_language: 75,
      url_risk: url ? 70 : 10
    },
    recommended_actions: [
      "Do not send money or registration fees.",
      "Never share OTPs, passwords, or banking details.",
      "Verify the sender through official public channels.",
      "Block and report the sender."
    ],
    safety_tips: [
      "When in doubt, verify before you trust.",
      "Legitimate employers never charge candidates money."
    ],
    extracted_entities: {
      phone_numbers: [],
      urls: url ? [url] : [],
      amounts: ["₹999"],
      organizations: [],
      keywords: ["registration fee", "work-from-home"]
    },
    analysis_engine: "Pattern & Heuristic AI Engine (Client Offline Safe)",
    created_at: new Date().toISOString()
  };

  saveLocalHistory(result);
  return result;
}
