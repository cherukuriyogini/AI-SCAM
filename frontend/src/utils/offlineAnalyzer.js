/**
 * Deterministic client-side offline heuristic analyzer.
 * Strictly derives all entities, keywords, indicators, and scores from the
 * submitted text or URL. Never fabricates values or ML probabilities.
 */

const PHONE_REGEX = /(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}\b/g;
const URL_REGEX = /https?:\/\/[^\s<>"]+|www\.[^\s<>"]+|[a-zA-Z0-9.-]+\.(?:com|org|net|xyz|top|in|co|io|app|live|tk|ga|cf|ml)\b[^\s<>"]*/gi;
const AMOUNT_REGEX = /(?:[₹$€£]|Rs\.?|INR|USD|EUR)\s?[\d,]+(?:\.\d{1,2})?|\b[\d,]+(?:\.\d{1,2})?\s?(?:rupees|inr|dollars|usdt|bucks)\b/gi;

const KNOWN_ORGS = [
  'State Bank of India', 'SBI', 'HDFC Bank', 'HDFC', 'ICICI Bank', 'ICICI', 'Axis Bank',
  'Paytm', 'PhonePe', 'Google Pay', 'GPay', 'PayPal', 'Amazon', 'Netflix', 'WhatsApp',
  'Telegram', 'FedEx', 'DHL', 'India Post', 'Income Tax Department', 'CBI', 'Mumbai Police',
  'Delhi Police', 'Reserve Bank of India', 'RBI', 'KBC', 'Microsoft Support', 'Apple Support',
  'TRAI', 'Airtel', 'Jio', 'AnyDesk', 'TeamViewer',
];

const SUSPICIOUS_TLDS = new Set([
  'xyz', 'top', 'work', 'click', 'buzz', 'cam', 'fit', 'live', 'rest', 'tk', 'ml', 'ga',
  'cf', 'gq', 'icu', 'monster', 'fun', 'uno', 'link', 'party', 'website', 'space', 'online',
]);

const SUSPICIOUS_PATH_KEYWORDS = [
  'login', 'signin', 'sign-in', 'log-in', 'verify', 'verification', 'kyc', 'pan', 'aadhaar',
  'secure', 'banking', 'update', 'confirm', 'claim', 'reward', 'bonus', 'free', 'gift',
  'winner', 'lottery', 'crypto', 'telegram', 'whatsapp', 'payment', 'pay', 'checkout', 'apk',
];

const HIGH_PROFILE_BRANDS = [
  'sbi', 'hdfc', 'icici', 'axis', 'paytm', 'phonepe', 'gpay', 'google', 'apple', 'paypal',
  'amazon', 'netflix', 'whatsapp', 'telegram', 'facebook', 'instagram', 'microsoft', 'binance',
];

const SHORTENER_DOMAINS = new Set([
  'bit.ly', 'tinyurl.com', 'is.gd', 't.co', 'cutt.ly', 'rb.gy', 'ow.ly', 'v.gd', 'shorturl.at',
]);

const HEURISTIC_RULES = [
  {
    pattern: /\b(registration fee|joining fee|training fee|processing fee|security deposit|refundable fee)\b/i,
    category: 'Fake Job Scam',
    title: 'Upfront Payment for Employment',
    severity: 'HIGH',
    explanation: 'Legitimate employers never demand registration fees, training charges, or security deposits from job applicants.',
    vector: 'financial',
  },
  {
    pattern: /\b(work[\s-]from[\s-]home|part[\s-]time job|remote job|data entry|typing work|online job)\b/i,
    category: 'Fake Job Scam',
    title: 'Unverified Remote Job / WFH Offer',
    severity: 'MEDIUM',
    explanation: 'Common lure for task fraud and remote job deposit scams.',
    vector: 'financial',
  },
  {
    pattern: /\b(guaranteed returns?|guaranteed profit|double your money|100% risk free|daily profit)\b/i,
    category: 'Investment Scam',
    title: 'Guaranteed High Return Promise',
    severity: 'HIGH',
    explanation: 'No legitimate financial investment can guarantee risk-free profits or doubled returns.',
    vector: 'financial',
  },
  {
    pattern: /\b(enter your (?:otp|password|pin|cvv)|share (?:the )?otp|account (?:suspended|blocked|locked|deactivated)|kyc (?:expired|suspended|pending|update))\b/i,
    category: 'Phishing',
    title: 'Credential / KYC Harvesting Coercion',
    severity: 'HIGH',
    explanation: 'Urgent threats of account suspension or requests for OTPs/PINs are hallmark phishing tactics.',
    vector: 'identity',
  },
  {
    pattern: /\b(immediately|urgent|within (?:24|12|2|1) hours?|today only|expires today|act now|last chance)\b/i,
    category: 'Social Engineering',
    title: 'Manufactured Urgency',
    severity: 'MEDIUM',
    explanation: 'Time pressure is used to prevent recipients from verifying claims independently.',
    vector: 'urgency',
  },
  {
    pattern: /\b(congratulations|you have won|lottery winner|lucky draw|selected winner|cash prize)\b/i,
    category: 'Lottery/Prize Scam',
    title: 'Unsolicited Prize / Lottery Claim',
    severity: 'HIGH',
    explanation: 'Unsolicited prize or lottery notifications are classic advance-fee fraud vectors.',
    vector: 'financial',
  },
  {
    pattern: /\b(send your (?:aadhaar|pan|bank details|card details|identity proof)|anydesk|teamviewer|install (?:this )?apk)\b/i,
    category: 'Phishing',
    title: 'Sensitive Identity or Remote Access Request',
    severity: 'HIGH',
    explanation: 'Sharing ID documents, remote screen access, or external APKs enables account takeover.',
    vector: 'identity',
  },
];

export function extractInputEntities(text = '', directUrl = '') {
  const source = String(text || '');
  const phones = new Set();
  for (const match of source.matchAll(PHONE_REGEX)) {
    const cleaned = match[0].trim();
    const digits = cleaned.replace(/\D/g, '');
    if (digits.length >= 10) {
      phones.add(cleaned);
    }
  }

  const urls = new Set();
  for (const match of source.matchAll(URL_REGEX)) {
    urls.add(match[0].trim().replace(/[.,;:)]+$/, ''));
  }
  if (directUrl && String(directUrl).trim()) {
    urls.add(String(directUrl).trim());
  }

  const amounts = new Set();
  for (const match of source.matchAll(AMOUNT_REGEX)) {
    amounts.add(match[0].trim());
  }

  const lower = source.toLowerCase();
  const organizations = [];
  for (const org of KNOWN_ORGS) {
    const escaped = org.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    if (new RegExp(`\\b${escaped}\\b`, 'i').test(lower)) {
      organizations.push(org);
    }
  }

  return {
    phone_numbers: Array.from(phones).sort(),
    urls: Array.from(urls).sort(),
    amounts: Array.from(amounts).sort(),
    organizations: organizations.sort(),
    keywords: [],
  };
}

export function analyzeUrlOffline(rawUrl = '') {
  const trimmed = String(rawUrl || '').trim();
  if (!trimmed) {
    return {
      domain: '',
      protocol: 'UNKNOWN',
      suspicious_patterns_count: 0,
      risk: 'LOW',
      risk_score: 0,
      findings: ['No URL provided.'],
    };
  }

  const normalized = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;
  let parsed;
  try {
    parsed = new URL(normalized);
  } catch {
    return {
      domain: trimmed,
      protocol: 'UNKNOWN',
      suspicious_patterns_count: 1,
      risk: 'HIGH',
      risk_score: 75,
      findings: ['Malformed or unparseable URL structure.'],
    };
  }

  const domain = (parsed.hostname || '').toLowerCase();
  const protocol = parsed.protocol.replace(':', '').toUpperCase();
  const path = (parsed.pathname || '').toLowerCase();
  const query = (parsed.search || '').toLowerCase();

  const findings = [];
  let score = 0;

  if (protocol === 'HTTP') {
    findings.push('Insecure Protocol: URL uses unencrypted HTTP instead of HTTPS.');
    score += 25;
  }

  if (/^(\d{1,3}\.){3}\d{1,3}$/.test(domain)) {
    findings.push('Direct IP Host: Uses a numeric IP address instead of a domain name.');
    score += 45;
  }

  for (const shortener of SHORTENER_DOMAINS) {
    if (domain === shortener || domain.endsWith(`.${shortener}`)) {
      findings.push(`URL Shortener (${shortener}): Masks the real destination server.`);
      score += 25;
      break;
    }
  }

  if (domain.includes('xn--')) {
    findings.push('Punycode Detected: Internationalized domain may mimic a legitimate brand.');
    score += 40;
  }

  const parts = domain.split('.');
  const tld = parts.length > 1 ? parts[parts.length - 1] : '';
  if (SUSPICIOUS_TLDS.has(tld)) {
    findings.push(`High-Risk TLD (.${tld}): Elevated abuse rate in spam/phishing campaigns.`);
    score += 20;
  }

  if (parts.length >= 4) {
    findings.push(`Excessive Subdomains (${parts.length} parts): Common brand-spoofing structure.`);
    score += 25;
  }

  const matchedBrands = [];
  for (const brand of HIGH_PROFILE_BRANDS) {
    if (domain.includes(brand)) {
      const legit = [`${brand}.com`, `${brand}.co.in`, `${brand}.in`, `${brand}.org`, `${brand}.net`];
      const isOfficial = legit.some((od) => domain === od || domain.endsWith(`.${od}`));
      if (!isOfficial) {
        matchedBrands.push(brand);
      }
    }
  }
  if (matchedBrands.length > 0) {
    findings.push(`Brand Impersonation: Mentions (${matchedBrands.join(', ')}) outside official domains.`);
    score += 40;
  }

  const foundPathKws = SUSPICIOUS_PATH_KEYWORDS.filter((kw) => path.includes(kw) || query.includes(kw));
  if (foundPathKws.length > 0) {
    findings.push(`Sensitive Path Keywords: Contains (${foundPathKws.slice(0, 5).join(', ')}).`);
    score += 20;
  }

  if (trimmed.includes('@')) {
    findings.push("Credential separator '@' present in URL.");
    score += 40;
  }

  if ((domain.match(/-/g) || []).length >= 2) {
    findings.push(`Multiple Hyphens in Domain (${domain}).`);
    score += 15;
  }

  if (path.endsWith('.apk')) {
    findings.push('Direct Android APK Download detected.');
    score += 50;
  }

  const finalScore = Math.min(100, Math.max(0, score));
  let risk = 'SAFE';
  if (finalScore >= 60) risk = 'HIGH';
  else if (finalScore >= 25) risk = 'MEDIUM';
  else if (finalScore > 0) risk = 'LOW';

  const suspiciousCount = findings.length;
  if (suspiciousCount === 0) {
    findings.push('Standard HTTPS protocol and conventional domain structure detected.');
  }

  return {
    domain,
    protocol,
    suspicious_patterns_count: suspiciousCount,
    risk,
    risk_score: finalScore,
    findings,
  };
}

export function runOfflineHeuristicAnalysis({ input_type = 'message', text = '', url = '' }) {
  const cleanText = String(text || '').trim();
  const cleanUrl = String(url || '').trim();
  const entities = extractInputEntities(cleanText, cleanUrl);

  const indicators = [];
  const matchedKeywords = new Set();
  const categoryScores = {};

  let urgency = 0;
  let financial = 0;
  let identity = 0;
  let suspiciousLanguage = 0;

  for (const rule of HEURISTIC_RULES) {
    const match = cleanText.match(rule.pattern);
    if (match) {
      const exactQuote = match[0];
      matchedKeywords.add(exactQuote.toLowerCase());
      categoryScores[rule.category] = (categoryScores[rule.category] || 0) + (rule.severity === 'HIGH' ? 35 : 20);
      indicators.push({
        title: rule.title,
        severity: rule.severity,
        evidence: `"${exactQuote}"`,
        explanation: rule.explanation,
      });
      if (rule.vector === 'urgency') urgency = Math.max(urgency, 80);
      if (rule.vector === 'financial') financial = Math.max(financial, rule.severity === 'HIGH' ? 90 : 55);
      if (rule.vector === 'identity') identity = Math.max(identity, 90);
    }
  }

  entities.keywords = Array.from(matchedKeywords).sort();

  let urlSecurity = null;
  let urlRiskScore = 0;
  if (entities.urls.length > 0) {
    urlSecurity = analyzeUrlOffline(entities.urls[0]);
    urlRiskScore = urlSecurity.risk_score;
    if (urlSecurity.risk === 'HIGH' || urlSecurity.risk === 'MEDIUM') {
      categoryScores.Phishing = (categoryScores.Phishing || 0) + 20;
      indicators.push({
        title: `Suspicious URL Detected: ${urlSecurity.domain}`,
        severity: urlSecurity.risk,
        evidence: `"${entities.urls[0]}"`,
        explanation: urlSecurity.findings.slice(0, 2).join(' ; '),
      });
    }
  }

  let risk_score = 5;
  let risk_level = 'SAFE';
  let category = 'Legitimate Content';
  let confidence = 60;
  let summary =
    'No recognized heuristic scam trigger patterns or suspicious URL signatures were detected in this input (offline mode; ML backend unavailable).';

  if (indicators.length > 0) {
    const sortedCats = Object.entries(categoryScores).sort((a, b) => b[1] - a[1]);
    category = sortedCats[0]?.[0] || 'Suspicious Communication';
    const highCount = indicators.filter((i) => i.severity === 'HIGH').length;
    const medCount = indicators.filter((i) => i.severity === 'MEDIUM').length;
    const computed = highCount * 28 + medCount * 14 + Math.round(urlRiskScore * 0.25);
    risk_score = Math.min(98, Math.max(highCount > 0 ? 45 : 25, computed));
    risk_level = risk_score >= 65 ? 'HIGH' : risk_score >= 35 ? 'MEDIUM' : 'LOW';
    suspiciousLanguage = Math.min(95, 35 + indicators.length * 20);
    confidence = Math.min(90, 55 + indicators.length * 10);
    summary = `Flagged by client offline rules as potential ${category} with ${risk_level} risk (${risk_score}/100) based on ${indicators.length} matched indicator(s).`;
  }

  return {
    id: `offline-${Date.now()}`,
    input_type,
    input_text: cleanText || cleanUrl,
    risk_score,
    risk_level,
    category,
    confidence,
    summary,
    indicators,
    risk_breakdown: {
      urgency,
      financial_request: financial,
      identity_request: identity,
      suspicious_language: suspiciousLanguage,
      url_risk: urlRiskScore,
    },
    recommended_actions: [
      'Do not send money, advance deposits, or registration fees.',
      'Never share OTPs, UPI PINs, passwords, or banking credentials.',
      'Independently verify senders via official websites or phone numbers.',
      'Block and report suspicious senders.',
    ],
    safety_tips: [
      'When in doubt, verify before you trust.',
      'Heuristic offline results do not include server-side ML or LLM analysis.',
    ],
    extracted_entities: entities,
    url_security: urlSecurity,
    sms_prediction: null,
    analysis_engine: 'Heuristic Offline Fallback (No ML Model)',
    created_at: new Date().toISOString(),
  };
}
