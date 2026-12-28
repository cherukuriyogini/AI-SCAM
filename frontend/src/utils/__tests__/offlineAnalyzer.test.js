import { describe, expect, it } from 'vitest';
import {
  analyzeUrlOffline,
  extractInputEntities,
  runOfflineHeuristicAnalysis,
} from '../offlineAnalyzer';

describe('offlineAnalyzer (zero fabricated evidence)', () => {
  it('returns empty entities and SAFE risk for benign message without fabricating ₹999 or keywords', () => {
    const res = runOfflineHeuristicAnalysis({
      input_type: 'message',
      text: 'Hi Mom, I will be home around 7 PM for dinner.',
      url: '',
    });

    expect(res.risk_level).toBe('SAFE');
    expect(res.sms_prediction).toBeNull();
    expect(res.extracted_entities.amounts).toEqual([]);
    expect(res.extracted_entities.keywords).toEqual([]);
    expect(res.extracted_entities.urls).toEqual([]);
    expect(res.extracted_entities.phone_numbers).toEqual([]);
    expect(res.analysis_engine).toContain('Offline');
  });

  it('extracts only entities genuinely present in the submitted message', () => {
    const res = runOfflineHeuristicAnalysis({
      input_type: 'message',
      text: 'Pay ₹500 registration fee immediately to http://sbi-verify.xyz/login or call +91 9876543210.',
      url: '',
    });

    expect(res.risk_level).toBe('HIGH');
    expect(res.extracted_entities.amounts).toEqual(['₹500']);
    expect(res.extracted_entities.amounts).not.toContain('₹999');
    expect(res.extracted_entities.urls).toEqual(['http://sbi-verify.xyz/login']);
    expect(res.extracted_entities.phone_numbers.length).toBe(1);
    expect(res.extracted_entities.keywords).toContain('registration fee');
    expect(res.extracted_entities.keywords).not.toContain('work-from-home');
  });

  it('evaluates clean HTTPS URLs as SAFE and insecure brand-spoofed URLs as HIGH', () => {
    const safeUrl = analyzeUrlOffline('https://example.com/docs');
    expect(safeUrl.risk).toBe('SAFE');
    expect(safeUrl.suspicious_patterns_count).toBe(0);

    const badUrl = analyzeUrlOffline('http://sbi-netbanking-verify.xyz/login');
    expect(badUrl.risk).toBe('HIGH');
    expect(badUrl.suspicious_patterns_count).toBeGreaterThanOrEqual(3);
  });

  it('extractInputEntities returns empty arrays on blank input', () => {
    expect(extractInputEntities('', '')).toEqual({
      phone_numbers: [],
      urls: [],
      amounts: [],
      organizations: [],
      keywords: [],
    });
  });
});
