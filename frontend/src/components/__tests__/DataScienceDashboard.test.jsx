import React from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi, beforeEach } from 'vitest';
import DataScienceDashboard from '../DataScienceDashboard';
import * as api from '../../services/api';

vi.mock('../../services/api', async () => {
  const actual = await vi.importActual('../../services/api');
  return {
    ...actual,
    fetchDatasetStatsApi: vi.fn(),
    fetchMlExperimentsApi: vi.fn(),
    fetchMlMetadataApi: vi.fn(),
  };
});

describe('DataScienceDashboard states and rendering', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders loading state initially', () => {
    api.fetchDatasetStatsApi.mockReturnValue(new Promise(() => {}));
    api.fetchMlExperimentsApi.mockReturnValue(new Promise(() => {}));
    api.fetchMlMetadataApi.mockReturnValue(new Promise(() => {}));

    render(<DataScienceDashboard />);
    expect(screen.getByText(/Loading UCI SMS Spam Collection/i)).toBeInTheDocument();
  });

  it('renders error state with retry button when API fails', async () => {
    api.fetchDatasetStatsApi.mockRejectedValue(new Error('Network offline'));
    api.fetchMlExperimentsApi.mockRejectedValue(new Error('Network offline'));
    api.fetchMlMetadataApi.mockRejectedValue(new Error('Network offline'));

    render(<DataScienceDashboard />);
    await waitFor(() => {
      expect(screen.getByText(/Data Science Metrics Unavailable/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Network offline/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Retry Connection/i })).toBeInTheDocument();
  });

  it('renders real dataset counts, statistical tests, and evaluation metrics when loaded', async () => {
    api.fetchDatasetStatsApi.mockResolvedValue({
      dataset_name: 'UCI SMS Spam Collection',
      audit: {
        raw_records: 5574,
        clean_records: 5159,
        duplicates_removed: 415,
        conflicting_records_removed: 0,
        empty_removed: 0,
        missing_values_detected: 0,
        ham_count: 4517,
        spam_count: 642,
        ham_percentage: 87.56,
        spam_percentage: 12.44,
        imbalance_ratio: 7.04,
        sha256: 'abc123',
      },
      split: {
        training_size: 4127,
        test_size: 1032,
        train_ham_count: 3613,
        train_spam_count: 514,
        test_ham_count: 904,
        test_spam_count: 128,
      },
      statistical_tests: {
        training_sample_size: 4127,
        message_length: {
          median_difference: 95.5,
          median_difference_95_ci: [93.0, 98.5],
          mann_whitney_u: 1616097,
          mann_whitney_p_value: 5.81e-163,
          rank_biserial_r: 0.7405,
          cohens_d: 1.2339,
          assumptions: 'Non-parametric test.',
        },
      },
      training_length_summary: { ham: { mean: 70.96, median: 53, std: 56.19 }, spam: { mean: 137.18, median: 148.5, std: 30.47 } },
      training_word_count_summary: { ham: { mean: 14.25, median: 11 }, spam: { mean: 23.62, median: 25 } },
      training_digit_summary: { ham: { mean: 0.31 }, spam: { mean: 15.38 } },
      training_feature_prevalence: { ham: { has_currency: 0.0058, has_url: 0.0025 }, spam: { has_currency: 0.3521, has_url: 0.1907 } },
      target_correlations: { digit_count: 0.832 },
      top_words: { ham: [{ word: 'ok', count: 211 }], spam: [{ word: 'free', count: 156 }] },
    });

    api.fetchMlExperimentsApi.mockResolvedValue({
      source_mode: 'live_backend',
      random_seed: 42,
      selected_model: 'tuned_linear_svm_combined',
      test_size: 1032,
      tfidf_vocabulary_size: 7019,
      test_roc_auc: 0.9976,
      test_average_precision: 0.9912,
      test_brier_score: 0.0066,
      cv: [{ model: 'linear_svm', f1: 0.9405, precision: 0.975, recall: 0.9085, accuracy: 0.9857 }],
      test: {
        accuracy: 0.9922,
        balanced_accuracy: 0.9688,
        precision: 1.0,
        recall: 0.9375,
        f1: 0.9677,
        confusion_matrix: [[904, 0], [8, 120]],
        false_positive_rate: 0.0,
        false_negative_rate: 0.0625,
      },
      baseline_test: { accuracy: 0.876, balanced_accuracy: 0.5, precision: 0, recall: 0, f1: 0 },
      inference_latency: { mean_ms: 15.2, median_ms: 14.1, p95_ms: 18.0, throughput_msgs_per_sec: 65, sample_count: 500 },
      runtime_environment: { python_version: '3.13.7', sklearn_version: '1.10.0', cpu_count: 12, platform: 'Windows' },
      analytical_findings: [{ title: 'Test Finding', detail: 'Real detail' }],
      limitations: ['Historical SMS dataset'],
    });

    api.fetchMlMetadataApi.mockResolvedValue({ model_available: true });

    render(<DataScienceDashboard />);
    await waitFor(() => {
      expect(screen.getByText(/Active Model: Tuned Linear Svm Combined/i)).toBeInTheDocument();
    });
    expect(screen.getByText('5159')).toBeInTheDocument();
    expect(screen.getByText('96.77%')).toBeInTheDocument();
    expect(screen.getByText(/Rank-biserial r = 0.7405/i)).toBeInTheDocument();
  });
});
