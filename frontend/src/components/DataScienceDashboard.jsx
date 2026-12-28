import React, { useState, useEffect, useCallback } from 'react';
import {
  BarChart3,
  Database,
  AlertTriangle,
  RefreshCw,
  CheckCircle2,
  Clock,
  Sparkles,
  Scale,
  Info,
  Sigma,
  FlaskConical,
  TrendingUp,
} from 'lucide-react';
import {
  fetchDatasetStatsApi,
  fetchMlExperimentsApi,
  fetchMlMetadataApi,
} from '../services/api';
import BatchPredictorCard from './BatchPredictorCard';

function formatModelName(name = '') {
  return name
    .replaceAll('_', ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function pct(val) {
  if (typeof val !== 'number' || Number.isNaN(val)) return '—';
  return `${(val * 100).toFixed(2)}%`;
}

function CurvePlot({ title, subtitle, xLabel, yLabel, xVals = [], yVals = [], color = '#6366f1', diagonal = false }) {
  const width = 260;
  const height = 170;
  const pad = 24;
  const plotW = width - pad * 2;
  const plotH = height - pad * 2;

  const points = xVals
    .map((x, i) => {
      const y = yVals[i] ?? 0;
      const px = pad + Math.min(1, Math.max(0, x)) * plotW;
      const py = pad + (1 - Math.min(1, Math.max(0, y))) * plotH;
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-2">
      <div>
        <h4 className="text-xs font-bold text-white">{title}</h4>
        <p className="text-[11px] text-slate-400">{subtitle}</p>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-40">
        <rect x={pad} y={pad} width={plotW} height={plotH} fill="#090f1d" stroke="#1e293b" />
        {diagonal && (
          <line
            x1={pad}
            y1={pad + plotH}
            x2={pad + plotW}
            y2={pad}
            stroke="#475569"
            strokeDasharray="4 4"
            strokeWidth="1"
          />
        )}
        {points && (
          <polyline
            fill="none"
            stroke={color}
            strokeWidth="2.2"
            points={points}
          />
        )}
        <text x={width / 2} y={height - 5} textAnchor="middle" fill="#94a3b8" fontSize="9">
          {xLabel}
        </text>
        <text x={8} y={height / 2} textAnchor="middle" fill="#94a3b8" fontSize="9" transform={`rotate(-90 8 ${height / 2})`}>
          {yLabel}
        </text>
      </svg>
    </div>
  );
}

export default function DataScienceDashboard() {
  const [datasetStats, setDatasetStats] = useState(null);
  const [experiments, setExperiments] = useState(null);
  const [metadata, setMetadata] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedCvMetric, setSelectedCvMetric] = useState('f1');

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [statsRes, expRes, metaRes] = await Promise.all([
        fetchDatasetStatsApi(),
        fetchMlExperimentsApi(),
        fetchMlMetadataApi(),
      ]);
      setDatasetStats(statsRes);
      setExperiments(expRes);
      setMetadata(metaRes);
    } catch (err) {
      setError(
        err.message ||
          'Unable to load Data Science metrics from the backend API.'
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) {
    return (
      <div className="max-w-7xl mx-auto px-4 py-16 flex flex-col items-center justify-center space-y-4 text-slate-300">
        <div className="w-12 h-12 rounded-2xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center">
          <RefreshCw className="w-6 h-6 text-indigo-400 animate-spin" />
        </div>
        <p className="text-sm font-medium">
          Loading UCI SMS Spam Collection Data Science & ML results...
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-3xl mx-auto px-4 py-16">
        <div className="rounded-3xl bg-slate-900/90 border border-rose-500/30 p-8 text-center space-y-4">
          <AlertTriangle className="w-10 h-10 text-rose-400 mx-auto" />
          <h2 className="text-xl font-bold text-white">
            Data Science Metrics Unavailable
          </h2>
          <p className="text-sm text-slate-400 leading-relaxed">{error}</p>
          <button
            onClick={loadData}
            className="inline-flex items-center space-x-2 px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 text-white text-sm font-semibold transition-colors"
          >
            <RefreshCw className="w-4 h-4" />
            <span>Retry Connection</span>
          </button>
        </div>
      </div>
    );
  }

  if (!datasetStats || !experiments) {
    return (
      <div className="max-w-3xl mx-auto px-4 py-16 text-center text-slate-400">
        No experimental metrics found. Run the training pipeline to populate
        this dashboard.
      </div>
    );
  }

  const audit = datasetStats.audit || {};
  const split = datasetStats.split || {};
  const statTests = datasetStats.statistical_tests || {};
  const lengthSummary = datasetStats.training_length_summary || {};
  const wordSummary = datasetStats.training_word_count_summary || {};
  const digitSummary = datasetStats.training_digit_summary || {};
  const featurePrev = datasetStats.training_feature_prevalence || {};
  const correlations = datasetStats.target_correlations || {};
  const topWords = datasetStats.top_words || { ham: [], spam: [] };

  const findings = experiments.analytical_findings || [];
  const cvList = experiments.cv || [];
  const upgraded = experiments.upgraded_experiment || {};
  const originalExp = experiments.original_experiment || {};
  const testMetrics = experiments.test || {};
  const baselineMetrics = experiments.baseline_test || {};
  const curves = experiments.evaluation_curves || {};
  const errorAnalysis = experiments.error_analysis || {};
  const globalFeatImp = experiments.global_feature_importance || {};
  const cm = testMetrics.confusion_matrix || [
    [0, 0],
    [0, 0],
  ];
  const latency = experiments.inference_latency || {};
  const runtimeEnv = experiments.runtime_environment || {};

  const maxHamWordCount = Math.max(1, ...(topWords.ham || []).map((w) => w.count || 0));
  const maxSpamWordCount = Math.max(1, ...(topWords.spam || []).map((w) => w.count || 0));

  const hamLen = lengthSummary.ham || {};
  const spamLen = lengthSummary.spam || {};
  const maxMeanLen = Math.max(1, hamLen.mean || 0, spamLen.mean || 0);
  const hamWords = wordSummary.ham || {};
  const spamWords = wordSummary.spam || {};
  const maxMeanWords = Math.max(1, hamWords.mean || 0, spamWords.mean || 0);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-8 space-y-8 animate-fadeIn">
      {/* Header Banner */}
      <div className="rounded-3xl bg-slate-900/90 border border-slate-800 p-6 sm:p-8 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
        <div className="space-y-2 max-w-3xl">
          <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/30 text-indigo-300 text-xs font-semibold uppercase tracking-wider">
            <BarChart3 className="w-3.5 h-3.5" />
            <span>Reproducible Data Science & ML Telemetry</span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
            SMS Spam Classification — Statistical EDA, Ablations & Evaluation
          </h1>
          <p className="text-sm text-slate-400 leading-relaxed">
            Loaded from{' '}
            <span className="text-slate-200 font-medium">
              {experiments.source_mode === 'live_backend'
                ? 'live FastAPI backend telemetry'
                : 'saved UCI experimental report'}
            </span>{' '}
            on the{' '}
            <span className="text-slate-200 font-medium">
              {datasetStats.dataset_name}
            </span>{' '}
            (80:20 stratified split, seed {experiments.random_seed}, 5-fold stratified CV).
          </p>
        </div>

        <div className="flex flex-col sm:flex-row lg:flex-col items-start sm:items-center lg:items-end gap-2 shrink-0">
          <div
            className={`px-3.5 py-1.5 rounded-full text-xs font-semibold border flex items-center space-x-2 ${
              metadata?.model_available
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                : 'bg-amber-500/10 border-amber-500/30 text-amber-300'
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                metadata?.model_available ? 'bg-emerald-400' : 'bg-amber-400'
              }`}
            />
            <span>
              {metadata?.model_available
                ? `Active Model: ${formatModelName(experiments.selected_model)}`
                : 'Serving Saved Report (Artifact Offline)'}
            </span>
          </div>
          <button
            onClick={loadData}
            className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-300 transition-colors"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Refresh Telemetry</span>
          </button>
        </div>
      </div>

      {/* Batch Prediction Interface */}
      <BatchPredictorCard modelAvailable={Boolean(metadata?.model_available)} />

      {/* Section 1: Dataset Cleaning Audit & Split KPIs */}
      <section className="space-y-4">
        <div className="flex items-center space-x-2 text-blue-400 text-xs font-semibold uppercase tracking-wider">
          <Database className="w-4 h-4" />
          <span>1. Dataset Cleaning & Stratified Split Audit</span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
          {[
            { label: 'Raw Records', value: audit.raw_records ?? '—', sub: 'UCI SMSSpamCollection' },
            { label: 'Cleaned Records', value: audit.clean_records ?? '—', sub: 'After deduplication', highlight: true },
            { label: 'Duplicates Removed', value: audit.duplicates_removed ?? 0, sub: 'Case/space normalized' },
            { label: 'Conflicts / Empty', value: (audit.conflicting_records_removed || 0) + (audit.empty_removed || 0), sub: `${audit.missing_values_detected || 0} nulls detected` },
            { label: 'Training Set (80%)', value: split.training_size ?? '—', sub: `${split.train_spam_count ?? 0} spam / ${split.train_ham_count ?? 0} ham` },
            { label: 'Holdout Test (20%)', value: split.test_size ?? '—', sub: `${split.test_spam_count ?? 0} spam / ${split.test_ham_count ?? 0} ham` },
          ].map((kpi, idx) => (
            <div
              key={idx}
              className={`p-4 rounded-2xl border ${
                kpi.highlight
                  ? 'bg-indigo-500/10 border-indigo-500/30'
                  : 'bg-slate-900/80 border-slate-800'
              } space-y-1`}
            >
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold block">
                {kpi.label}
              </span>
              <span className="text-2xl font-extrabold text-white font-mono block">
                {kpi.value}
              </span>
              <span className="text-[11px] text-slate-500 block">{kpi.sub}</span>
            </div>
          ))}
        </div>
      </section>

      {/* Section 2: Statistical Hypothesis Testing & Effect Sizes */}
      {statTests.message_length && (
        <section className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-5">
          <div>
            <div className="flex items-center space-x-2 text-cyan-400 text-xs font-semibold uppercase tracking-wider mb-1">
              <Sigma className="w-4 h-4" />
              <span>2. Statistical Hypothesis Tests, Effect Sizes & 95% CIs (Training Split, n={statTests.training_sample_size})</span>
            </div>
            <h2 className="text-lg font-bold text-white">
              Inferential Validation of Spam vs. Ham Differences
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            {/* Message Length */}
            <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-2">
              <h3 className="font-bold text-white text-sm">Character Length Difference</h3>
              <p className="text-slate-300 font-mono">
                Median diff: +{statTests.message_length.median_difference} chars{' '}
                <span className="text-slate-400">(95% CI {JSON.stringify(statTests.message_length.median_difference_95_ci)})</span>
              </p>
              <p className="text-slate-300 font-mono">
                Mann-Whitney U = {statTests.message_length.mann_whitney_u?.toLocaleString()} · p = {statTests.message_length.mann_whitney_p_value}
              </p>
              <p className="text-indigo-300 font-mono">
                Rank-biserial r = {statTests.message_length.rank_biserial_r} · Cohen&apos;s d = {statTests.message_length.cohens_d}
              </p>
              <p className="text-[11px] text-slate-500 leading-relaxed">
                {statTests.message_length.assumptions}
              </p>
            </div>

            {/* Currency Association */}
            {statTests.currency_association && (
              <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-2">
                <h3 className="font-bold text-white text-sm">Currency Indicator Association</h3>
                <p className="text-slate-300 font-mono">
                  Spam {statTests.currency_association.spam_prevalence_pct}% vs Ham {statTests.currency_association.ham_prevalence_pct}%
                </p>
                <p className="text-slate-300 font-mono">
                  Chi² = {statTests.currency_association.chi2_statistic} · p = {statTests.currency_association.chi2_p_value}
                </p>
                <p className="text-indigo-300 font-mono">
                  Phi = {statTests.currency_association.phi_effect_size} · OR = {statTests.currency_association.odds_ratio} (95% CI {JSON.stringify(statTests.currency_association.odds_ratio_95_ci)})
                </p>
                <p className="text-[11px] text-slate-500 leading-relaxed">
                  {statTests.currency_association.assumptions}
                </p>
              </div>
            )}

            {/* URL Association */}
            {statTests.url_association && (
              <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-2">
                <h3 className="font-bold text-white text-sm">URL Indicator Association</h3>
                <p className="text-slate-300 font-mono">
                  Spam {statTests.url_association.spam_prevalence_pct}% vs Ham {statTests.url_association.ham_prevalence_pct}%
                </p>
                <p className="text-slate-300 font-mono">
                  Chi² = {statTests.url_association.chi2_statistic} · p = {statTests.url_association.chi2_p_value}
                </p>
                <p className="text-indigo-300 font-mono">
                  Phi = {statTests.url_association.phi_effect_size} · OR = {statTests.url_association.odds_ratio} (95% CI {JSON.stringify(statTests.url_association.odds_ratio_95_ci)})
                </p>
                <p className="text-[11px] text-slate-500 leading-relaxed">
                  {statTests.url_association.assumptions}
                </p>
              </div>
            )}
          </div>
        </section>
      )}

      {/* Section 3: Class Distribution & Message Characteristics */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-5">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-lg font-bold text-white">
                Class Imbalance Distribution
              </h2>
              <p className="text-xs text-slate-400">
                Cleaned dataset class balance (Ratio {audit.imbalance_ratio}:1 Ham-to-Spam)
              </p>
            </div>
            <span className="px-2.5 py-1 rounded-lg bg-slate-800 border border-slate-700 text-xs font-mono text-slate-300">
              {experiments.tfidf_vocabulary_size?.toLocaleString() || '—'} features
            </span>
          </div>

          <div className="space-y-3">
            <div className="w-full h-7 rounded-xl overflow-hidden flex border border-slate-700">
              <div
                className="bg-emerald-500/80 flex items-center justify-center text-xs font-bold text-slate-950 transition-all"
                style={{ width: `${audit.ham_percentage || 87}%` }}
              >
                Ham {audit.ham_percentage}%
              </div>
              <div
                className="bg-rose-500/90 flex items-center justify-center text-xs font-bold text-white transition-all"
                style={{ width: `${audit.spam_percentage || 13}%` }}
              >
                Spam {audit.spam_percentage}%
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4 pt-2">
              <div className="p-4 rounded-2xl bg-slate-950/70 border border-emerald-500/20">
                <span className="text-xs text-emerald-400 font-semibold block">Legitimate (Ham)</span>
                <span className="text-2xl font-bold text-white font-mono">
                  {audit.ham_count?.toLocaleString()}
                </span>
                <span className="text-xs text-slate-500 block mt-0.5">
                  {audit.ham_percentage}% of cleaned corpus
                </span>
              </div>
              <div className="p-4 rounded-2xl bg-slate-950/70 border border-rose-500/20">
                <span className="text-xs text-rose-400 font-semibold block">Unsolicited Spam</span>
                <span className="text-2xl font-bold text-white font-mono">
                  {audit.spam_count?.toLocaleString()}
                </span>
                <span className="text-xs text-slate-500 block mt-0.5">
                  {audit.spam_percentage}% of cleaned corpus
                </span>
              </div>
            </div>
          </div>

          <div className="pt-2 space-y-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Training Numerical Feature Correlation with Spam Label
            </h3>
            <div className="space-y-2">
              {Object.entries(correlations).map(([feat, val]) => {
                const absWidth = Math.min(100, Math.abs(val) * 100);
                return (
                  <div key={feat} className="flex items-center gap-3 text-xs">
                    <span className="w-36 font-mono text-slate-300 truncate">{feat}</span>
                    <div className="flex-1 h-2 rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${val >= 0 ? 'bg-indigo-400' : 'bg-amber-400'}`}
                        style={{ width: `${Math.max(4, absWidth)}%` }}
                      />
                    </div>
                    <span className="w-14 text-right font-mono font-semibold text-slate-200">
                      {val >= 0 ? `+${val.toFixed(3)}` : val.toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Message Length & Word Count Comparison */}
        <div className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-5">
          <div>
            <h2 className="text-lg font-bold text-white">
              Message Length & Lexical Characteristics (Training Split)
            </h2>
            <p className="text-xs text-slate-400">
              Computed strictly on the 80% training split to prevent data leakage.
            </p>
          </div>

          <div className="space-y-4">
            <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-3">
              <div className="flex justify-between items-center text-xs">
                <span className="font-semibold text-slate-300">Character Length (Mean / Median)</span>
                <span className="text-slate-500 font-mono">chars</span>
              </div>
              {[
                { label: 'Spam', stats: spamLen, color: 'bg-rose-500' },
                { label: 'Ham', stats: hamLen, color: 'bg-emerald-500' },
              ].map((row) => (
                <div key={row.label} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300 font-medium">{row.label}</span>
                    <span className="font-mono text-slate-200">
                      mean {row.stats.mean ?? '—'} · median {row.stats.median ?? '—'} (std {row.stats.std ?? '—'})
                    </span>
                  </div>
                  <div className="w-full h-2.5 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${row.color}`}
                      style={{ width: `${Math.min(100, ((row.stats.mean || 0) / maxMeanLen) * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>

            <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-3">
              <div className="flex justify-between items-center text-xs">
                <span className="font-semibold text-slate-300">Word Count (Mean / Median)</span>
                <span className="text-slate-500 font-mono">words</span>
              </div>
              {[
                { label: 'Spam', stats: spamWords, color: 'bg-rose-400' },
                { label: 'Ham', stats: hamWords, color: 'bg-emerald-400' },
              ].map((row) => (
                <div key={row.label} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300 font-medium">{row.label}</span>
                    <span className="font-mono text-slate-200">
                      mean {row.stats.mean ?? '—'} · median {row.stats.median ?? '—'}
                    </span>
                  </div>
                  <div className="w-full h-2.5 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${row.color}`}
                      style={{ width: `${Math.min(100, ((row.stats.mean || 0) / maxMeanWords) * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-3 gap-3 text-xs">
              <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
                <span className="text-slate-400 block">Mean Digits</span>
                <span className="font-mono font-bold text-rose-300 block mt-1">Spam: {digitSummary.spam?.mean ?? '—'}</span>
                <span className="font-mono text-emerald-300 block">Ham: {digitSummary.ham?.mean ?? '—'}</span>
              </div>
              <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
                <span className="text-slate-400 block">Has Currency</span>
                <span className="font-mono font-bold text-rose-300 block mt-1">Spam: {((featurePrev.spam?.has_currency || 0) * 100).toFixed(1)}%</span>
                <span className="font-mono text-emerald-300 block">Ham: {((featurePrev.ham?.has_currency || 0) * 100).toFixed(1)}%</span>
              </div>
              <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
                <span className="text-slate-400 block">Has URL</span>
                <span className="font-mono font-bold text-rose-300 block mt-1">Spam: {((featurePrev.spam?.has_url || 0) * 100).toFixed(1)}%</span>
                <span className="font-mono text-emerald-300 block">Ham: {((featurePrev.ham?.has_url || 0) * 100).toFixed(1)}%</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Section 4: Model Comparison & Confusion Matrix */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h2 className="text-lg font-bold text-white">
                Baseline Model Comparison (5-Fold Stratified CV)
              </h2>
              <p className="text-xs text-slate-400">
                Preprocessing fitted strictly inside CV folds; selected by mean CV spam F1.
              </p>
            </div>

            <div className="flex items-center space-x-1 bg-slate-950 p-1 rounded-xl border border-slate-800 text-xs">
              {['f1', 'precision', 'recall', 'accuracy'].map((metric) => (
                <button
                  key={metric}
                  onClick={() => setSelectedCvMetric(metric)}
                  className={`px-2.5 py-1 rounded-lg font-semibold uppercase transition-colors ${
                    selectedCvMetric === metric
                      ? 'bg-indigo-600 text-white'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {metric}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-3">
            {cvList.map((row) => {
              const isWinner = row.model === originalExp.selected_model || row.model === experiments.selected_model;
              const isBaseline = row.model === 'majority_baseline';
              const score = row[selectedCvMetric] || 0;
              return (
                <div key={row.model} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <div className="flex items-center space-x-2">
                      <span className="font-semibold text-white">{formatModelName(row.model)}</span>
                      {isWinner && (
                        <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                          TOP BASELINE
                        </span>
                      )}
                      {isBaseline && (
                        <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-slate-800 text-slate-400 border border-slate-700">
                          BASELINE
                        </span>
                      )}
                    </div>
                    <span className="font-mono font-bold text-slate-200">{(score * 100).toFixed(2)}%</span>
                  </div>
                  <div className="w-full h-3 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        isWinner
                          ? 'bg-gradient-to-r from-indigo-500 to-emerald-400'
                          : isBaseline
                          ? 'bg-slate-600'
                          : 'bg-blue-500/80'
                      }`}
                      style={{ width: `${Math.max(2, score * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-5 flex flex-col justify-between">
          <div>
            <h2 className="text-lg font-bold text-white">Held-Out Confusion Matrix</h2>
            <p className="text-xs text-slate-400">
              Untouched 20% test split (n={experiments.test_size}) — {formatModelName(experiments.selected_model)}
            </p>
          </div>

          <div className="grid grid-cols-2 gap-3 text-center">
            <div className="p-4 rounded-2xl bg-emerald-500/10 border border-emerald-500/30">
              <span className="text-[10px] uppercase font-semibold text-emerald-300 block">TN (Ham→Ham)</span>
              <span className="text-2xl font-extrabold text-white font-mono">{cm[0]?.[0] ?? 0}</span>
            </div>
            <div className="p-4 rounded-2xl bg-amber-500/10 border border-amber-500/30">
              <span className="text-[10px] uppercase font-semibold text-amber-300 block">FP (Ham→Spam)</span>
              <span className="text-2xl font-extrabold text-white font-mono">{cm[0]?.[1] ?? 0}</span>
            </div>
            <div className="p-4 rounded-2xl bg-rose-500/10 border border-rose-500/30">
              <span className="text-[10px] uppercase font-semibold text-rose-300 block">FN (Spam→Ham)</span>
              <span className="text-2xl font-extrabold text-white font-mono">{cm[1]?.[0] ?? 0}</span>
            </div>
            <div className="p-4 rounded-2xl bg-blue-500/15 border border-blue-500/30">
              <span className="text-[10px] uppercase font-semibold text-blue-300 block">TP (Spam→Spam)</span>
              <span className="text-2xl font-extrabold text-white font-mono">{cm[1]?.[1] ?? 0}</span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs pt-1">
            <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
              <span className="text-slate-400 block">False Positive Rate</span>
              <span className="font-mono font-bold text-amber-300">{pct(testMetrics.false_positive_rate)}</span>
            </div>
            <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
              <span className="text-slate-400 block">False Negative Rate</span>
              <span className="font-mono font-bold text-rose-300">{pct(testMetrics.false_negative_rate)}</span>
            </div>
          </div>
        </div>
      </section>

      {/* Section 5: Upgraded Experiments — Tuning, Ablation, Weighting & Thresholds */}
      {upgraded.tuned_cv_results && (
        <section className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-6">
          <div>
            <div className="flex items-center space-x-2 text-purple-400 text-xs font-semibold uppercase tracking-wider mb-1">
              <FlaskConical className="w-4 h-4" />
              <span>3. Upgraded ML Experiments (Training-Only Stratified 5-Fold CV)</span>
            </div>
            <h2 className="text-lg font-bold text-white">
              Hyperparameter Tuning, Feature Ablation, Class Weighting & OOF Threshold Study
            </h2>
            <p className="text-xs text-slate-400">
              {upgraded.evaluation_methodology_note}
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-xs">
            {/* Feature Ablation */}
            <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-3">
              <h3 className="text-sm font-bold text-white">Feature Set Ablation (5-Fold CV)</h3>
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 text-[10px] uppercase">
                    <th className="py-1.5">Feature Set</th>
                    <th className="py-1.5">CV F1</th>
                    <th className="py-1.5">Precision</th>
                    <th className="py-1.5">Recall</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono">
                  {(upgraded.feature_ablation || []).map((row) => (
                    <tr key={row.experiment}>
                      <td className="py-2 pr-2 font-sans text-slate-200">{formatModelName(row.experiment)}</td>
                      <td className="py-2 text-indigo-300 font-bold">{pct(row.f1)}</td>
                      <td className="py-2">{pct(row.precision)}</td>
                      <td className="py-2">{pct(row.recall)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Tuned Candidates & Class Weighting */}
            <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-3">
              <h3 className="text-sm font-bold text-white">Class Weighting & Tuned CV Results</h3>
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 text-[10px] uppercase">
                    <th className="py-1.5">Variant</th>
                    <th className="py-1.5">CV F1</th>
                    <th className="py-1.5">Bal Acc</th>
                    <th className="py-1.5">Recall</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono">
                  {(upgraded.class_weighting_comparison || []).map((row) => (
                    <tr key={row.variant}>
                      <td className="py-2 pr-2 font-sans text-slate-200">{formatModelName(row.variant)}</td>
                      <td className="py-2 text-emerald-300 font-bold">{pct(row.f1)}</td>
                      <td className="py-2">{pct(row.balanced_accuracy)}</td>
                      <td className="py-2">{pct(row.recall)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="pt-2 border-t border-slate-800 text-[11px] text-slate-400">
                Best CV Hyperparameters: NB alpha={upgraded.tuning_params?.naive_bayes_best_alpha} · LR C={upgraded.tuning_params?.logistic_regression_best_C} · LinearSVC C={upgraded.tuning_params?.linear_svm_best_C} · OOF Optimal Threshold={upgraded.optimal_cv_threshold}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Section 6: Evaluation Curves, Error Analysis & Global Feature Importance */}
      {curves.roc && (
        <section className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-6">
          <div>
            <div className="flex items-center space-x-2 text-emerald-400 text-xs font-semibold uppercase tracking-wider mb-1">
              <TrendingUp className="w-4 h-4" />
              <span>4. Extended Evaluation Curves, Calibration, Error Analysis & Explainability</span>
            </div>
            <h2 className="text-lg font-bold text-white">
              ROC, Precision-Recall, Calibration Reliability & Error Profile
            </h2>
          </div>

          {/* 3 Curves */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <CurvePlot
              title={`ROC Curve (AUC = ${experiments.test_roc_auc?.toFixed(4)})`}
              subtitle="True Positive Rate vs False Positive Rate"
              xLabel="False Positive Rate"
              yLabel="True Positive Rate"
              xVals={curves.roc.fpr}
              yVals={curves.roc.tpr}
              color="#6366f1"
              diagonal
            />
            <CurvePlot
              title={`Precision-Recall (PR-AUC = ${experiments.test_average_precision?.toFixed(4)})`}
              subtitle="Precision vs Recall across thresholds"
              xLabel="Recall"
              yLabel="Precision"
              xVals={curves.precision_recall?.recall}
              yVals={curves.precision_recall?.precision}
              color="#10b981"
            />
            <CurvePlot
              title={`Calibration Curve (Brier = ${experiments.test_brier_score?.toFixed(4)})`}
              subtitle="Observed spam fraction vs predicted probability"
              xLabel="Mean Predicted Probability"
              yLabel="Fraction of Positives"
              xVals={curves.calibration?.mean_predicted_probability}
              yVals={curves.calibration?.fraction_of_positives}
              color="#f43f5e"
              diagonal
            />
          </div>

          {/* Error Analysis & Global Feature Importance */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-xs">
            <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-3">
              <h3 className="text-sm font-bold text-white">False-Positive & False-Negative Error Analysis</h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/25 space-y-1">
                  <span className="font-bold text-amber-300 block">
                    False Positives (n={errorAnalysis.false_positives?.count ?? 0})
                  </span>
                  <span className="text-slate-300 block font-mono">
                    Mean len: {errorAnalysis.false_positives?.mean_length ?? 0} chars · Mean digits: {errorAnalysis.false_positives?.mean_digits ?? 0}
                  </span>
                  <p className="text-slate-400">{errorAnalysis.false_positives?.pattern_notes}</p>
                </div>
                <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/25 space-y-1">
                  <span className="font-bold text-rose-300 block">
                    False Negatives (n={errorAnalysis.false_negatives?.count ?? 0})
                  </span>
                  <span className="text-slate-300 block font-mono">
                    Mean len: {errorAnalysis.false_negatives?.mean_length ?? 0} chars · Mean digits: {errorAnalysis.false_negatives?.mean_digits ?? 0}
                  </span>
                  <p className="text-slate-400">{errorAnalysis.false_negatives?.pattern_notes}</p>
                </div>
              </div>
              <p className="text-[11px] text-slate-500">{errorAnalysis.privacy_note}</p>
            </div>

            <div className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-3">
              <h3 className="text-sm font-bold text-white">Global Feature Importance (Linear Weights)</h3>
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <span className="text-rose-300 font-semibold block mb-1.5">Top Spam Weights (+)</span>
                  <div className="space-y-1 font-mono text-[11px]">
                    {(globalFeatImp.top_spam_features || []).slice(0, 8).map((f) => (
                      <div key={f.feature} className="flex justify-between text-slate-300">
                        <span className="truncate pr-2">{f.feature}</span>
                        <span className="text-rose-300">+{f.weight}</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div>
                  <span className="text-emerald-300 font-semibold block mb-1.5">Top Ham Weights (-)</span>
                  <div className="space-y-1 font-mono text-[11px]">
                    {(globalFeatImp.top_ham_features || []).slice(0, 8).map((f) => (
                      <div key={f.feature} className="flex justify-between text-slate-300">
                        <span className="truncate pr-2">{f.feature}</span>
                        <span className="text-emerald-300">{f.weight}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
              <p className="text-[11px] text-slate-500">{experiments.explainability_limitations}</p>
            </div>
          </div>
        </section>
      )}

      {/* Section 7: Held-Out Test vs Baseline & Runtime Performance */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-4">
          <div className="flex items-center space-x-2 text-emerald-400 text-xs font-semibold uppercase tracking-wider">
            <Scale className="w-4 h-4" />
            <span>Held-Out Test Evaluation vs Majority Baseline</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
            {[
              { label: 'Test Accuracy', val: pct(testMetrics.accuracy), base: pct(baselineMetrics.accuracy) },
              { label: 'Balanced Accuracy', val: pct(testMetrics.balanced_accuracy), base: pct(baselineMetrics.balanced_accuracy) },
              { label: 'Test Precision', val: pct(testMetrics.precision), base: pct(baselineMetrics.precision) },
              { label: 'Test Recall', val: pct(testMetrics.recall), base: pct(baselineMetrics.recall) },
              { label: 'Test F1-Score', val: pct(testMetrics.f1), base: pct(baselineMetrics.f1) },
              { label: 'ROC-AUC / PR-AUC', val: `${experiments.test_roc_auc?.toFixed(3) ?? '—'} / ${experiments.test_average_precision?.toFixed(3) ?? '—'}`, base: '0.500 / —' },
            ].map((item, i) => (
              <div key={i} className="p-3.5 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-1">
                <span className="text-slate-400 block">{item.label}</span>
                <span className="text-lg font-extrabold text-white font-mono block">{item.val}</span>
                <span className="text-[11px] text-slate-500 font-mono block">Baseline: {item.base}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-4">
          <div className="flex items-center space-x-2 text-cyan-400 text-xs font-semibold uppercase tracking-wider">
            <Clock className="w-4 h-4" />
            <span>Measured Inference Latency & Runtime Environment</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="p-3.5 rounded-2xl bg-slate-950/70 border border-slate-800">
              <span className="text-slate-400 block">Mean Latency</span>
              <span className="text-lg font-extrabold text-cyan-300 font-mono">{latency.mean_ms ?? '—'} ms</span>
            </div>
            <div className="p-3.5 rounded-2xl bg-slate-950/70 border border-slate-800">
              <span className="text-slate-400 block">Median (p50)</span>
              <span className="text-lg font-extrabold text-white font-mono">{latency.median_ms ?? '—'} ms</span>
            </div>
            <div className="p-3.5 rounded-2xl bg-slate-950/70 border border-slate-800">
              <span className="text-slate-400 block">p95 Latency</span>
              <span className="text-lg font-extrabold text-white font-mono">{latency.p95_ms ?? '—'} ms</span>
            </div>
            <div className="p-3.5 rounded-2xl bg-slate-950/70 border border-slate-800">
              <span className="text-slate-400 block">Throughput</span>
              <span className="text-lg font-extrabold text-emerald-300 font-mono">{latency.throughput_msgs_per_sec ?? '—'}/s</span>
            </div>
          </div>
          <div className="p-3.5 rounded-2xl bg-slate-950/70 border border-slate-800 text-xs text-slate-400 space-y-1">
            <div>
              <strong className="text-slate-200">Methodology:</strong>{' '}
              {latency.methodology} (n={latency.sample_count} messages)
            </div>
            <div className="font-mono text-[11px] text-slate-500">
              Python {runtimeEnv.python_version} · scikit-learn {runtimeEnv.sklearn_version} · CPU cores: {runtimeEnv.cpu_count} · {runtimeEnv.platform}
            </div>
          </div>
        </div>
      </section>

      {/* Section 8: Most Frequent Words */}
      <section className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-5">
        <div>
          <h2 className="text-lg font-bold text-white">Most Frequent Non-Stopword Terms (Training Split)</h2>
          <p className="text-xs text-slate-400">
            Aggregate token counts showing vocabulary divergence between casual SMS (ham) and spam messages.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {[
            { title: 'Top 15 Terms in Spam', rows: topWords.spam || [], max: maxSpamWordCount, bar: 'bg-rose-500/80', badge: 'text-rose-300' },
            { title: 'Top 15 Terms in Legitimate (Ham)', rows: topWords.ham || [], max: maxHamWordCount, bar: 'bg-emerald-500/80', badge: 'text-emerald-300' },
          ].map((col) => (
            <div key={col.title} className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-2.5">
              <h3 className={`text-sm font-bold ${col.badge}`}>{col.title}</h3>
              <div className="space-y-1.5">
                {col.rows.slice(0, 12).map((item) => (
                  <div key={item.word} className="flex items-center gap-3 text-xs">
                    <span className="w-24 font-mono text-slate-300 truncate">{item.word}</span>
                    <div className="flex-1 h-2 rounded-full bg-slate-800 overflow-hidden">
                      <div className={`h-full rounded-full ${col.bar}`} style={{ width: `${Math.max(4, (item.count / col.max) * 100)}%` }} />
                    </div>
                    <span className="w-10 text-right font-mono text-slate-400">{item.count}</span>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Section 9: Key Analytical Findings & Limitations */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 rounded-3xl bg-slate-900/80 border border-slate-800 p-6 space-y-4">
          <div className="flex items-center space-x-2 text-amber-400 text-xs font-semibold uppercase tracking-wider">
            <Sparkles className="w-4 h-4" />
            <span>Key Analytical Findings</span>
          </div>
          <div className="space-y-3">
            {findings.map((f, idx) => (
              <div key={idx} className="p-4 rounded-2xl bg-slate-950/70 border border-slate-800 space-y-1">
                <div className="flex items-center space-x-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  <h3 className="text-sm font-bold text-white">{f.title}</h3>
                </div>
                <p className="text-xs text-slate-300 leading-relaxed pl-6">{f.detail}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-3xl bg-slate-900/80 border border-amber-500/25 p-6 space-y-4">
          <div className="flex items-center space-x-2 text-amber-400 text-xs font-semibold uppercase tracking-wider">
            <Info className="w-4 h-4" />
            <span>Model Scope & Limitations</span>
          </div>
          <ul className="space-y-2.5 text-xs text-slate-300 leading-relaxed">
            {(experiments.limitations || []).map((lim, i) => (
              <li key={i} className="flex items-start space-x-2">
                <span className="text-amber-400 font-bold">•</span>
                <span>{lim}</span>
              </li>
            ))}
          </ul>
          <div className="pt-2 border-t border-slate-800 text-[11px] font-mono text-slate-500 break-all">
            Dataset SHA-256: {audit.sha256}
          </div>
        </div>
      </section>
    </div>
  );
}
