import React, { useState, useRef } from 'react';
import {
  Upload,
  FileSpreadsheet,
  Download,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  ShieldAlert,
} from 'lucide-react';
import { batchPredictCsvApi } from '../services/api';

export default function BatchPredictorCard({ modelAvailable }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [textColumn, setTextColumn] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [batchData, setBatchData] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileChange = (file) => {
    setError(null);
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setError('Only .csv files are supported.');
      return;
    }
    if (file.size > 2 * 1024 * 1024) {
      setError('File exceeds the 2 MB limit.');
      return;
    }
    setSelectedFile(file);
  };

  const handleRunBatch = async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      setError('Please select a CSV file first.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const result = await batchPredictCsvApi(selectedFile, textColumn.trim());
      setBatchData(result);
    } catch (err) {
      setError(err.message || 'Batch prediction failed.');
      setBatchData(null);
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadSampleCsv = () => {
    const sample = [
      'id,text',
      '1,"URGENT! You have won a £1000 cash prize. Reply WIN to claim now!"',
      '2,"Hey, are we still meeting for lunch at 1pm near the library?"',
      '3,"Free entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121"',
      '4,""',
    ].join('\n');
    const blob = new Blob([sample], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'sample_sms_batch.csv';
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadResultsCsv = () => {
    if (!batchData?.results) return;
    const esc = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
    const header = ['id', 'status', 'label', 'spam_probability', 'top_signals', 'text_preview'];
    const lines = [header.join(',')];
    for (const row of batchData.results) {
      lines.push(
        [
          esc(row.id),
          esc(row.status),
          esc(row.label ?? ''),
          row.spam_probability ?? '',
          esc((row.top_signals || []).join('; ')),
          esc(row.text_preview),
        ].join(',')
      );
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'ai_scam_batch_predictions.csv';
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section
      className="rounded-3xl bg-slate-900/80 border border-indigo-500/30 p-6 space-y-5"
      aria-label="Batch CSV SMS Prediction"
    >
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="flex items-center space-x-2 text-indigo-400 text-xs font-semibold uppercase tracking-wider mb-1">
            <FileSpreadsheet className="w-4 h-4" />
            <span>Batch ML Inference & Benchmarking</span>
          </div>
          <h2 className="text-lg font-bold text-white">
            Batch SMS CSV Classifier (Ephemeral, In-Memory)
          </h2>
          <p className="text-xs text-slate-400">
            Upload a CSV (max 2 MB, 2,000 rows) with a <code className="text-slate-300">text</code> / <code className="text-slate-300">message</code> column and optional <code className="text-slate-300">id</code> column. Uploaded rows are never stored on disk.
          </p>
        </div>

        <button
          type="button"
          onClick={handleDownloadSampleCsv}
          className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 self-start sm:self-auto"
        >
          <Download className="w-3.5 h-3.5 text-blue-400" />
          <span>Sample CSV</span>
        </button>
      </div>

      {!modelAvailable && (
        <div className="p-3 rounded-2xl bg-amber-500/10 border border-amber-500/25 flex items-start space-x-2.5 text-xs text-amber-200">
          <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <span>
            Live batch inference requires the FastAPI backend with a trained model artifact. Connect <code className="text-amber-100">VITE_API_URL</code> or run locally via <code className="text-amber-100">python run_app.py</code>.
          </span>
        </div>
      )}

      <form onSubmit={handleRunBatch} className="grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
        <div className="md:col-span-2">
          <label className="block text-xs font-medium text-slate-300 mb-1.5">
            CSV File (.csv)
          </label>
          <div
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center justify-between px-4 py-3 rounded-xl bg-slate-950/80 border border-slate-800 hover:border-indigo-500/50 cursor-pointer text-xs text-slate-300"
          >
            <span className="truncate">
              {selectedFile ? `${selectedFile.name} (${(selectedFile.size / 1024).toFixed(1)} KB)` : 'Click to choose a CSV file...'}
            </span>
            <Upload className="w-4 h-4 text-indigo-400 shrink-0 ml-2" />
          </div>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => handleFileChange(e.target.files?.[0])}
          />
        </div>

        <div className="flex gap-2">
          <div className="flex-1">
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Text Column (optional)
            </label>
            <input
              type="text"
              value={textColumn}
              onChange={(e) => setTextColumn(e.target.value)}
              placeholder="Auto (text/message)"
              className="w-full px-3 py-2.5 rounded-xl bg-slate-950/80 border border-slate-800 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="self-end px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 text-white text-xs font-semibold inline-flex items-center space-x-1.5 shrink-0"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <CheckCircle2 className="w-4 h-4" />}
            <span>{loading ? 'Running...' : 'Predict Batch'}</span>
          </button>
        </div>
      </form>

      {error && (
        <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300 flex items-center space-x-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {batchData && (
        <div className="space-y-4 pt-2 border-t border-slate-800">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-2 text-xs font-mono">
              <span className="px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 text-slate-200">
                Processed: {batchData.summary.processed_rows}/{batchData.summary.total_rows}
              </span>
              <span className="px-2.5 py-1 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-300">
                Spam: {batchData.summary.spam_count} ({batchData.summary.spam_rate_pct}%)
              </span>
              <span className="px-2.5 py-1 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-emerald-300">
                Ham: {batchData.summary.ham_count}
              </span>
              <span className="px-2.5 py-1 rounded-lg bg-cyan-500/10 border border-cyan-500/30 text-cyan-300">
                Latency: {batchData.summary.batch_latency_ms} ms ({batchData.summary.throughput_msgs_per_sec}/s)
              </span>
            </div>

            <button
              type="button"
              onClick={handleDownloadResultsCsv}
              className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-xs font-semibold text-emerald-300"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download Predictions CSV</span>
            </button>
          </div>

          <div className="overflow-x-auto max-h-64 overflow-y-auto rounded-2xl border border-slate-800">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="bg-slate-950 text-slate-400 uppercase text-[10px] sticky top-0">
                <tr>
                  <th className="py-2 px-3">ID</th>
                  <th className="py-2 px-3">Prediction</th>
                  <th className="py-2 px-3">Spam Prob</th>
                  <th className="py-2 px-3">Top Signals</th>
                  <th className="py-2 px-3">Message Preview</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 bg-slate-950/40">
                {batchData.results.slice(0, 50).map((row, idx) => (
                  <tr key={idx}>
                    <td className="py-2 px-3 font-mono text-slate-300">{row.id}</td>
                    <td className="py-2 px-3">
                      {row.status === 'skipped_empty' ? (
                        <span className="text-slate-500 italic">skipped (empty)</span>
                      ) : (
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-bold uppercase ${
                            row.label === 'spam'
                              ? 'bg-rose-500/15 text-rose-300 border border-rose-500/30'
                              : 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                          }`}
                        >
                          {row.label}
                        </span>
                      )}
                    </td>
                    <td className="py-2 px-3 font-mono text-slate-200">
                      {row.spam_probability !== null ? `${(row.spam_probability * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-2 px-3 font-mono text-indigo-300">
                      {(row.top_signals || []).join(', ') || '—'}
                    </td>
                    <td className="py-2 px-3 text-slate-400 max-w-xs truncate">{row.text_preview}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
