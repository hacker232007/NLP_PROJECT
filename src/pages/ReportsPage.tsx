import { useEffect, useState } from 'react';
import { Download, Printer, RefreshCw } from 'lucide-react';
import { api } from '../api/client';
import { CheckpointStatusText, EmptyNotice, TextModelStatusText, VerdictText } from '../components/StatusText';
import type { CheckpointsSummary, ErrorCaseItem, FusionModelEntry, ModelEvaluation, TextModelsResponse } from '../types';

const REPORT_TYPES = [
  { id: 'model_comparison', label: 'Model Comparison Report' },
  { id: 'experiments', label: 'Experiment Summary Report' },
  { id: 'augmentation_ablation', label: 'Augmentation Ablation Report' },
  { id: 'generalization', label: 'Generalization Report' },
  { id: 'error_analysis', label: 'Error Analysis Report' },
  { id: 'gradcam_quality', label: 'Grad-CAM Quality Report' },
] as const;

export function ReportsPage() {
  const [reportData, setReportData] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeType, setActiveType] = useState<(typeof REPORT_TYPES)[number]['id']>('model_comparison');

  const loadReports = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getReports();
      setReportData(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to fetch report data from backend');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadReports();
  }, []);

  const exportCsv = () => {
    if (!reportData) return;
    const rows: Array<Record<string, unknown>> =
      activeType === 'error_analysis'
        ? ((reportData.error_cases as Array<Record<string, unknown>>) || [])
        : ((reportData.model_evaluations as Array<Record<string, unknown>>) || []);

    let csvContent = '';
    if (rows.length === 0) {
      csvContent = `report_type,status,note\n${activeType},no_computed_records,"Run training and evaluation in Python before exporting computed metrics."\n`;
    } else {
      const headers = Object.keys(rows[0]);
      csvContent = [
        headers.join(','),
        ...rows.map((r) => headers.map((h) => JSON.stringify(r[h] ?? '')).join(',')),
      ].join('\n');
    }

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `truthlens_${activeType}_report.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const evaluations = (reportData?.model_evaluations as ModelEvaluation[]) || [];
  const errorCases = (reportData?.error_cases as ErrorCaseItem[]) || [];
  const imageSummary = (reportData?.dataset_summary as Record<string, unknown>) || null;
  const textSummary = (reportData?.text_dataset_summary as Record<string, unknown>) || null;
  const textModels = (reportData?.text_models as TextModelsResponse) || null;
  const imageModels = (reportData?.image_models as CheckpointsSummary) || null;
  const fusionModels = (reportData?.fusion_models as FusionModelEntry[]) || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 no-print">
        <div>
          <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
            Research Reports &amp; Exports
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Export internal experiment tables, model readiness summaries, and qualitative error logs from SQLite to CSV or print-ready PDF.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={loadReports}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            type="button"
            onClick={exportCsv}
            disabled={!reportData}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Export Results CSV
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-md bg-indigo-600 text-white hover:bg-indigo-700 whitespace-nowrap"
          >
            <Printer className="w-3.5 h-3.5" />
            Print / Save PDF
          </button>
        </div>
      </div>

      <div className="flex flex-wrap gap-1.5 p-1 bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg no-print">
        {REPORT_TYPES.map((rt) => (
          <button
            key={rt.id}
            type="button"
            onClick={() => setActiveType(rt.id)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              activeType === rt.id
                ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100 shadow-sm'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
            }`}
          >
            {rt.label}
          </button>
        ))}
      </div>

      {error ? (
        <EmptyNotice
          title="Unable to generate report snapshot"
          description={error}
          action={
            <button
              type="button"
              onClick={loadReports}
              className="px-4 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white"
            >
              Retry
            </button>
          }
        />
      ) : loading ? (
        <div className="h-64 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
      ) : (
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-6 bg-white dark:bg-slate-900 space-y-6">
          <div className="border-b border-slate-100 dark:border-slate-800 pb-4 flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h3 className="font-display text-lg font-bold text-slate-900 dark:text-slate-100">
                {REPORT_TYPES.find((r) => r.id === activeType)?.label}
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Source: SQLite database (data/truthlens.db) · Real computed Text, CNN Image &amp; Fusion records only
              </p>
            </div>
            <span className="font-mono text-xs tabular-nums text-slate-500 dark:text-slate-400">
              Evaluations: {evaluations.length} · Error cases: {errorCases.length}
            </span>
          </div>

          {/* Dataset & Checkpoint Readiness Snapshot */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div className="p-4 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 space-y-1">
              <p className="text-slate-500 dark:text-slate-400">Image Dataset State</p>
              <p className="font-mono text-base font-semibold text-slate-900 dark:text-slate-100">
                {String(imageSummary?.total_images ?? 0)} images
              </p>
              <p className="font-mono text-slate-500 dark:text-slate-400">
                REAL {String(imageSummary?.real_count ?? 0)} · FAKE {String(imageSummary?.fake_count ?? 0)}
              </p>
            </div>
            <div className="p-4 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 space-y-1">
              <p className="text-slate-500 dark:text-slate-400">Text Dataset State</p>
              <p className="font-mono text-base font-semibold text-slate-900 dark:text-slate-100">
                {String(textSummary?.total_samples ?? 0)} samples
              </p>
              <p className="font-mono text-slate-500 dark:text-slate-400">
                REAL {String(textSummary?.real_count ?? 0)} · FAKE {String(textSummary?.fake_count ?? 0)}
              </p>
            </div>
            <div className="p-4 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 space-y-1">
              <p className="text-slate-500 dark:text-slate-400">Trained Checkpoints</p>
              <p className="font-mono text-base font-semibold text-slate-900 dark:text-slate-100">
                NLP {textModels?.trained_count ?? 0}/{textModels?.total_models ?? 5} · CNN {imageModels?.trained_count ?? 0}/{imageModels?.total_models ?? 4}
              </p>
              <p className="font-mono text-slate-500 dark:text-slate-400">
                Fusion {fusionModels.filter((f) => f.checkpoint_available).length}/{fusionModels.length || 2} ready
              </p>
            </div>
          </div>

          {/* Model Registry Tables */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-xs">
            <div className="space-y-2">
              <h4 className="font-semibold text-slate-900 dark:text-slate-100">NLP Text Models</h4>
              <div className="border border-slate-200 dark:border-slate-800 rounded-md divide-y divide-slate-100 dark:divide-slate-800">
                {(textModels?.text_models || []).map((m) => (
                  <div key={m.id} className="px-3.5 py-2.5 flex items-center justify-between gap-3">
                    <span className="font-medium text-slate-800 dark:text-slate-200">{m.name}</span>
                    <TextModelStatusText status={m.status} />
                  </div>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <h4 className="font-semibold text-slate-900 dark:text-slate-100">CNN Image &amp; Fusion Models</h4>
              <div className="border border-slate-200 dark:border-slate-800 rounded-md divide-y divide-slate-100 dark:divide-slate-800">
                {(imageModels?.image_models || []).map((m) => (
                  <div key={m.id} className="px-3.5 py-2.5 flex items-center justify-between gap-3">
                    <span className="font-medium text-slate-800 dark:text-slate-200">{m.name}</span>
                    <CheckpointStatusText available={m.checkpoint_available} />
                  </div>
                ))}
                {fusionModels.map((fm) => (
                  <div key={fm.id} className="px-3.5 py-2.5 flex items-center justify-between gap-3">
                    <span className="font-medium text-slate-800 dark:text-slate-200">{fm.name}</span>
                    <CheckpointStatusText available={fm.checkpoint_available} />
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Computed Evaluations or Error Cases */}
          {activeType === 'error_analysis' ? (
            errorCases.length === 0 ? (
              <EmptyNotice
                title="No computed error cases recorded yet"
                description="Qualitative error logs populate once trained vision models are evaluated against a held-out test split."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-4 font-semibold">Sample ID</th>
                      <th className="py-2 pr-4 font-semibold">Truth</th>
                      <th className="py-2 pr-4 font-semibold">Category</th>
                      <th className="py-2 font-semibold">Explanation</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {errorCases.map((c) => (
                      <tr key={c.id}>
                        <td className="py-2 pr-4 font-mono">{c.sample_id}</td>
                        <td className="py-2 pr-4">
                          <VerdictText verdict={c.ground_truth} />
                        </td>
                        <td className="py-2 pr-4">{c.error_category}</td>
                        <td className="py-2 text-slate-600 dark:text-slate-400">{c.failure_explanation}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          ) : evaluations.length === 0 ? (
            <EmptyNotice
              title="No computed model evaluations available yet"
              description="Once datasets are ingested and Text NLP, CNN Image, or Multimodal Fusion models are trained and evaluated in Python, exact Accuracy, Macro F1, AUC, ECE, and latency metrics render here."
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-4 font-semibold">Model</th>
                    <th className="py-2 pr-4 font-semibold">Dataset</th>
                    <th className="py-2 pr-4 font-semibold text-right">Accuracy</th>
                    <th className="py-2 pr-4 font-semibold text-right">Macro F1</th>
                    <th className="py-2 font-semibold text-right">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {evaluations.map((ev) => (
                    <tr key={ev.id}>
                      <td className="py-2 pr-4 font-mono">{ev.model_id}</td>
                      <td className="py-2 pr-4 font-mono">{ev.dataset_name} ({ev.split})</td>
                      <td className="py-2 pr-4 text-right font-mono tabular-nums">
                        {ev.accuracy != null ? `${(ev.accuracy * 100).toFixed(2)}%` : '—'}
                      </td>
                      <td className="py-2 pr-4 text-right font-mono tabular-nums font-semibold">
                        {ev.f1_macro != null ? `${(ev.f1_macro * 100).toFixed(2)}%` : '—'}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums">
                        {ev.roc_auc != null ? `${(ev.roc_auc * 100).toFixed(2)}%` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
