import { useEffect, useState } from 'react';
import { ArrowRight, RefreshCw } from 'lucide-react';
import { api } from '../api/client';
import { HorizontalMetricBarChart } from '../components/Charts';
import { CheckpointStatusText, EmptyNotice, TextModelStatusText, VerdictText } from '../components/StatusText';
import type { HealthResponse, OverviewResponse, PageId, TextModelEntry, TextModelsResponse } from '../types';

function withTimeout<T>(
  promise: Promise<T>,
  ms: number,
  label: string
): Promise<T> {
  return Promise.race([
    promise,
    new Promise<T>((_, reject) =>
      setTimeout(() => reject(new Error(`${label} request timed out`)), ms)
    ),
  ]);
}
export function DashboardPage({ onNavigate }: { onNavigate: (page: PageId) => void }) {
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [textModels, setTextModels] = useState<TextModelsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
  setLoading(true);
  setError(null);

  try {
    const [ov, hl, tm] = await Promise.all([
      withTimeout(api.getOverview(), 15000, 'Overview'),
      withTimeout(api.getHealth(), 5000, 'Health').catch(() => null),
      withTimeout(api.getTextModels(), 10000, 'Text models').catch(() => null),
    ]);

    setOverview(ov);
    setHealth(hl);
    setTextModels(tm);
  } catch (err) {
    setError(
      err instanceof Error ? err.message : 'Failed to load dashboard overview'
    );
  } finally {
    setLoading(false);
  }
};

  useEffect(() => {
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <div
              key={i}
              className="h-24 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse"
            />
          ))}
        </div>
        <div className="h-64 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
      </div>
    );
  }

  if (error || !overview) {
    return (
      <EmptyNotice
        title="Unable to connect to TruthLens backend"
        description={error || 'Verify the Node/Python backend is running.'}
        action={
          <button
            type="button"
            onClick={loadData}
            className="px-4 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white"
          >
            Retry
          </button>
        }
      />
    );
  }

  const evalChartItems = overview.evaluations.map((e) => ({
    label: e.model_id,
    value: e.f1_macro,
    secondary: e.accuracy !== null ? `Acc ${(e.accuracy * 100).toFixed(1)}%` : undefined,
  }));

  const fusionModels = overview.fusion_models || [];
  const trainedFusionCount = fusionModels.filter((f) => f.checkpoint_available).length;
  const recentHistory = overview.detection_history || [];

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100 text-balance">
            TruthLens AI — Multimodal Verification Overview
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Three primary detection workflows (Text NLP, CNN Image, and Multimodal Fusion) backed by verified Python FastAPI checkpoints and SQLite state.
          </p>
        </div>
        <button
          type="button"
          onClick={loadData}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors self-start whitespace-nowrap shrink-0"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh State
        </button>
      </div>

      {/* Three Primary Detection Functions */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900 flex flex-col justify-between gap-3">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
              1. Text Detection
            </p>
            <p className="mt-1 text-sm font-semibold text-slate-900 dark:text-slate-100">
              {overview.best_text_model ? overview.best_text_model.name : 'No trained NLP checkpoint'}
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {overview.best_text_model?.metrics?.f1_macro != null
                ? `Best NLP Macro F1: ${(overview.best_text_model.metrics.f1_macro * 100).toFixed(2)}%`
                : 'Selects best of BERT, RoBERTa, DistilBERT, DeBERTa-v3 & TF-IDF'}
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('detect-text')}
            className="inline-flex items-center justify-between px-3 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white hover:bg-slate-800 dark:hover:bg-indigo-700"
          >
            <span>Open Text Detection</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900 flex flex-col justify-between gap-3">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
              2. Image Detection (CNN)
            </p>
            <p className="mt-1 text-sm font-semibold text-slate-900 dark:text-slate-100">
              {overview.best_image_model ? overview.best_image_model.model_id : 'No trained CNN checkpoint'}
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {overview.best_image_model?.f1_macro != null
                ? `Best CNN Macro F1: ${(overview.best_image_model.f1_macro * 100).toFixed(2)}%`
                : 'Selects best of XceptionNet, EfficientNet-B0, ResNet-50 & DenseNet-121'}
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('analyze')}
            className="inline-flex items-center justify-between px-3 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white hover:bg-slate-800 dark:hover:bg-indigo-700"
          >
            <span>Open Image Detection</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900 flex flex-col justify-between gap-3">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
              3. Multimodal Detection
            </p>
            <p className="mt-1 text-sm font-semibold text-slate-900 dark:text-slate-100">
              {overview.multimodal_ready ? 'Late & Early Fusion Ready' : 'Requires Trained Text + CNN Models'}
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Combines best NLP text &amp; best CNN image predictions via multimodal fusion.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('detect-multimodal')}
            className="inline-flex items-center justify-between px-3 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white hover:bg-slate-800 dark:hover:bg-indigo-700"
          >
            <span>Open Multimodal Detection</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Primary KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Dataset Images / Texts</p>
          <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {overview.dataset_total_images} / {overview.dataset_total_texts ?? 0}
          </p>
          <p className="mt-1 text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
            Img REAL {overview.real_images_count} · FAKE {overview.fake_images_count} | Txt REAL {overview.real_texts_count ?? 0} · FAKE {overview.fake_texts_count ?? 0}
          </p>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Checkpoints Ready (NLP / CNN / Fusion)</p>
          <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {textModels?.trained_count ?? 0}/{textModels?.total_models ?? 5} · {overview.trained_models_count}/{overview.total_models_count} · {trainedFusionCount}/{fusionModels.length || 2}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Real weights scanned in backend/checkpoints/</p>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Experiments Tracked</p>
          <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {overview.experiments_executed_count ?? 0} / {overview.experiments_catalog_count ?? 6}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Executed runs vs cataloged benchmarks</p>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Predictions &amp; Error Cases</p>
          <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {recentHistory.length} / {overview.error_cases_count}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Detection history · Logged test errors</p>
        </div>
      </div>

      {/* Python Engine Connectivity */}
      <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="space-y-1">
          <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Python FastAPI &amp; SQLite Engine
          </p>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            FastAPI Server ({health?.fastapi_url || 'http://127.0.0.1:8001'}):{' '}
            <span className="font-medium text-slate-900 dark:text-slate-200">
              {health?.fastapi_connected
                ? `Connected (${health.fastapi?.device || 'cpu'}${health.fastapi?.sqlite_connected ? ', SQLite OK' : ''})`
                : 'Standby (Express Gateway + Python CLI + SQLite active)'}
            </span>
          </p>
          {!health?.fastapi_connected && health?.note ? (
            <p className="text-[11px] font-mono text-slate-500 dark:text-slate-400">{health.note}</p>
          ) : null}
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => onNavigate('dataset')}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
          >
            Dataset Management
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onNavigate('models')}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
          >
            CNN Model Comparison
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Performance Chart + Checkpoint Registry */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <HorizontalMetricBarChart
          title="Image Models Performance (Computed Test Split)"
          items={evalChartItems}
          metricLabel="Macro F1 Score"
        />

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-5">
          <div>
            <div className="flex items-baseline justify-between mb-3">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                CNN Vision Checkpoint Registry
              </h3>
              <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
                {overview.trained_models_count}/{overview.total_models_count} ready
              </span>
            </div>
            <div className="divide-y divide-slate-100 dark:divide-slate-800">
              {overview.checkpoints.image_models.map((model) => (
                <div key={model.id} className="py-2.5 flex items-center justify-between gap-4 text-xs">
                  <div className="min-w-0">
                    <p className="font-medium text-slate-800 dark:text-slate-200 truncate">{model.name}</p>
                    <p className="text-slate-500 dark:text-slate-400 font-mono truncate">
                      {model.input_size}x{model.input_size} · {model.checkpoint_file}
                    </p>
                  </div>
                  <CheckpointStatusText available={model.checkpoint_available} />
                </div>
              ))}
            </div>
          </div>

          {fusionModels.length > 0 ? (
            <div className="pt-4 border-t border-slate-200 dark:border-slate-800">
              <div className="flex items-baseline justify-between mb-2">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400">
                  Multimodal Fusion Checkpoints
                </h4>
                <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
                  {trainedFusionCount}/{fusionModels.length} ready
                </span>
              </div>
              <div className="divide-y divide-slate-100 dark:divide-slate-800">
                {fusionModels.map((fm) => (
                  <div key={fm.id} className="py-2 flex items-center justify-between gap-4 text-xs">
                    <div className="min-w-0">
                      <p className="font-medium text-slate-800 dark:text-slate-200 truncate">{fm.name}</p>
                      <p className="text-slate-500 dark:text-slate-400 font-mono truncate">{fm.checkpoint_file}</p>
                    </div>
                    <CheckpointStatusText available={fm.checkpoint_available} />
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </div>
      </div>

      {/* Text Models Registry Summary (4 NLP Transformers + TF-IDF Baseline) */}
      <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Text Models Registry (NLP &amp; Traditional ML Baseline)
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              BERT, RoBERTa, DistilBERT, DeBERTa-v3, and TF-IDF + Logistic Regression fetched from backend SQLite/FastAPI state.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
              {textModels ? `${textModels.trained_count}/${textModels.total_models} trained` : '0/5 trained'}
            </span>
            <button
              type="button"
              onClick={() => onNavigate('text-models')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
            >
              Open Text Models
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                <th className="py-2 pr-4 font-semibold">Model</th>
                <th className="py-2 pr-4 font-semibold">Architecture</th>
                <th className="py-2 pr-4 font-semibold">Dataset</th>
                <th className="py-2 pr-4 font-semibold text-right">Accuracy</th>
                <th className="py-2 pr-4 font-semibold text-right">Macro F1</th>
                <th className="py-2 font-semibold text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {(textModels?.text_models || []).map((m: TextModelEntry) => (
                <tr key={m.id}>
                  <td className="py-2.5 pr-4">
                    <p className="font-medium text-slate-800 dark:text-slate-200">{m.name}</p>
                    <p className="text-slate-500 dark:text-slate-400">{m.model_category}</p>
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-600 dark:text-slate-400">{m.architecture}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-600 dark:text-slate-400">
                    {m.dataset || '—'}
                  </td>
                  <td className="py-2.5 pr-4 text-right font-mono tabular-nums">
                    {m.metrics?.accuracy != null ? `${(m.metrics.accuracy * 100).toFixed(2)}%` : '—'}
                  </td>
                  <td className="py-2.5 pr-4 text-right font-mono tabular-nums font-semibold">
                    {m.metrics?.f1_macro != null ? `${(m.metrics.f1_macro * 100).toFixed(2)}%` : '—'}
                  </td>
                  <td className="py-2.5 text-right">
                    <div className="inline-flex justify-end">
                      <TextModelStatusText status={m.status} />
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Recent Predictions & Latest Experiments */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-4">
            Recent Detection Predictions (Text · Image · Multimodal)
          </h3>
          {recentHistory.length === 0 ? (
            <EmptyNotice
              title="No detection predictions logged yet"
              description="Run Text Detection, Image Detection, or Multimodal Detection with trained checkpoints to persist predictions in SQLite detection_history."
              action={
                <button
                  type="button"
                  onClick={() => onNavigate('detect-multimodal')}
                  className="px-4 py-2 text-xs font-medium rounded-md bg-indigo-600 text-white hover:bg-indigo-700"
                >
                  Open Multimodal Detection
                </button>
              }
            />
          ) : (
            <div className="divide-y divide-slate-100 dark:divide-slate-800">
              {recentHistory.map((item) => (
                <div key={item.detection_id} className="py-3 flex items-center justify-between gap-4 text-xs">
                  <div className="min-w-0">
                    <p className="font-mono text-slate-800 dark:text-slate-200 truncate">
                      [{item.modality.toUpperCase()}] {item.input_summary || item.detection_id}
                    </p>
                    <p className="text-slate-500 dark:text-slate-400 font-mono truncate">
                      {item.status}
                      {item.confidence != null ? ` · ${(item.confidence * 100).toFixed(1)}% conf` : ''}
                      {item.fusion_strategy ? ` · ${item.fusion_strategy} fusion` : ''}
                    </p>
                  </div>
                  <VerdictText verdict={item.prediction} />
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-4">Latest Experiments</h3>
          {overview.latest_experiments.length === 0 ? (
            <EmptyNotice
              title="No experiments executed yet"
              description="Benchmark experiments run on ingested datasets and trained Text NLP, CNN Image, or Multimodal Fusion checkpoints."
              action={
                <button
                  type="button"
                  onClick={() => onNavigate('experiments')}
                  className="px-4 py-2 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800"
                >
                  View Experiment Center
                </button>
              }
            />
          ) : (
            <div className="divide-y divide-slate-100 dark:divide-slate-800">
              {overview.latest_experiments.map((exp, idx) => (
                <div key={idx} className="py-3 flex items-center justify-between gap-4 text-xs">
                  <span className="font-medium text-slate-800 dark:text-slate-200">{String(exp.title)}</span>
                  <span className="font-mono text-slate-500 dark:text-slate-400">{String(exp.status)}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
