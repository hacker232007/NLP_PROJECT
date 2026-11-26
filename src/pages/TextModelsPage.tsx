import { useEffect, useState } from 'react';
import { Award, Check, Copy, Play, RefreshCw, Terminal } from 'lucide-react';
import { api } from '../api/client';
import { ConfusionMatrixGrid, HorizontalMetricBarChart } from '../components/Charts';
import { EmptyNotice, TextModelStatusText } from '../components/StatusText';
import type {
  DatasetRegistryItem,
  MLEnvironmentStatus,
  TextModelEntry,
  TextModelsResponse,
  TrainingJobItem,
} from '../types';

export function TextModelsPage() {
  const [registry, setRegistry] = useState<TextModelsResponse | null>(null);
  const [textDatasets, setTextDatasets] = useState<DatasetRegistryItem[]>([]);
  const [jobs, setJobs] = useState<TrainingJobItem[]>([]);
  const [envStatus, setEnvStatus] = useState<MLEnvironmentStatus | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>('bert');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Training Configuration state
  const [selectedTrainModels, setSelectedTrainModels] = useState<string[]>([
    'tfidf_logreg',
    'bert',
    'roberta',
    'distilbert',
    'deberta_v3',
  ]);
  const [datasetId, setDatasetId] = useState<string>('');
  const [epochs, setEpochs] = useState<number>(3);
  const [batchSize, setBatchSize] = useState<number>(16);
  const [learningRate, setLearningRate] = useState<string>('2e-5');
  const [maxLength, setMaxLength] = useState<number>(256);
  const [warmupRatio, setWarmupRatio] = useState<number>(0.1);
  const [patience, setPatience] = useState<number>(2);
  const [fp16, setFp16] = useState<boolean>(true);
  const [seed, setSeed] = useState<number>(42);
  const [modelVersion, setModelVersion] = useState<string>('v1.0.0');

  const [submitting, setSubmitting] = useState(false);
  const [actionMsg, setActionMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const [copiedJobId, setCopiedJobId] = useState<string | null>(null);
  const [pinningId, setPinningId] = useState<string | null>(null);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [mRes, dsRes, jobsRes] = await Promise.all([
        api.getTextModels(),
        api.listDatasets({ datasetType: 'Text' }),
        api.getTrainingJobs('text', 20),
      ]);
      setRegistry(mRes);
      setTextDatasets(dsRes.datasets || []);
      setJobs(jobsRes.jobs || []);
      setEnvStatus(jobsRes.environment || null);
      if (mRes.text_models.length > 0 && !mRes.text_models.some((m) => m.id === selectedModelId)) {
        setSelectedModelId(mRes.text_models[0].id);
      }
      if (!datasetId && dsRes.datasets && dsRes.datasets.length > 0) {
        setDatasetId(dsRes.datasets[0].dataset_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch text models from backend');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const toggleTrainModel = (id: string) => {
    setSelectedTrainModels((prev) =>
      prev.includes(id) ? (prev.length > 1 ? prev.filter((item) => item !== id) : prev) : [...prev, id],
    );
  };

  const handleSubmitTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    setActionMsg(null);
    setSubmitting(true);
    try {
      const lrNum = Number(learningRate);
      if (!Number.isFinite(lrNum) || lrNum <= 0) {
        throw new Error('Learning rate must be a positive number (e.g. 2e-5).');
      }
      const selectedDs = textDatasets.find((d) => d.dataset_id === datasetId);
      const res = await api.submitTextTraining({
        models: selectedTrainModels,
        datasetId: selectedDs?.dataset_id,
        datasetName: selectedDs?.dataset_name,
        epochs,
        batchSize,
        learningRate: lrNum,
        maxLength,
        warmupRatio,
        earlyStoppingPatience: patience,
        fp16,
        randomSeed: seed,
        modelVersion: modelVersion.trim() || 'v1.0.0',
      });
      setActionMsg({
        type: 'ok',
        text: `Training configuration registered (${res.job_id} · status: ${res.status}). ${res.environment_note || ''}`,
      });
      await loadAll();
    } catch (err) {
      setActionMsg({
        type: 'err',
        text: err instanceof Error ? err.message : 'Failed to submit text training configuration',
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handlePinBest = async (modelId?: string) => {
    setActionMsg(null);
    setPinningId(modelId || 'auto');
    try {
      await api.selectBestModel({ modality: 'text', modelId: modelId || null });
      setActionMsg({
        type: 'ok',
        text: modelId
          ? `Pinned '${modelId}' as active best Text Detection model.`
          : 'Recomputed best Text model strictly by Validation Macro F1.',
      });
      await loadAll();
    } catch (err) {
      setActionMsg({
        type: 'err',
        text: err instanceof Error ? err.message : 'Unable to select best text model',
      });
    } finally {
      setPinningId(null);
    }
  };

  const copyCommand = async (job: TrainingJobItem) => {
    try {
      await navigator.clipboard.writeText(job.cli_command);
      setCopiedJobId(job.job_id);
      setTimeout(() => setCopiedJobId(null), 1800);
    } catch {
      // ignore clipboard unavailability
    }
  };

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          {Array.from({ length: 3 }).map((_, idx) => (
            <div
              key={idx}
              className="h-24 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse"
            />
          ))}
        </div>
        <div className="h-72 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
      </div>
    );
  }

  if (error || !registry) {
    return (
      <EmptyNotice
        title="Unable to load Text Models registry"
        description={error || 'Verify the FastAPI / Python backend is reachable.'}
        action={
          <button
            type="button"
            onClick={loadAll}
            className="px-4 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white whitespace-nowrap shrink-0"
          >
            Retry
          </button>
        }
      />
    );
  }

  const models: TextModelEntry[] = registry.text_models;
  const selectedModel = models.find((m) => m.id === selectedModelId) || models[0] || null;
  const displayMetrics = selectedModel?.test_metrics || selectedModel?.validation_metrics || selectedModel?.metrics;
  let selectedMatrix: number[][] | null = null;
  if (displayMetrics?.confusion_matrix_json) {
    try {
      selectedMatrix = JSON.parse(displayMetrics.confusion_matrix_json);
    } catch {
      selectedMatrix = null;
    }
  }

  const fmtMetric = (v: number | null | undefined) => (v != null ? `${(v * 100).toFixed(2)}%` : '—');
  const fmtSec = (v: number | null | undefined) => (v != null ? `${v.toFixed(1)}s` : '—');
  const fmtMs = (v: number | null | undefined) => (v != null ? `${v.toFixed(2)} ms` : '—');

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
            Text Models — NLP Transformers &amp; ML Baseline
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            BERT, RoBERTa, DistilBERT, DeBERTa-v3, and TF-IDF + Logistic Regression. Best model selection strictly uses Validation Macro F1 while held-out Test metrics stay isolated.
          </p>
        </div>
        <div className="flex items-center gap-2 self-start">
          <button
            type="button"
            onClick={() => handlePinBest()}
            disabled={pinningId !== null || registry.trained_count === 0}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            <Award className="w-3.5 h-3.5" />
            Select Best (Val F1)
          </button>
          <button
            type="button"
            onClick={loadAll}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Refresh Registry
          </button>
        </div>
      </div>

      {actionMsg ? (
        <div
          className={`p-3.5 rounded-lg border text-xs ${
            actionMsg.type === 'ok'
              ? 'border-emerald-200 dark:border-emerald-900 bg-emerald-50/70 dark:bg-emerald-950/30 text-emerald-800 dark:text-emerald-300'
              : 'border-rose-200 dark:border-rose-900 bg-rose-50/70 dark:bg-rose-950/30 text-rose-800 dark:text-rose-300'
          }`}
        >
          {actionMsg.text}
        </div>
      ) : null}

      {/* KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Registered Text Models</p>
          <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {registry.total_models}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            4 Transformers · 1 Traditional ML Baseline
          </p>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Trained Checkpoints</p>
          <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {registry.trained_count} / {registry.total_models}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Verified artifacts in <code className="font-mono">backend/checkpoints/text/</code>
          </p>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Best Text Model (Validation Macro F1)</p>
          <p className="mt-2 text-sm font-semibold text-slate-900 dark:text-slate-100 truncate">
            {registry.best_text_model ? registry.best_text_model.name : 'Not evaluated'}
          </p>
          <p className="mt-1 font-mono text-xs tabular-nums text-slate-500 dark:text-slate-400">
            {registry.best_text_model?.validation_metrics?.f1_macro != null
              ? `Val Macro F1: ${(registry.best_text_model.validation_metrics.f1_macro * 100).toFixed(2)}% · ${registry.best_text_model.model_version || 'v1.0.0'}`
              : 'Train & evaluate checkpoints to determine best model'}
          </p>
        </div>
      </div>

      {/* All 5 Models Table */}
      <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/50 text-slate-600 dark:text-slate-400">
                <th className="py-3 px-4 font-semibold">Model Name</th>
                <th className="py-3 px-4 font-semibold">Backbone &amp; Version</th>
                <th className="py-3 px-4 font-semibold">Status</th>
                <th className="py-3 px-4 font-semibold">Dataset</th>
                <th className="py-3 px-4 font-semibold text-right">Val F1</th>
                <th className="py-3 px-4 font-semibold text-right">Test Acc</th>
                <th className="py-3 px-4 font-semibold text-right">Test Prec</th>
                <th className="py-3 px-4 font-semibold text-right">Test Rec</th>
                <th className="py-3 px-4 font-semibold text-right">Test F1</th>
                <th className="py-3 px-4 font-semibold text-right">ROC-AUC</th>
                <th className="py-3 px-4 font-semibold text-right">Train</th>
                <th className="py-3 px-4 font-semibold text-right">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {models.map((m) => {
                const val = m.validation_metrics;
                const tst = m.test_metrics || m.metrics;
                const isBest = registry.best_text_model?.id === m.id;
                return (
                  <tr
                    key={m.id}
                    onClick={() => setSelectedModelId(m.id)}
                    className={`cursor-pointer transition-colors hover:bg-slate-50 dark:hover:bg-slate-800/50 ${
                      selectedModelId === m.id ? 'bg-indigo-50/60 dark:bg-indigo-950/30' : ''
                    }`}
                  >
                    <td className="py-3 px-4">
                      <p className="font-semibold text-slate-900 dark:text-slate-100">
                        {m.name}
                        {isBest ? (
                          <span className="ml-1.5 text-emerald-700 dark:text-emerald-400 font-mono text-[11px]">
                            [BEST]
                          </span>
                        ) : null}
                      </p>
                      <p className="text-slate-500 dark:text-slate-400">{m.model_category}</p>
                    </td>
                    <td className="py-3 px-4">
                      <p className="font-mono text-slate-700 dark:text-slate-300">{m.backbone_id}</p>
                      <p className="font-mono text-slate-500 dark:text-slate-400">
                        {m.model_version || 'v1.0.0'}
                        {m.size_mb != null ? ` · ${m.size_mb.toFixed(1)} MB` : ''}
                      </p>
                    </td>
                    <td className="py-3 px-4">
                      <TextModelStatusText status={m.status} />
                    </td>
                    <td className="py-3 px-4 text-slate-700 dark:text-slate-300">
                      {m.dataset ? (
                        <span className="font-mono">{m.dataset}</span>
                      ) : (
                        <span className="text-slate-400 dark:text-slate-500">Not assigned</span>
                      )}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums font-semibold">
                      {fmtMetric(val?.f1_macro)}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{fmtMetric(tst?.accuracy)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{fmtMetric(tst?.precision_macro)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{fmtMetric(tst?.recall_macro)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums font-semibold">
                      {fmtMetric(tst?.f1_macro)}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{fmtMetric(tst?.roc_auc)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">
                      {fmtSec(val?.train_time_sec ?? tst?.train_time_sec)}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">
                      {fmtMs(tst?.inference_time_ms ?? val?.inference_time_ms)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Charts + Selected Model Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <HorizontalMetricBarChart
          title="Five Text Models — Validation Macro F1 Comparison"
          metricLabel="Validation Macro F1"
          items={models.map((m) => ({
            label: m.name,
            value: m.validation_metrics?.f1_macro ?? m.metrics?.f1_macro ?? null,
            secondary:
              m.test_metrics?.inference_time_ms != null
                ? `${m.test_metrics.inference_time_ms.toFixed(1)} ms`
                : undefined,
          }))}
        />

        <ConfusionMatrixGrid
          title={`Confusion Matrix — ${selectedModel?.name || selectedModelId}${
            displayMetrics?.split ? ` (${displayMetrics.split})` : ''
          }`}
          matrix={selectedMatrix}
        />
      </div>

      {/* Selected Model Record */}
      {selectedModel ? (
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 text-xs space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="font-semibold text-sm text-slate-900 dark:text-slate-100">
                {selectedModel.name} — Model Registry Record
              </h3>
              <p className="text-slate-500 dark:text-slate-400 mt-0.5">{selectedModel.description}</p>
            </div>
            <div className="flex items-center gap-3">
              <TextModelStatusText status={selectedModel.status} />
              {selectedModel.checkpoint_available ? (
                <button
                  type="button"
                  onClick={() => handlePinBest(selectedModel.id)}
                  disabled={pinningId !== null}
                  className="px-3 py-1.5 rounded border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 font-medium whitespace-nowrap shrink-0"
                >
                  Pin as Active Best
                </button>
              ) : null}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 pt-2 border-t border-slate-100 dark:border-slate-800">
            <div>
              <span className="text-slate-500 dark:text-slate-400 block">Architecture</span>
              <span className="font-mono text-slate-800 dark:text-slate-200">{selectedModel.architecture}</span>
            </div>
            <div>
              <span className="text-slate-500 dark:text-slate-400 block">Checkpoint Path</span>
              <span className="font-mono text-slate-800 dark:text-slate-200 break-all">
                {selectedModel.checkpoint_file}
              </span>
            </div>
            <div>
              <span className="text-slate-500 dark:text-slate-400 block">Dataset · Version</span>
              <span className="font-mono text-slate-800 dark:text-slate-200">
                {selectedModel.dataset || 'Not assigned'} · {selectedModel.model_version || 'v1.0.0'}
              </span>
            </div>
            <div>
              <span className="text-slate-500 dark:text-slate-400 block">Parameters · Size</span>
              <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
                {selectedModel.param_count != null ? `${selectedModel.param_count.toLocaleString()} params` : '—'}
                {selectedModel.size_mb != null ? ` · ${selectedModel.size_mb.toFixed(1)} MB` : ''}
              </span>
            </div>
          </div>

          {selectedModel.status === 'Failed' && selectedModel.error_message ? (
            <div className="p-3 rounded border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/30 text-rose-800 dark:text-rose-300 font-mono">
              Failure Reason: {selectedModel.error_message}
            </div>
          ) : null}
        </div>
      ) : null}

      {/* Text Training Configuration & Job Queue */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <form
          onSubmit={handleSubmitTraining}
          className="xl:col-span-5 border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4 text-xs"
        >
          <div>
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Text Training Configuration
            </h3>
            <p className="mt-1 text-slate-500 dark:text-slate-400">
              Configure reproducible hyperparameters and register a GPU training job for VS Code or Google Colab.
            </p>
          </div>

          <div>
            <label className="block font-medium text-slate-700 dark:text-slate-300 mb-1.5">
              Models to Train ({selectedTrainModels.length}/5 selected)
            </label>
            <div className="grid grid-cols-2 gap-2">
              {models.map((m) => (
                <label
                  key={m.id}
                  className="flex items-center gap-2 p-2 rounded border border-slate-200 dark:border-slate-800 cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/50"
                >
                  <input
                    type="checkbox"
                    checked={selectedTrainModels.includes(m.id)}
                    onChange={() => toggleTrainModel(m.id)}
                    className="rounded border-slate-300 text-indigo-600"
                  />
                  <span className="truncate font-medium text-slate-800 dark:text-slate-200">{m.name}</span>
                </label>
              ))}
            </div>
          </div>

          <div>
            <label className="block font-medium text-slate-700 dark:text-slate-300 mb-1">
              Ingested Text Dataset (requires Train &amp; Val splits)
            </label>
            <select
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="w-full px-3 py-2 rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"
            >
              {textDatasets.length === 0 ? (
                <option value="">No Text datasets uploaded yet</option>
              ) : (
                textDatasets.map((ds) => (
                  <option key={ds.dataset_id} value={ds.dataset_id}>
                    {ds.dataset_name} ({ds.valid_samples} samples · REAL {ds.real_count} / FAKE {ds.fake_count})
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
            <div>
              <label className="block text-slate-600 dark:text-slate-400 mb-1">Epochs</label>
              <input
                type="number"
                min={1}
                max={50}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
              />
            </div>
            <div>
              <label className="block text-slate-600 dark:text-slate-400 mb-1">Batch Size</label>
              <input
                type="number"
                min={1}
                max={256}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
              />
            </div>
            <div>
              <label className="block text-slate-600 dark:text-slate-400 mb-1">Learning Rate</label>
              <input
                type="text"
                value={learningRate}
                onChange={(e) => setLearningRate(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
              />
            </div>
            <div>
              <label className="block text-slate-600 dark:text-slate-400 mb-1">Max Seq Len</label>
              <input
                type="number"
                min={32}
                max={512}
                step={32}
                value={maxLength}
                onChange={(e) => setMaxLength(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
              />
            </div>
            <div>
              <label className="block text-slate-600 dark:text-slate-400 mb-1">Warmup Ratio</label>
              <input
                type="number"
                min={0}
                max={0.5}
                step={0.05}
                value={warmupRatio}
                onChange={(e) => setWarmupRatio(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
              />
            </div>
            <div>
              <label className="block text-slate-600 dark:text-slate-400 mb-1">Patience</label>
              <input
                type="number"
                min={1}
                max={10}
                value={patience}
                onChange={(e) => setPatience(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
              />
            </div>
            <div>
              <label className="block text-slate-600 dark:text-slate-400 mb-1">Seed</label>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
              />
            </div>
            <div>
              <label className="block text-slate-600 dark:text-slate-400 mb-1">Version</label>
              <input
                type="text"
                value={modelVersion}
                onChange={(e) => setModelVersion(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
              />
            </div>
            <label className="flex items-center gap-2 pt-5 cursor-pointer">
              <input
                type="checkbox"
                checked={fp16}
                onChange={(e) => setFp16(e.target.checked)}
                className="rounded border-slate-300 text-indigo-600"
              />
              <span className="text-slate-700 dark:text-slate-300">CUDA FP16 AMP</span>
            </label>
          </div>

          <button
            type="submit"
            disabled={submitting || textDatasets.length === 0}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold rounded-md bg-slate-900 dark:bg-indigo-600 text-white hover:bg-slate-800 dark:hover:bg-indigo-500 disabled:opacity-50 whitespace-nowrap"
          >
            <Play className="w-3.5 h-3.5" />
            {submitting ? 'Registering Configuration...' : 'Register Text Training Job'}
          </button>
        </form>

        <div className="xl:col-span-7 border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Persisted Text Training Jobs &amp; GPU Commands
              </h3>
              <p className="mt-0.5 text-slate-500 dark:text-slate-400">
                Runtime Check:{' '}
                <span className="font-mono">
                  {envStatus?.text_training_ready
                    ? 'PyTorch + Transformers ready'
                    : 'Sandbox only (run generated CLI in VS Code / Colab GPU)'}
                </span>
              </p>
            </div>
            <span className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
              {jobs.length} job(s)
            </span>
          </div>

          {jobs.length === 0 ? (
            <EmptyNotice
              title="No text training configurations registered yet"
              description="Select an ingested Text dataset and submit the training form to save a reproducible hyperparameter configuration and executable VS Code / Colab command."
            />
          ) : (
            <div className="space-y-3 max-h-[420px] overflow-y-auto pr-1">
              {jobs.map((job) => (
                <div
                  key={job.job_id}
                  className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                      {job.job_id} · {job.dataset_name || 'unassigned'}
                    </div>
                    <div className="font-mono text-slate-600 dark:text-slate-400">
                      {job.status} · {new Date(job.created_at).toLocaleString()}
                    </div>
                  </div>
                  <div className="text-slate-600 dark:text-slate-400">
                    Models: <span className="font-mono">{job.model_ids.join(', ')}</span> · Epochs:{' '}
                    <span className="font-mono tabular-nums">{String(job.config.epochs ?? '—')}</span> · Batch:{' '}
                    <span className="font-mono tabular-nums">{String(job.config.batch_size ?? '—')}</span> · LR:{' '}
                    <span className="font-mono tabular-nums">{String(job.config.learning_rate ?? '—')}</span>
                  </div>
                  <div className="flex items-start justify-between gap-2 p-2.5 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                    <code className="font-mono text-[11px] text-slate-800 dark:text-slate-200 break-all flex items-start gap-1.5">
                      <Terminal className="w-3.5 h-3.5 shrink-0 mt-0.5 text-slate-400" />
                      <span>{job.cli_command}</span>
                    </code>
                    <button
                      type="button"
                      onClick={() => copyCommand(job)}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
                    >
                      {copiedJobId === job.job_id ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                      {copiedJobId === job.job_id ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                  {job.environment_note ? (
                    <p className="text-[11px] text-slate-500 dark:text-slate-400">{job.environment_note}</p>
                  ) : null}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
