import { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Loader2, Play, RefreshCw } from 'lucide-react';
import { api } from '../api/client';
import { EmptyNotice } from '../components/StatusText';
import type { ExperimentItem } from '../types';

export function ExperimentsPage() {
  const [experiments, setExperiments] = useState<ExperimentItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [runningKey, setRunningKey] = useState<string | null>(null);
  const [runFeedback, setRunFeedback] = useState<{ key: string; message: string; ok: boolean } | null>(null);

  const loadExperiments = async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const res = await api.getExperiments();
      setExperiments(res.experiments || []);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Unable to fetch experiment catalog');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadExperiments();
  }, []);

  const handleRun = async (key: string) => {
    setRunFeedback(null);
    setRunningKey(key);
    try {
      const res = await api.runExperiment(key);
      setRunFeedback({
        key,
        message: String(res.message || res.status || 'Experiment checked.'),
        ok: res.status === 'ready_for_execution' || res.status === 'completed',
      });
      await loadExperiments();
    } catch (err) {
      setRunFeedback({
        key,
        message: err instanceof Error ? err.message : 'Unable to start experiment',
        ok: false,
      });
    } finally {
      setRunningKey(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
            Experiment Center — Model &amp; Fusion Benchmarks
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Reproducible Python evaluations comparing Text NLP models, the four CNN image detectors (XceptionNet, EfficientNet-B0, ResNet-50, DenseNet-121), Early/Late Multimodal Fusion, and Grad-CAM faithfulness.
          </p>
        </div>
        <button
          type="button"
          onClick={loadExperiments}
          disabled={loading}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap shrink-0 self-start"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          Re-check Prerequisites
        </button>
      </div>

      {runFeedback ? (
        <div
          className={`p-4 rounded-lg border text-xs flex items-start gap-2.5 ${
            runFeedback.ok
              ? 'border-emerald-200 dark:border-emerald-900 bg-emerald-50 dark:bg-emerald-950/40 text-emerald-900 dark:text-emerald-200'
              : 'border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/40 text-amber-900 dark:text-amber-200'
          }`}
        >
          {runFeedback.ok ? <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" /> : <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />}
          <span>{runFeedback.message}</span>
        </div>
      ) : null}

      {loadError ? (
        <EmptyNotice
          title="Unable to load experiments"
          description={loadError}
          action={
            <button
              type="button"
              onClick={loadExperiments}
              className="px-4 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white"
            >
              Retry
            </button>
          }
        />
      ) : loading ? (
        <div className="space-y-4">
          {Array.from({ length: 3 }).map((_, i) => (
            <div key={i} className="h-32 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
          ))}
        </div>
      ) : (
        <div className="space-y-4">
          {experiments.map((exp) => (
            <div
              key={exp.key}
              className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-3"
            >
              <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-4">
                <div className="space-y-1 max-w-3xl">
                  <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">{exp.title}</h3>
                  <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">{exp.description}</p>
                </div>

                <button
                  type="button"
                  disabled={runningKey === exp.key}
                  onClick={() => handleRun(exp.key)}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white hover:bg-slate-800 dark:hover:bg-indigo-700 disabled:opacity-60 whitespace-nowrap shrink-0 self-start"
                >
                  {runningKey === exp.key ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Play className="w-3.5 h-3.5" />
                  )}
                  {runningKey === exp.key ? 'Checking...' : 'Run Experiment'}
                </button>
              </div>

              <div className="pt-3 border-t border-slate-100 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3 text-xs">
                <div className="flex flex-wrap items-center gap-4 text-slate-600 dark:text-slate-400">
                  <span>
                    Prerequisites:{' '}
                    <strong className={exp.prerequisites_met ? 'text-emerald-700 dark:text-emerald-400' : 'text-amber-700 dark:text-amber-400'}>
                      {exp.prerequisites_met ? 'Ready' : 'Missing'}
                    </strong>
                  </span>
                  {exp.missing_prerequisites.length > 0 ? (
                    <span>Missing: {exp.missing_prerequisites.join(' · ')}</span>
                  ) : null}
                </div>
                <span className="font-mono text-slate-500 dark:text-slate-400">
                  Last run: {exp.last_run ? `${exp.last_run.status} (${exp.last_run.run_at})` : 'Not run yet'}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
