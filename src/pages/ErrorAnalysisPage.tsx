import { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { api } from '../api/client';
import { EmptyNotice, VerdictText } from '../components/StatusText';
import type { ErrorCaseItem } from '../types';

const ERROR_CATEGORIES = [
  'All',
  'Compression artifacts',
  'Low sharpness / blur',
  'Failed face crop',
  'Blending boundary',
  'Unseen generator',
  'Lighting mismatch',
  'Occlusion',
];

export function ErrorAnalysisPage() {
  const [cases, setCases] = useState<ErrorCaseItem[]>([]);
  const [minTarget, setMinTarget] = useState(15);
  const [filter, setFilter] = useState('All');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadCases = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getErrorAnalysis();
      setCases(res.cases || []);
      setMinTarget(res.minimum_target || 15);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load qualitative error analysis');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadCases();
  }, []);

  const filtered = filter === 'All' ? cases : cases.filter((c) => c.error_category.toLowerCase().includes(filter.toLowerCase()));

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
            Qualitative Image Error Analysis
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Inspection of misclassified and uncertain deepfake images across compression artifacts, failed face detection, blur, and unseen generators.
          </p>
        </div>
        <div className="flex items-center gap-3 shrink-0">
          <span className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
            Logged: {cases.length} / {minTarget} target cases
          </span>
          <button
            type="button"
            onClick={loadCases}
            disabled={loading}
            className="inline-flex items-center gap-2 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5 p-1 bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg">
        {ERROR_CATEGORIES.map((cat) => (
          <button
            key={cat}
            type="button"
            onClick={() => setFilter(cat)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              filter === cat
                ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100 shadow-sm'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
            }`}
          >
            {cat}
          </button>
        ))}
      </div>

      {error ? (
        <EmptyNotice
          title="Unable to fetch error analysis"
          description={error}
          action={
            <button
              type="button"
              onClick={loadCases}
              className="px-4 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white"
            >
              Retry
            </button>
          }
        />
      ) : loading ? (
        <div className="h-48 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
      ) : filtered.length === 0 ? (
        <EmptyNotice
          title="No genuine image error cases recorded yet"
          description="Genuine misclassifications and difficult test images are logged automatically by Experiment 5 after evaluating trained Python vision models on the held-out test set."
        />
      ) : (
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/50 text-slate-600 dark:text-slate-400">
                  <th className="py-3 px-4 font-semibold">Sample ID</th>
                  <th className="py-3 px-4 font-semibold">Ground Truth</th>
                  <th className="py-3 px-4 font-semibold">Xception / EffNet / ResNet / DenseNet</th>
                  <th className="py-3 px-4 font-semibold text-right">Conf</th>
                  <th className="py-3 px-4 font-semibold">Error Category</th>
                  <th className="py-3 px-4 font-semibold">Failure Explanation &amp; Improvement</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {filtered.map((item) => (
                  <tr key={item.id} className="align-top">
                    <td className="py-3 px-4 font-mono">{item.sample_id}</td>
                    <td className="py-3 px-4">
                      <VerdictText verdict={item.ground_truth} />
                    </td>
                    <td className="py-3 px-4 font-mono">
                      {item.xception_prediction || '—'} / {item.efficientnet_prediction || '—'} /{' '}
                      {item.resnet_prediction || '—'} / {item.densenet_prediction || '—'}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">
                      {item.confidence != null ? `${(item.confidence * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-3 px-4 font-medium">{item.error_category}</td>
                    <td className="py-3 px-4 max-w-md space-y-1 text-slate-600 dark:text-slate-400">
                      <p>{item.failure_explanation}</p>
                      {item.possible_improvement ? (
                        <p className="text-slate-500">Improvement: {item.possible_improvement}</p>
                      ) : null}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
