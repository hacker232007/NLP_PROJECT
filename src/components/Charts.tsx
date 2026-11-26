import { EmptyNotice } from './StatusText';

export function DistributionBars({
  title,
  data,
  emptyMessage = 'No records ingested yet.',
}: {
  title: string;
  data: Record<string, number>;
  emptyMessage?: string;
}) {
  const entries = Object.entries(data).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((acc, [, v]) => acc + v, 0);

  return (
    <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900">
      <div className="flex items-baseline justify-between mb-4">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">{title}</h3>
        <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
          n = {total}
        </span>
      </div>
      {entries.length === 0 ? (
        <p className="text-xs text-slate-500 dark:text-slate-400 py-4">{emptyMessage}</p>
      ) : (
        <div className="space-y-3">
          {entries.map(([label, count]) => {
            const pct = total > 0 ? (count / total) * 100 : 0;
            return (
              <div key={label} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-700 dark:text-slate-300 truncate max-w-[65%]">{label}</span>
                  <span className="font-mono tabular-nums text-slate-600 dark:text-slate-400">
                    {count} ({pct.toFixed(1)}%)
                  </span>
                </div>
                <div className="h-2 w-full rounded bg-slate-100 dark:bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-indigo-600 dark:bg-indigo-500 rounded transition-all duration-300"
                    style={{ width: `${Math.max(pct, 2)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function HorizontalMetricBarChart({
  title,
  items,
  metricLabel = 'Macro F1',
}: {
  title: string;
  items: Array<{ label: string; value: number | null; secondary?: string }>;
  metricLabel?: string;
}) {
  const validItems = items.filter((item) => item.value !== null);

  return (
    <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900">
      <div className="flex items-baseline justify-between mb-4">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">{title}</h3>
        <span className="text-xs text-slate-500 dark:text-slate-400">{metricLabel}</span>
      </div>
      {validItems.length === 0 ? (
        <EmptyNotice
          title="No computed evaluation metrics"
          description="Train models in Python and run evaluation on the held-out test split to populate verified comparison charts."
        />
      ) : (
        <div className="space-y-3">
          {items.map((item) => {
            const val = item.value;
            const pct = val !== null ? Math.min(100, Math.max(0, val * 100)) : 0;
            return (
              <div key={item.label} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-800 dark:text-slate-200">{item.label}</span>
                  <span className="font-mono tabular-nums text-slate-600 dark:text-slate-400">
                    {val !== null ? `${(val * 100).toFixed(2)}%` : 'Not evaluated'}
                    {item.secondary ? ` · ${item.secondary}` : ''}
                  </span>
                </div>
                <div className="h-2.5 w-full rounded bg-slate-100 dark:bg-slate-800 overflow-hidden">
                  {val !== null ? (
                    <div className="h-full bg-indigo-600 dark:bg-indigo-500 rounded" style={{ width: `${pct}%` }} />
                  ) : null}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function ConfusionMatrixGrid({
  title,
  matrix,
}: {
  title: string;
  matrix: number[][] | null;
}) {
  return (
    <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900">
      <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-3">{title}</h3>
      {!matrix || matrix.length !== 2 ? (
        <p className="text-xs text-slate-500 dark:text-slate-400 py-6 text-center">
          Confusion matrix unavailable until checkpoint evaluation completes.
        </p>
      ) : (
        <div className="grid grid-cols-3 gap-2 text-xs text-center font-mono tabular-nums max-w-xs mx-auto">
          <div />
          <div className="text-slate-500 dark:text-slate-400 py-1">Pred REAL</div>
          <div className="text-slate-500 dark:text-slate-400 py-1">Pred FAKE</div>

          <div className="text-slate-500 dark:text-slate-400 flex items-center justify-end pr-2">True REAL</div>
          <div className="p-3 rounded border border-emerald-200 dark:border-emerald-900 bg-emerald-50 dark:bg-emerald-950/40 font-semibold text-emerald-800 dark:text-emerald-300">
            {matrix[0][0]}
          </div>
          <div className="p-3 rounded border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 text-rose-800 dark:text-rose-300">
            {matrix[0][1]}
          </div>

          <div className="text-slate-500 dark:text-slate-400 flex items-center justify-end pr-2">True FAKE</div>
          <div className="p-3 rounded border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 text-rose-800 dark:text-rose-300">
            {matrix[1][0]}
          </div>
          <div className="p-3 rounded border border-emerald-200 dark:border-emerald-900 bg-emerald-50 dark:bg-emerald-950/40 font-semibold text-emerald-800 dark:text-emerald-300">
            {matrix[1][1]}
          </div>
        </div>
      )}
    </div>
  );
}
