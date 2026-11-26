import { AlertTriangle, CheckCircle2, HelpCircle, Loader2, MinusCircle, ShieldAlert, XCircle } from 'lucide-react';
import type { TextModelStatus } from '../types';

export function CheckpointStatusText({ available }: { available: boolean }) {
  if (available) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-700 dark:text-emerald-400 whitespace-nowrap">
        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
        Checkpoint ready
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-amber-700 dark:text-amber-400 whitespace-nowrap">
      <MinusCircle className="w-3.5 h-3.5 shrink-0" />
      Model not trained
    </span>
  );
}

export function TextModelStatusText({ status }: { status: TextModelStatus | string }) {
  if (status === 'Trained') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-700 dark:text-emerald-400 whitespace-nowrap">
        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
        Trained
      </span>
    );
  }
  if (status === 'Training') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-700 dark:text-indigo-400 whitespace-nowrap">
        <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" />
        Training
      </span>
    );
  }
  if (status === 'Configured') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-sky-700 dark:text-sky-400 whitespace-nowrap">
        <Loader2 className="w-3.5 h-3.5 shrink-0" />
        Configured
      </span>
    );
  }
  if (status === 'Failed') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-rose-700 dark:text-rose-400 whitespace-nowrap">
        <XCircle className="w-3.5 h-3.5 shrink-0" />
        Failed
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-amber-700 dark:text-amber-400 whitespace-nowrap">
      <MinusCircle className="w-3.5 h-3.5 shrink-0" />
      Not Trained
    </span>
  );
}

export function VerdictText({ verdict }: { verdict: string | null | undefined }) {
  const normalized = (verdict || 'UNCERTAIN').toUpperCase();
  if (normalized === 'REAL') {
    return (
      <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-emerald-700 dark:text-emerald-400 whitespace-nowrap">
        <CheckCircle2 className="w-4 h-4 shrink-0" />
        REAL
      </span>
    );
  }
  if (normalized === 'FAKE') {
    return (
      <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-rose-700 dark:text-rose-400 whitespace-nowrap">
        <ShieldAlert className="w-4 h-4 shrink-0" />
        FAKE
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-amber-700 dark:text-amber-400 whitespace-nowrap">
      <HelpCircle className="w-4 h-4 shrink-0" />
      UNCERTAIN
    </span>
  );
}

export function EmptyNotice({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="border border-dashed border-slate-300 dark:border-slate-700 rounded-lg p-6 text-center bg-slate-50/60 dark:bg-slate-900/40">
      <AlertTriangle className="w-5 h-5 mx-auto mb-2 text-slate-400 dark:text-slate-500" />
      <p className="text-sm font-semibold text-slate-800 dark:text-slate-200">{title}</p>
      <p className="mt-1 text-xs text-slate-600 dark:text-slate-400 max-w-xl mx-auto leading-relaxed">{description}</p>
      {action ? <div className="mt-4 flex justify-center">{action}</div> : null}
    </div>
  );
}
