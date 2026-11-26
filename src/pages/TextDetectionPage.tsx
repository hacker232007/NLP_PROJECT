import { useEffect, useState } from 'react';
import { AlertCircle, Loader2, Trash2, Type } from 'lucide-react';
import { api } from '../api/client';
import { VerdictText } from '../components/StatusText';
import type { TextDetectionResponse, TextModelsResponse } from '../types';

export function TextDetectionPage() {
  const [text, setText] = useState('');
  const [selectedModelId, setSelectedModelId] = useState('');
  const [includeExplainability, setIncludeExplainability] = useState(true);
  const [includeGemini, setIncludeGemini] = useState(true);
  const [registry, setRegistry] = useState<TextModelsResponse | null>(null);
  const [registryError, setRegistryError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TextDetectionResponse | null>(null);

  useEffect(() => {
    api
      .getTextModels()
      .then((res) => {
        setRegistry(res);
        setRegistryError(null);
      })
      .catch((err) => {
        setRegistryError(err instanceof Error ? err.message : 'Unable to fetch NLP model registry');
      });
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!text.trim() || text.trim().length < 3) {
      setError('Enter news text, claim, or article excerpt before running Text Detection.');
      return;
    }
    setSubmitting(true);
    try {
      const resp = await api.detectText({
        text,
        modelId: selectedModelId || undefined,
        includeExplainability,
        includeGemini,
      });
      setResult(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Text detection failed');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
          Text Detection — Fake Content Verification
        </h2>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Primary Function 1: Classify input text as REAL or FAKE using the best trained NLP model selected from BERT, RoBERTa, DistilBERT, DeBERTa-v3, and TF-IDF + Logistic Regression.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4">
          <div className="flex items-center justify-between">
            <label htmlFor="text-input" className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Text Input
            </label>
            {text ? (
              <button
                type="button"
                onClick={() => {
                  setText('');
                  setResult(null);
                  setError(null);
                }}
                className="inline-flex items-center gap-1 text-xs text-rose-600 hover:text-rose-700"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear Text
              </button>
            ) : null}
          </div>

          <textarea
            id="text-input"
            rows={9}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste article text, headline, social media post, or claim to verify..."
            className="w-full px-3.5 py-2.5 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />

          <div className="flex items-center justify-between text-xs font-mono text-slate-500 dark:text-slate-400">
            <span>Characters: {text.length}</span>
            <span>Words: {text.trim() ? text.trim().split(/\s+/).length : 0}</span>
          </div>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4 h-fit">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">NLP Pipeline Selection</h3>

          <div className="p-3 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 text-xs space-y-1">
            <p className="text-slate-500 dark:text-slate-400">Active Best NLP Model</p>
            <p className="font-semibold text-slate-900 dark:text-slate-100">
              {registry?.best_text_model ? registry.best_text_model.name : 'No trained NLP checkpoint ready'}
            </p>
            <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              {registryError
                ? registryError
                : registry
                  ? `${registry.trained_count}/${registry.total_models} text checkpoints trained`
                  : 'Checking backend...'}
            </p>
          </div>

          <div>
            <label htmlFor="nlp-model-select" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
              Classifier Selection (Optional Override)
            </label>
            <select
              id="nlp-model-select"
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              <option value="">
                Auto — Best Trained Model ({registry?.best_text_model?.name || 'Highest Macro F1'})
              </option>
              {(registry?.text_models || []).map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.status})
                </option>
              ))}
            </select>
          </div>

          <label className="flex items-start gap-2.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={includeExplainability}
              onChange={(e) => setIncludeExplainability(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 dark:border-slate-700"
            />
            <span>Compute token-level feature attribution on trained checkpoint</span>
          </label>

          <label className="flex items-start gap-2.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={includeGemini}
              onChange={(e) => setIncludeGemini(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 dark:border-slate-700"
            />
            <span>Generate Gemini evidence summary (only when trained NLP prediction succeeds)</span>
          </label>

          {error ? (
            <div className="p-3 rounded-md border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 text-xs text-rose-800 dark:text-rose-300 flex items-start gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          ) : null}

          <button
            type="submit"
            disabled={submitting}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium rounded-md bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-60 transition-colors"
          >
            {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Type className="w-4 h-4" />}
            {submitting ? 'Running Python NLP Model...' : 'Run Text Detection'}
          </button>
        </div>
      </form>

      {/* Output Panel */}
      {result ? (
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-6 bg-white dark:bg-slate-900 space-y-5">
          {result.status !== 'ok' ? (
            <div className="p-4 rounded-md border border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/30 text-xs text-amber-900 dark:text-amber-200 space-y-2">
              <p className="font-semibold">
                Text Detection Unavailable ({result.status})
              </p>
              <p>{result.message || 'Trained NLP checkpoint and FastAPI backend are required.'}</p>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-4">
                <div>
                  <p className="text-xs font-mono text-slate-500 dark:text-slate-400">
                    Detection ID: {result.detection_id} · Selected Model: {result.selected_model?.name}
                    {result.selected_model?.inference_time_ms != null
                      ? ` · ${result.selected_model.inference_time_ms.toFixed(1)} ms`
                      : ''}
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-4">
                    <VerdictText verdict={result.prediction} />
                    <span className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
                      Confidence: {result.confidence !== null ? `${(result.confidence * 100).toFixed(2)}%` : '—'}
                    </span>
                    <span className="text-xs font-mono text-slate-600 dark:text-slate-400">
                      Risk Level: {result.risk_level || '—'}
                    </span>
                  </div>
                </div>
                {result.probabilities ? (
                  <div className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
                    P(REAL)={(result.probabilities.REAL * 100).toFixed(2)}% · P(FAKE)=
                    {(result.probabilities.FAKE * 100).toFixed(2)}%
                  </div>
                ) : null}
              </div>

              {result.selected_model?.selection_reason ? (
                <p className="text-xs text-slate-600 dark:text-slate-400">{result.selected_model.selection_reason}</p>
              ) : null}

              {result.text_xai?.status === 'ok' && result.text_xai.tokens.length > 0 ? (
                <div className="space-y-2">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Token-Level Attribution ({result.text_xai.method})
                  </h3>
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2 text-xs">
                    {result.text_xai.tokens.map((tok, i) => (
                      <div
                        key={i}
                        className="flex items-center justify-between px-3 py-2 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 font-mono"
                      >
                        <span className="truncate font-medium text-slate-800 dark:text-slate-200">{tok.token}</span>
                        <span
                          className={
                            tok.direction === 'FAKE'
                              ? 'text-rose-700 dark:text-rose-400'
                              : 'text-emerald-700 dark:text-emerald-400'
                          }
                        >
                          {tok.direction} ({tok.importance >= 0 ? `+${tok.importance}` : tok.importance})
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ) : result.text_xai?.message ? (
                <p className="text-xs text-amber-700 dark:text-amber-400">{result.text_xai.message}</p>
              ) : null}

              {result.gemini_explanation?.summary ? (
                <div className="pt-3 border-t border-slate-100 dark:border-slate-800 text-xs space-y-1">
                  <p className="font-semibold text-slate-900 dark:text-slate-100">Grounded Gemini Summary</p>
                  <p className="text-slate-700 dark:text-slate-300 whitespace-pre-wrap leading-relaxed">
                    {result.gemini_explanation.summary}
                  </p>
                </div>
              ) : result.gemini_explanation?.message ? (
                <p className="pt-3 border-t border-slate-100 dark:border-slate-800 text-xs text-amber-700 dark:text-amber-400">
                  {result.gemini_explanation.message}
                </p>
              ) : null}
            </>
          )}
        </div>
      ) : null}
    </div>
  );
}
