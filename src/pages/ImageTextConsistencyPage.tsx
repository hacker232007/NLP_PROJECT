import { useState } from 'react';
import { AlertCircle, CheckCircle2, Image as ImageIcon, Loader2, Trash2, Upload } from 'lucide-react';
import { api } from '../api/client';

interface ConsistencyResult {
  analysis_id: string;
  status: string;
  prediction: 'MATCH' | 'MISMATCH';
  probabilities: {
    match: number;
    mismatch: number;
  };
  threshold: number;
  clip_similarity: number;
  model: string;
  device: string;
  limitation: string;
}

export function ImageTextConsistencyPage() {
  const [text, setText] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<ConsistencyResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = (selected?: File) => {
    setError(null);
    setResult(null);
    if (!selected) return;

    if (!['image/jpeg', 'image/png', 'image/webp'].includes(selected.type)) {
      setError('Please upload a JPG, JPEG, PNG, or WEBP image.');
      return;
    }

    if (selected.size > 10 * 1024 * 1024) {
      setError('Image size must not exceed 10 MB.');
      return;
    }

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResult(null);

    if (text.trim().length < 3) {
      setError('Enter at least 3 characters of associated text.');
      return;
    }

    if (!file) {
      setError('Please upload an image first.');
      return;
    }

    setLoading(true);
    try {
      const response = await api.detectConsistency(text.trim(), file);
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Consistency analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  const clearImage = () => {
    if (preview) URL.revokeObjectURL(preview);
    setPreview(null);
    setFile(null);
    setResult(null);
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
          Image-Text Consistency Analysis
        </h2>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Independently checks whether an uploaded image semantically corresponds to its accompanying caption or text using CLIP embeddings and a trained consistency classifier.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-5">
          <section className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-3">
            <label htmlFor="consistency-text" className="block text-sm font-semibold">
              1. Associated Text / Caption
            </label>
            <textarea
              id="consistency-text"
              rows={5}
              maxLength={10000}
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                setResult(null);
              }}
              placeholder="Enter the caption or text associated with the image..."
              className="w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
            <p className="text-xs text-slate-500 dark:text-slate-400 text-right">
              {text.length}/10000 characters
            </p>
          </section>

          <section className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-3">
            <div className="flex justify-between items-center">
              <h3 className="text-sm font-semibold">2. Upload Associated Image</h3>
              {file && (
                <button type="button" onClick={clearImage} className="inline-flex items-center gap-1 text-xs text-rose-600">
                  <Trash2 className="w-3.5 h-3.5" /> Remove
                </button>
              )}
            </div>

            {preview ? (
              <div className="space-y-2">
                <div className="max-h-80 flex items-center justify-center overflow-hidden rounded-md bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 p-2">
                  <img src={preview} alt="Selected image preview" className="max-h-72 max-w-full object-contain" />
                </div>
                <p className="text-xs text-slate-500 font-mono">{file?.name}</p>
              </div>
            ) : (
              <label className="flex flex-col items-center justify-center gap-2 rounded-md border border-dashed border-slate-300 dark:border-slate-700 p-10 cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/40">
                <Upload className="w-8 h-8 text-slate-400" />
                <span className="text-sm font-medium">Choose an image to analyse</span>
                <span className="text-xs text-slate-500">JPG, JPEG, PNG or WEBP · Maximum 10 MB</span>
                <input
                  type="file"
                  accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                  className="sr-only"
                  onChange={(e) => handleFile(e.target.files?.[0])}
                />
              </label>
            )}
          </section>
        </div>

        <aside className="h-fit rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-4">
          <h3 className="text-sm font-semibold">Consistency Model</h3>
          <div className="rounded-md bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 p-3 space-y-2 text-xs">
            <p><span className="text-slate-500">Image encoder:</span> CLIP ViT-B-32</p>
            <p><span className="text-slate-500">Classifier:</span> Consistency MLP</p>
            <p><span className="text-slate-500">Output:</span> MATCH / MISMATCH</p>
            <p><span className="text-slate-500">Threshold:</span> 0.50</p>
          </div>

          <button
            type="submit"
            disabled={loading || !file || text.trim().length < 3}
            className="w-full flex items-center justify-center gap-2 rounded-md bg-indigo-600 px-4 py-3 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <ImageIcon className="w-4 h-4" />}
            {loading ? 'Analysing...' : 'Analyse Consistency'}
          </button>

          <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
            This model checks semantic correspondence only. It does not establish whether a claim is factually true or an image is authentic.
          </p>
        </aside>
      </form>

      {error && (
        <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/30 p-4 text-sm text-rose-700 dark:text-rose-300">
          <AlertCircle className="w-5 h-5 shrink-0" /> {error}
        </div>
      )}

      {result && (
        <section className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-5">
          <div className="flex items-center gap-3">
            {result.prediction === 'MATCH'
              ? <CheckCircle2 className="w-8 h-8 text-emerald-500" />
              : <AlertCircle className="w-8 h-8 text-rose-500" />}
            <div>
              <p className="text-xs text-slate-500">Consistency Verdict</p>
              <h3 className={`text-2xl font-bold ${result.prediction === 'MATCH' ? 'text-emerald-600' : 'text-rose-600'}`}>
                {result.prediction}
              </h3>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="rounded-md bg-slate-50 dark:bg-slate-950 p-4">
              <p className="text-xs text-slate-500">Match Probability</p>
              <p className="mt-1 text-xl font-bold">{(result.probabilities.match * 100).toFixed(2)}%</p>
            </div>
            <div className="rounded-md bg-slate-50 dark:bg-slate-950 p-4">
              <p className="text-xs text-slate-500">Mismatch Probability</p>
              <p className="mt-1 text-xl font-bold">{(result.probabilities.mismatch * 100).toFixed(2)}%</p>
            </div>
            <div className="rounded-md bg-slate-50 dark:bg-slate-950 p-4">
              <p className="text-xs text-slate-500">CLIP Similarity</p>
              <p className="mt-1 text-xl font-bold">{result.clip_similarity.toFixed(4)}</p>
            </div>
          </div>

          <div className="border-t border-slate-200 dark:border-slate-800 pt-4 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs text-slate-500">
            <p>Model: <span className="text-slate-800 dark:text-slate-200">{result.model}</span></p>
            <p>Device: <span className="text-slate-800 dark:text-slate-200">{result.device}</span></p>
            <p>Threshold: <span className="text-slate-800 dark:text-slate-200">{result.threshold}</span></p>
            <p>Analysis ID: <span className="font-mono text-slate-800 dark:text-slate-200">{result.analysis_id}</span></p>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400">{result.limitation}</p>
        </section>
      )}
    </div>
  );
}
