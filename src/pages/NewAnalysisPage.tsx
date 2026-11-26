import { useEffect, useState } from 'react';
import { AlertCircle, Download, Image as ImageIcon, Loader2, Printer, ScanEye, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import { VerdictText } from '../components/StatusText';
import type { CheckpointsSummary, ImageAnalysisResponse } from '../types';

export function ImageAnalysisPage({
  onAnalysisComplete,
}: {
  onAnalysisComplete: (result: ImageAnalysisResponse) => void;
}) {
  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const [imageName, setImageName] = useState<string | null>(null);
  const [useFaceCrop, setUseFaceCrop] = useState(true);
  const [includeGradcam, setIncludeGradcam] = useState(true);
  const [gradcamModelId, setGradcamModelId] = useState('efficientnet_b0');
  const [includeGemini, setIncludeGemini] = useState(true);
  const [models, setModels] = useState<CheckpointsSummary | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ImageAnalysisResponse | null>(null);

  useEffect(() => {
    api
      .getModels()
      .then((res) => {
        setModels(res);
        setModelsError(null);
      })
      .catch((err) => {
        setModelsError(err instanceof Error ? err.message : 'Unable to fetch CNN checkpoints');
      });
  }, []);

  const handleImageFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    setError(null);
    setResult(null);
    const file = e.target.files?.[0];
    if (!file) return;
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      setError('Unsupported image format. Upload JPG, JPEG, PNG, or WEBP.');
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      setError('Image exceeds 25 MB limit.');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      setImageBase64(String(reader.result));
      setImageName(file.name);
    };
    reader.readAsDataURL(file);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!imageBase64 || !imageName) {
      setError('Upload an image (.jpg, .jpeg, .png, .webp) before running detection.');
      return;
    }
    setSubmitting(true);
    try {
      const resp = await api.analyzeImage({
        imageBase64,
        imageName,
        useFaceCrop,
        includeGradcam,
        gradcamModelId,
        includeGemini,
      });
      setResult(resp);
      onAnalysisComplete(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Image analysis failed');
    } finally {
      setSubmitting(false);
    }
  };

  const downloadAnalysisReport = () => {
    if (!result) return;
    const reportPayload = {
      generated_at: new Date().toISOString(),
      image_filename: imageName,
      ...result,
    };
    const blob = new Blob([JSON.stringify(reportPayload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `truthlens_image_analysis_${result.analysis_id}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 no-print">
        <div>
          <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
            Image Detection — CNN Deepfake Verification
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Primary Function 2: Upload an image to classify it as REAL or FAKE using the best trained CNN model selected across XceptionNet, EfficientNet-B0, ResNet-50, and DenseNet-121, paired with Grad-CAM heatmaps.
          </p>
        </div>
        {result ? (
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={downloadAnalysisReport}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              Download Report
            </button>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
            >
              <Printer className="w-3.5 h-3.5" />
              Print / PDF
            </button>
          </div>
        ) : null}
      </div>

      <form onSubmit={handleSubmit} className="grid grid-cols-1 lg:grid-cols-3 gap-6 no-print">
        <div className="lg:col-span-2 border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Image Upload &amp; Preview</h3>
            {imageBase64 ? (
              <button
                type="button"
                onClick={() => {
                  setImageBase64(null);
                  setImageName(null);
                  setResult(null);
                }}
                className="inline-flex items-center gap-1 text-xs text-rose-600 hover:text-rose-700"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear Image
              </button>
            ) : null}
          </div>

          {imageBase64 ? (
            <div className="space-y-3">
              <div className="border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden bg-slate-50 dark:bg-slate-950 flex items-center justify-center max-h-80">
                <img
                  src={imageBase64}
                  alt="Uploaded candidate image for deepfake analysis"
                  className="max-h-80 w-auto object-contain"
                />
              </div>
              <p className="text-xs font-mono text-slate-500 dark:text-slate-400">
                Selected file: {imageName}
              </p>
            </div>
          ) : (
            <label className="flex flex-col items-center justify-center border border-dashed border-slate-300 dark:border-slate-700 rounded-md p-12 cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/40 transition-colors">
              <ImageIcon className="w-8 h-8 text-slate-400 mb-3" />
              <span className="text-sm font-medium text-slate-800 dark:text-slate-200">
                Choose JPG, JPEG, PNG, or WEBP image
              </span>
              <span className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Validated in Python before inference (max 25 MB)
              </span>
              <input
                type="file"
                accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                onChange={handleImageFile}
                className="sr-only"
              />
            </label>
          )}
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4 h-fit">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Detection Pipeline Options</h3>

          <div className="p-3 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 text-xs space-y-1">
            <p className="text-slate-500 dark:text-slate-400">CNN Checkpoint Readiness</p>
            <p className="font-mono text-[11px] text-slate-800 dark:text-slate-200">
              {modelsError
                ? modelsError
                : models
                  ? `${models.trained_count}/${models.total_models} CNN checkpoints ready`
                  : 'Checking backend...'}
            </p>
          </div>

          <label className="flex items-start gap-2.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={useFaceCrop}
              onChange={(e) => setUseFaceCrop(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 dark:border-slate-700"
            />
            <span>Run OpenCV face detection &amp; margin-expanded face cropping before inference</span>
          </label>

          <label className="flex items-start gap-2.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={includeGradcam}
              onChange={(e) => setIncludeGradcam(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 dark:border-slate-700"
            />
            <span>Compute Grad-CAM spatial heatmap &amp; suspicious region overlay</span>
          </label>

          <div>
            <label htmlFor="cam-model" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
              Grad-CAM Target Backbone
            </label>
            <select
              id="cam-model"
              value={gradcamModelId}
              onChange={(e) => setGradcamModelId(e.target.value)}
              className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              {(models?.image_models || [
                { id: 'efficientnet_b0', name: 'EfficientNet-B0', checkpoint_available: false },
                { id: 'xception', name: 'XceptionNet', checkpoint_available: false },
                { id: 'resnet50', name: 'ResNet-50', checkpoint_available: false },
                { id: 'densenet121', name: 'DenseNet-121', checkpoint_available: false },
              ]).map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.checkpoint_available ? 'Ready' : 'Untrained'})
                </option>
              ))}
            </select>
          </div>

          <label className="flex items-start gap-2.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={includeGemini}
              onChange={(e) => setIncludeGemini(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 dark:border-slate-700"
            />
            <span>Generate Gemini evidence summary (only runs when trained Python models return predictions)</span>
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
            {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <ScanEye className="w-4 h-4" />}
            {submitting ? 'Running Python Vision Models...' : 'Run Deepfake Detection'}
          </button>
        </div>
      </form>

      {/* Results Panel */}
      {result ? (
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-6 bg-white dark:bg-slate-900 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-4">
            <div>
              <p className="text-xs font-mono text-slate-500 dark:text-slate-400">
                Analysis ID: {result.analysis_id}
                {result.image_info?.format
                  ? ` · ${result.image_info.format} ${result.image_info.width}x${result.image_info.height}px`
                  : ''}
              </p>
              <div className="mt-1.5 flex flex-wrap items-center gap-4">
                <VerdictText verdict={result.final_prediction} />
                <span className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
                  Confidence: {result.confidence !== null ? `${(result.confidence * 100).toFixed(2)}%` : 'Unavailable'}
                </span>
                {result.selected_model ? (
                  <span className="text-xs font-mono text-slate-600 dark:text-slate-400">
                    Best CNN: {result.selected_model.name}
                  </span>
                ) : null}
                {result.probabilities ? (
                  <span className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
                    P(REAL)={(result.probabilities.REAL * 100).toFixed(2)}% · P(FAKE)=
                    {(result.probabilities.FAKE * 100).toFixed(2)}%
                  </span>
                ) : null}
              </div>
              {result.selected_model?.selection_reason ? (
                <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                  {result.selected_model.selection_reason}
                </p>
              ) : null}
            </div>
            <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
              Status: {result.status}
            </span>
          </div>

          {result.status !== 'ok' ? (
            <div className="p-4 rounded-md border border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/30 text-xs text-amber-900 dark:text-amber-200 space-y-1">
              <p className="font-semibold">Model not trained or checkpoint unavailable ({result.status})</p>
              <p>{result.consensus_note}</p>
            </div>
          ) : null}

          {/* 4-CNN Prediction Comparison */}
          <div>
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-3">
              CNN Deepfake Model Predictions (All 4 CNN Architectures)
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
              {result.model_predictions.map((mp) => (
                <div key={mp.model_id} className="p-4 rounded-md border border-slate-200 dark:border-slate-800 space-y-1.5">
                  <p className="font-semibold text-slate-900 dark:text-slate-100">{mp.name || mp.model_id}</p>
                  <p className="font-mono text-slate-800 dark:text-slate-200">
                    {mp.status === 'ok'
                      ? `${mp.prediction} (${((mp.confidence || 0) * 100).toFixed(1)}%)`
                      : mp.status}
                  </p>
                  {mp.probabilities ? (
                    <p className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      P(REAL)={(mp.probabilities.REAL * 100).toFixed(1)}% · P(FAKE)={(mp.probabilities.FAKE * 100).toFixed(1)}%
                    </p>
                  ) : null}
                  {mp.message ? (
                    <p className="text-slate-500 dark:text-slate-400 leading-relaxed">{mp.message}</p>
                  ) : null}
                </div>
              ))}
            </div>
          </div>

          {/* Grad-CAM Side-by-Side Comparison */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="p-4 rounded-md border border-slate-200 dark:border-slate-800 space-y-3">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Original vs Grad-CAM Heatmap Comparison
              </h3>
              {result.gradcam?.status === 'ok' && result.gradcam.heatmap_png_base64 ? (
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <p className="text-xs text-slate-500 mb-1">Preprocessed Input</p>
                    <img
                      src={`data:image/png;base64,${result.gradcam.original_png_base64}`}
                      alt="Preprocessed input"
                      className="w-full rounded border border-slate-200 dark:border-slate-700"
                    />
                  </div>
                  <div>
                    <p className="text-xs text-slate-500 mb-1">Grad-CAM ({result.gradcam.model_name})</p>
                    <img
                      src={`data:image/png;base64,${result.gradcam.heatmap_png_base64}`}
                      alt="Grad-CAM heatmap overlay"
                      className="w-full rounded border border-slate-200 dark:border-slate-700"
                    />
                  </div>
                </div>
              ) : (
                <p className="text-xs text-amber-700 dark:text-amber-400">
                  {result.gradcam?.message || 'Grad-CAM heatmap unavailable without trained checkpoint.'}
                </p>
              )}
            </div>

            <div className="p-4 rounded-md border border-slate-200 dark:border-slate-800 space-y-3 text-xs">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Evidence &amp; Uncertainty Explanation
              </h3>
              <p className="text-slate-600 dark:text-slate-400">{result.consensus_note}</p>
              {result.preprocessing?.quality ? (
                <p className="font-mono text-slate-600 dark:text-slate-400">
                  Quality: Sharpness={result.preprocessing.quality.blur_variance} · Brightness=
                  {result.preprocessing.quality.mean_brightness} · Face detected:{' '}
                  {result.preprocessing.face_detection?.face_detected ? 'Yes' : 'No'}
                </p>
              ) : null}
              {result.gemini_explanation?.summary ? (
                <p className="pt-2 border-t border-slate-100 dark:border-slate-800 text-slate-800 dark:text-slate-200 whitespace-pre-wrap leading-relaxed">
                  {result.gemini_explanation.summary}
                </p>
              ) : (
                <p className="pt-2 border-t border-slate-100 dark:border-slate-800 text-amber-700 dark:text-amber-400">
                  {result.gemini_explanation?.message || 'Grounded explanation pending trained model outputs.'}
                </p>
              )}
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
