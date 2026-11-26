import { useEffect, useState } from 'react';
import { Layers, Loader2, RefreshCw } from 'lucide-react';
import { api } from '../api/client';
import { EmptyNotice, VerdictText } from '../components/StatusText';
import type { ImageSample } from '../types';

const BACKBONES = [
  { id: 'efficientnet_b0', name: 'EfficientNet-B0 (CNN)' },
  { id: 'xception', name: 'XceptionNet (CNN)' },
  { id: 'resnet50', name: 'ResNet-50 (CNN)' },
  { id: 'densenet121', name: 'DenseNet-121 (CNN)' },
];

export function ExplainabilityPage() {
  const [samples, setSamples] = useState<ImageSample[]>([]);
  const [samplesLoading, setSamplesLoading] = useState(true);
  const [samplesError, setSamplesError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState('');
  const [modelId, setModelId] = useState('efficientnet_b0');
  const [xaiData, setXaiData] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);

  const loadSamples = async () => {
    setSamplesLoading(true);
    setSamplesError(null);
    try {
      const res = await api.getDatasetSamples();
      const list = res.samples || [];
      setSamples(list);
      if (list.length > 0 && !selectedId) setSelectedId(list[0].sample_id);
    } catch (err) {
      setSamplesError(err instanceof Error ? err.message : 'Unable to fetch ingested image samples');
    } finally {
      setSamplesLoading(false);
    }
  };

  useEffect(() => {
    loadSamples();
  }, []);

  const handleComputeGradcam = async () => {
    if (!selectedId) return;
    setLoading(true);
    try {
      const res = await api.getExplainability(selectedId, modelId);
      setXaiData(res);
    } catch (err) {
      setXaiData({ status: 'error', message: err instanceof Error ? err.message : 'Explainability error' });
    } finally {
      setLoading(false);
    }
  };

  const gradcam = (xaiData?.gradcam as Record<string, unknown>) || null;
  const suspiciousRegions = (gradcam?.suspicious_regions as Array<Record<string, number>>) || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
            Explainability — Grad-CAM Visual Evidence &amp; Attribution
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Inspect CNN Grad-CAM heatmaps, highlighted suspicious facial regions, and deletion faithfulness drops on dataset images. Token-level text attribution runs inline inside Text Detection and Multimodal Detection.
          </p>
        </div>
        <button
          type="button"
          onClick={loadSamples}
          disabled={samplesLoading}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap shrink-0 self-start"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${samplesLoading ? 'animate-spin' : ''}`} />
          Refresh Samples ({samples.length})
        </button>
      </div>

      {samplesError ? (
        <EmptyNotice
          title="Unable to fetch image samples"
          description={samplesError}
          action={
            <button
              type="button"
              onClick={loadSamples}
              className="px-4 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-indigo-600 text-white"
            >
              Retry
            </button>
          }
        />
      ) : null}

      <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
        <div>
          <label htmlFor="xai-sample" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
            Dataset Image Sample
          </label>
          {samples.length > 0 ? (
            <select
              id="xai-sample"
              value={selectedId}
              onChange={(e) => setSelectedId(e.target.value)}
              className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              {samples.map((s) => (
                <option key={s.sample_id} value={s.sample_id}>
                  {s.sample_id} ({s.label}) — {s.filename}
                </option>
              ))}
            </select>
          ) : (
            <input
              id="xai-sample"
              type="text"
              value={selectedId}
              onChange={(e) => setSelectedId(e.target.value)}
              placeholder="Upload images in Dataset Management first..."
              className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          )}
        </div>

        <div>
          <label htmlFor="xai-model" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
            CNN Vision Backbone
          </label>
          <select
            id="xai-model"
            value={modelId}
            onChange={(e) => setModelId(e.target.value)}
            className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
          >
            {BACKBONES.map((b) => (
              <option key={b.id} value={b.id}>
                {b.name}
              </option>
            ))}
          </select>
        </div>

        <button
          type="button"
          disabled={!selectedId || loading}
          onClick={handleComputeGradcam}
          className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium rounded-md bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-50 whitespace-nowrap"
        >
          {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Layers className="w-3.5 h-3.5" />}
          Generate Grad-CAM Comparison
        </button>
      </div>

      {!xaiData ? (
        <EmptyNotice
          title="No Grad-CAM visualization generated yet"
          description="Select an ingested image sample and run Grad-CAM with a trained PyTorch checkpoint active on Python FastAPI. Heatmaps highlight gradient sensitivity and should be interpreted alongside model confidence."
        />
      ) : (
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-3">
            <div className="flex items-center gap-3">
              <span className="font-mono text-slate-700 dark:text-slate-300">Sample: {String(xaiData.sample_id)}</span>
              {xaiData.ground_truth ? <VerdictText verdict={String(xaiData.ground_truth)} /> : null}
            </div>
            <span className="font-mono text-slate-500 dark:text-slate-400">
              Grad-CAM Status: {String(gradcam?.status || xaiData.status)}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div>
              <p className="font-semibold text-slate-900 dark:text-slate-100 mb-2">Original Sample Image</p>
              {xaiData.image_url ? (
                <img
                  src={String(xaiData.image_url)}
                  alt="Original dataset image"
                  className="max-h-72 rounded border border-slate-200 dark:border-slate-800 object-contain"
                  referrerPolicy="no-referrer"
                />
              ) : gradcam?.original_png_base64 ? (
                <img
                  src={`data:image/png;base64,${String(gradcam.original_png_base64)}`}
                  alt="Preprocessed original image"
                  className="max-h-72 rounded border border-slate-200 dark:border-slate-800 object-contain"
                />
              ) : (
                <p className="text-slate-500">Image preview unavailable.</p>
              )}
            </div>

            <div>
              <p className="font-semibold text-slate-900 dark:text-slate-100 mb-2">Grad-CAM Heatmap Overlay</p>
              {gradcam?.status === 'ok' && gradcam.heatmap_png_base64 ? (
                <div className="space-y-2">
                  <img
                    src={`data:image/png;base64,${String(gradcam.heatmap_png_base64)}`}
                    alt="Grad-CAM spatial heatmap"
                    className="max-h-72 rounded border border-slate-200 dark:border-slate-800 object-contain"
                  />
                  <p className="font-mono text-slate-600 dark:text-slate-400">
                    Peak activation: {String(gradcam.peak_activation)} · Deletion drop: {String(gradcam.faithfulness_deletion_drop)}
                  </p>
                  {suspiciousRegions.length > 0 ? (
                    <div className="font-mono text-slate-600 dark:text-slate-400 space-y-0.5">
                      {suspiciousRegions.map((reg, idx) => (
                        <p key={idx}>
                          Region {idx + 1}: x={reg.x_pct}% y={reg.y_pct}% ({reg.width_pct}%×{reg.height_pct}%) · intensity {reg.peak_intensity}
                        </p>
                      ))}
                    </div>
                  ) : null}
                  {gradcam.caveat ? (
                    <p className="text-slate-500 dark:text-slate-400">{String(gradcam.caveat)}</p>
                  ) : null}
                </div>
              ) : (
                <p className="text-amber-700 dark:text-amber-400 leading-relaxed">
                  {String(gradcam?.message || xaiData.message || 'Trained checkpoint required to generate Grad-CAM overlay.')}
                </p>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
