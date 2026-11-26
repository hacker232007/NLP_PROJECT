import { useEffect, useState } from 'react';
import { AlertCircle, GitMerge, Image as ImageIcon, Loader2, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import { VerdictText } from '../components/StatusText';
import type { CheckpointsSummary, MultimodalDetectionResponse, TextModelsResponse } from '../types';

export function MultimodalDetectionPage() {
  const [text, setText] = useState('');
  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const [imageName, setImageName] = useState<string | null>(null);
  const [fusionStrategy, setFusionStrategy] = useState<'late' | 'early'>('late');
  const [useFaceCrop, setUseFaceCrop] = useState(true);
  const [includeExplainability, setIncludeExplainability] = useState(true);
  const [includeGemini, setIncludeGemini] = useState(true);
  const [textRegistry, setTextRegistry] = useState<TextModelsResponse | null>(null);
  const [imageRegistry, setImageRegistry] = useState<CheckpointsSummary | null>(null);
  const [registryError, setRegistryError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MultimodalDetectionResponse | null>(null);

  useEffect(() => {
    Promise.all([api.getTextModels(), api.getModels()])
      .then(([tm, im]) => {
        setTextRegistry(tm);
        setImageRegistry(im);
        setRegistryError(null);
      })
      .catch((err) => {
        setRegistryError(err instanceof Error ? err.message : 'Unable to fetch backend model registries');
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
    if (!text.trim() || text.trim().length < 3) {
      setError('Enter associated text content for Multimodal Detection.');
      return;
    }
    if (!imageBase64 || !imageName) {
      setError('Upload the associated image (.jpg, .jpeg, .png, .webp) for Multimodal Detection.');
      return;
    }
    setSubmitting(true);
    try {
      const resp = await api.detectMultimodal({
        text,
        imageBase64,
        imageName,
        fusionStrategy,
        useFaceCrop,
        includeExplainability,
        includeGemini,
      });
      setResult(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Multimodal detection failed');
    } finally {
      setSubmitting(false);
    }
  };

  const fusionModels = imageRegistry?.fusion_models || [];
  const trainedFusionCount = fusionModels.filter((f) => f.checkpoint_available).length;
  const textWeightPct =
    result?.fusion_metadata?.weights?.text_weight != null
      ? Math.round(result.fusion_metadata.weights.text_weight * 1000) / 10
      : null;
  const imageWeightPct =
    result?.fusion_metadata?.weights?.image_weight != null
      ? Math.round(result.fusion_metadata.weights.image_weight * 1000) / 10
      : null;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
          Multimodal Detection — Text &amp; Image Fusion
        </h2>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Primary Function 3: Independently evaluates text (best trained NLP model) and its associated image (best trained CNN model), then combines their predictions through multimodal fusion to produce a final REAL or FAKE result.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-5">
          {/* Associated Text Input */}
          <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-3">
            <label htmlFor="mm-text" className="block text-sm font-semibold text-slate-900 dark:text-slate-100">
              1. Associated Text / Caption / Claim
            </label>
            <textarea
              id="mm-text"
              rows={5}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Paste the news headline, caption, or post associated with the image..."
              className="w-full px-3.5 py-2.5 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
          </div>

          {/* Associated Image Upload */}
          <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                2. Associated Image Upload
              </span>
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
              <div className="space-y-2">
                <div className="border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden bg-slate-50 dark:bg-slate-950 flex items-center justify-center max-h-64">
                  <img
                    src={imageBase64}
                    alt="Associated candidate image for multimodal fusion"
                    className="max-h-64 w-auto object-contain"
                  />
                </div>
                <p className="text-xs font-mono text-slate-500 dark:text-slate-400">{imageName}</p>
              </div>
            ) : (
              <label className="flex flex-col items-center justify-center border border-dashed border-slate-300 dark:border-slate-700 rounded-md p-8 cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/40 transition-colors">
                <ImageIcon className="w-7 h-7 text-slate-400 mb-2" />
                <span className="text-xs font-medium text-slate-800 dark:text-slate-200">
                  Select associated JPG, JPEG, PNG, or WEBP image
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
        </div>

        {/* Multimodal Config */}
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4 h-fit">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Multimodal Fusion Pipeline</h3>

          <div className="p-3 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 text-xs space-y-2">
            {registryError ? (
              <p className="text-rose-700 dark:text-rose-400">{registryError}</p>
            ) : (
              <>
                <div>
                  <span className="text-slate-500 dark:text-slate-400 block">Selected Best Text Model</span>
                  <span className="font-semibold text-slate-900 dark:text-slate-100">
                    {textRegistry?.best_text_model?.name || 'Not trained yet'} ({textRegistry?.trained_count ?? 0}/5 ready)
                  </span>
                </div>
                <div className="pt-2 border-t border-slate-200 dark:border-slate-800">
                  <span className="text-slate-500 dark:text-slate-400 block">CNN Image Checkpoints</span>
                  <span className="font-semibold text-slate-900 dark:text-slate-100">
                    {imageRegistry
                      ? `${imageRegistry.trained_count}/${imageRegistry.total_models} CNN models trained`
                      : 'Checking...'}
                  </span>
                </div>
                <div className="pt-2 border-t border-slate-200 dark:border-slate-800">
                  <span className="text-slate-500 dark:text-slate-400 block">Fusion Checkpoints</span>
                  <span className="font-semibold text-slate-900 dark:text-slate-100">
                    {fusionModels.length > 0
                      ? `${trainedFusionCount}/${fusionModels.length} fusion models trained`
                      : 'Checking...'}
                  </span>
                  {fusionModels.length > 0 ? (
                    <div className="mt-1 space-y-0.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      {fusionModels.map((fm) => (
                        <p key={fm.id}>
                          {fm.name}: {fm.checkpoint_available ? 'Ready' : 'Not Trained'}
                        </p>
                      ))}
                    </div>
                  ) : null}
                </div>
              </>
            )}
          </div>

          <div>
            <label htmlFor="fusion-strategy" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
              Fusion Strategy
            </label>
            <select
              id="fusion-strategy"
              value={fusionStrategy}
              onChange={(e) => setFusionStrategy(e.target.value as 'late' | 'early')}
              className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              <option value="late">Late Fusion (Calibrated Probability Combination)</option>
              <option value="early">Early Fusion (Joint Feature MLP Checkpoint)</option>
            </select>
          </div>

          <label className="flex items-start gap-2.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={useFaceCrop}
              onChange={(e) => setUseFaceCrop(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 dark:border-slate-700"
            />
            <span>Run OpenCV face cropping before CNN inference</span>
          </label>

          <label className="flex items-start gap-2.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={includeExplainability}
              onChange={(e) => setIncludeExplainability(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 dark:border-slate-700"
            />
            <span>Generate Token XAI + CNN Grad-CAM explanations</span>
          </label>

          <label className="flex items-start gap-2.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={includeGemini}
              onChange={(e) => setIncludeGemini(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 dark:border-slate-700"
            />
            <span>Generate Gemini multimodal synthesis (verified predictions only)</span>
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
            {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <GitMerge className="w-4 h-4" />}
            {submitting ? 'Running Multimodal Fusion...' : 'Run Multimodal Detection'}
          </button>
        </div>
      </form>

      {/* Multimodal Output */}
      {result ? (
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-6 bg-white dark:bg-slate-900 space-y-6">
          {result.status !== 'ok' ? (
            <div className="p-4 rounded-md border border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/30 text-xs text-amber-900 dark:text-amber-200 space-y-2">
              <p className="font-semibold">Multimodal Verdict Unavailable ({result.status})</p>
              <p>{result.message || 'Both trained NLP and CNN checkpoints plus FastAPI are required.'}</p>
              {result.missing_modalities && result.missing_modalities.length > 0 ? (
                <p className="font-mono">
                  Missing checkpoints: {result.missing_modalities.join(', ')}
                </p>
              ) : null}
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-4">
                <div>
                  <p className="text-xs font-mono text-slate-500 dark:text-slate-400">
                    Detection ID: {result.detection_id} · Strategy: {result.fusion_metadata?.method}
                    {result.fusion_metadata?.checkpoint_used
                      ? ` · Checkpoint: ${result.fusion_metadata.checkpoint_used}`
                      : ''}
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-4">
                    <VerdictText verdict={result.final_prediction} />
                    <span className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
                      Fused Confidence: {result.confidence !== null ? `${(result.confidence * 100).toFixed(2)}%` : '—'}
                    </span>
                    <span className="text-xs font-mono text-slate-600 dark:text-slate-400">
                      Risk: {result.risk_level || '—'} · Cross-Modal Agreement:{' '}
                      {result.cross_modal_agreement ? 'Yes' : 'Disagreement'}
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

              {/* Modality Contribution Breakdown + Agreement Explanation */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
                {textWeightPct != null && imageWeightPct != null ? (
                  <div className="p-4 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 space-y-2.5">
                    <p className="font-semibold text-slate-900 dark:text-slate-100">Modality Contribution Breakdown</p>
                    <div className="space-y-1.5">
                      <div className="flex justify-between font-mono">
                        <span>Text NLP Weight</span>
                        <span>{textWeightPct.toFixed(1)}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                        <div className="h-full bg-indigo-600 rounded-full" style={{ width: `${textWeightPct}%` }} />
                      </div>
                    </div>
                    <div className="space-y-1.5">
                      <div className="flex justify-between font-mono">
                        <span>CNN Image Weight</span>
                        <span>{imageWeightPct.toFixed(1)}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                        <div className="h-full bg-emerald-600 rounded-full" style={{ width: `${imageWeightPct}%` }} />
                      </div>
                    </div>
                  </div>
                ) : null}

                <div className="p-4 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 space-y-1.5">
                  <p className="font-semibold text-slate-900 dark:text-slate-100">
                    {result.cross_modal_agreement
                      ? 'Cross-Modal Agreement Confirmed'
                      : 'Cross-Modal Disagreement Detected'}
                  </p>
                  <p className="text-slate-600 dark:text-slate-400 leading-relaxed">
                    {result.cross_modal_agreement
                      ? `Both the NLP classifier (${result.text_result?.selected_model?.name}: ${result.text_result?.prediction}) and the CNN image detector (${result.image_result?.selected_model?.name}: ${result.image_result?.final_prediction}) independently converged on the same verdict.`
                      : `The NLP text model (${result.text_result?.selected_model?.name}: ${result.text_result?.prediction}) and CNN image model (${result.image_result?.selected_model?.name}: ${result.image_result?.final_prediction}) disagreed. The final ${result.final_prediction} output was resolved by ${result.fusion_metadata?.method || result.fusion_strategy} fusion.`}
                  </p>
                  {result.fusion_metadata?.note ? (
                    <p className="text-slate-500 dark:text-slate-400 pt-1">{result.fusion_metadata.note}</p>
                  ) : null}
                </div>
              </div>

              {/* Independent Text & Image Branches */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                <div className="p-4 rounded-md border border-slate-200 dark:border-slate-800 space-y-2">
                  <p className="font-semibold text-slate-900 dark:text-slate-100">
                    Best Text Model Output ({result.text_result?.selected_model?.name})
                  </p>
                  <VerdictText verdict={result.text_result?.prediction} />
                  {result.text_result?.probabilities ? (
                    <p className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      P(REAL)={(result.text_result.probabilities.REAL * 100).toFixed(1)}% · P(FAKE)=
                      {(result.text_result.probabilities.FAKE * 100).toFixed(1)}%
                    </p>
                  ) : null}
                </div>

                <div className="p-4 rounded-md border border-slate-200 dark:border-slate-800 space-y-2">
                  <p className="font-semibold text-slate-900 dark:text-slate-100">
                    Best CNN Image Model Output ({result.image_result?.selected_model?.name})
                  </p>
                  <VerdictText verdict={result.image_result?.final_prediction} />
                  {result.image_result?.probabilities ? (
                    <p className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      P(REAL)={(result.image_result.probabilities.REAL * 100).toFixed(1)}% · P(FAKE)=
                      {(result.image_result.probabilities.FAKE * 100).toFixed(1)}%
                    </p>
                  ) : null}
                </div>
              </div>

              {/* Combined Visual + Text XAI */}
              {result.text_xai?.status === 'ok' && result.text_xai.tokens.length > 0 ? (
                <div className="space-y-2">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Text Token Attribution ({result.text_xai.method})
                  </h3>
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2 text-xs">
                    {result.text_xai.tokens.slice(0, 9).map((tok, i) => (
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
              ) : null}

              {result.image_gradcam?.status === 'ok' && result.image_gradcam.heatmap_png_base64 ? (
                <div className="grid grid-cols-2 gap-4 max-w-xl">
                  <div>
                    <p className="text-xs text-slate-500 mb-1">Preprocessed Image</p>
                    <img
                      src={`data:image/png;base64,${result.image_gradcam.original_png_base64}`}
                      alt="Preprocessed input"
                      className="w-full rounded border border-slate-200 dark:border-slate-700"
                    />
                  </div>
                  <div>
                    <p className="text-xs text-slate-500 mb-1">Grad-CAM ({result.image_gradcam.model_name})</p>
                    <img
                      src={`data:image/png;base64,${result.image_gradcam.heatmap_png_base64}`}
                      alt="Grad-CAM heatmap"
                      className="w-full rounded border border-slate-200 dark:border-slate-700"
                    />
                  </div>
                </div>
              ) : null}

              {result.gemini_explanation?.summary ? (
                <div className="pt-3 border-t border-slate-100 dark:border-slate-800 text-xs space-y-1">
                  <p className="font-semibold text-slate-900 dark:text-slate-100">Grounded Gemini Summary</p>
                  <p className="text-slate-700 dark:text-slate-300 whitespace-pre-wrap leading-relaxed">
                    {result.gemini_explanation.summary}
                  </p>
                </div>
              ) : null}
            </>
          )}
        </div>
      ) : null}
    </div>
  );
}
