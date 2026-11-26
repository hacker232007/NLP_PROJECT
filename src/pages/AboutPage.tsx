export function AboutPage() {
  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
          About TruthLens AI — Multimodal Verification &amp; Deepfake Detection
        </h2>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Explainable Multimodal AI Detection System built around three core functions — Text Detection, CNN Image Detection, and Multimodal Fusion — backed by Python FastAPI, PyTorch, Hugging Face Transformers, and SQLite.
        </p>
      </div>

      <section className="border border-slate-200 dark:border-slate-800 rounded-lg p-6 bg-white dark:bg-slate-900 space-y-3 text-sm text-slate-700 dark:text-slate-300 leading-relaxed">
        <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
          01. Three Primary User-Facing Detection Functions
        </h3>
        <ul className="list-disc pl-5 space-y-1.5 text-xs sm:text-sm">
          <li>
            <strong>1. Text Detection</strong>: Classifies claims, headlines, or articles as <strong>REAL</strong> or <strong>FAKE</strong> using the best trained NLP model (selected by validation Macro F1 across BERT, RoBERTa, DistilBERT, DeBERTa-v3, and TF-IDF + Logistic Regression).
          </li>
          <li>
            <strong>2. Image Detection</strong>: Classifies uploaded images as <strong>REAL</strong> or <strong>FAKE</strong> using the best trained CNN checkpoint (selected by validation Macro F1 across XceptionNet, EfficientNet-B0, ResNet-50, and DenseNet-121 — strictly CNN-only).
          </li>
          <li>
            <strong>3. Multimodal Detection</strong>: Analyzes paired text and image inputs independently with the selected best NLP and best CNN models, then combines predictions via Late Fusion (meta-classifier / calibrated validation-weighted fusion) or Early Fusion (joint MLP over text + CNN embeddings).
          </li>
        </ul>
      </section>

      <section className="border border-slate-200 dark:border-slate-800 rounded-lg p-6 bg-white dark:bg-slate-900 space-y-3 text-sm text-slate-700 dark:text-slate-300 leading-relaxed">
        <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
          02. Supporting Research Modules &amp; Explainability
        </h3>
        <ul className="list-disc pl-5 space-y-1.5 text-xs sm:text-sm">
          <li>
            <strong>Four CNN Image Architectures (PyTorch + timm)</strong>: XceptionNet (<code className="font-mono text-xs">299px</code>), EfficientNet-B0 (<code className="font-mono text-xs">224px</code>), ResNet-50 (<code className="font-mono text-xs">224px</code>), and DenseNet-121 (<code className="font-mono text-xs">224px</code>).
          </li>
          <li>
            <strong>Image &amp; Text Preprocessing</strong>: Binary magic-byte &amp; decode verification, SHA-256 deduplication, OpenCV Haar-cascade face cropping, Laplacian blur quality scoring, leak-free identity-grouped splitting, and text normalization/deduplication.
          </li>
          <li>
            <strong>Explainability (Token Attribution + Grad-CAM + Grounded Gemini Summary)</strong>: Word-level leave-one-out / TF-IDF token attribution, spatial Grad-CAM overlays, and server-side Gemini evidence narration strictly grounded in verified Python model outputs.
          </li>
        </ul>
      </section>

      <section className="border border-slate-200 dark:border-slate-800 rounded-lg p-6 bg-white dark:bg-slate-900 space-y-3 text-sm text-slate-700 dark:text-slate-300 leading-relaxed">
        <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
          03. Ethics, Provenance &amp; Integrity Guarantees
        </h3>
        <ul className="list-disc pl-5 space-y-1.5 text-xs sm:text-sm">
          <li>
            <strong>No Dummy Predictions or Fabricated Metrics</strong>: Untrained checkpoints return explicit readiness status rather than simulated scores.
          </li>
          <li>
            <strong>Leak-Free Splitting</strong>: Source/identity grouping prevents frames from the same video or duplicate claims from spanning both train and test partitions.
          </li>
          <li>
            <strong>Assistive Verification Only</strong>: Probabilistic predictions, token attributions, and Grad-CAM heatmaps support human inspection and are never definitive forensic proof.
          </li>
        </ul>
      </section>
    </div>
  );
}
