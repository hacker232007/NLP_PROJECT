export type PageId =
  | 'dashboard'
  | 'detect-text'
  | 'analyze'
  | 'detect-multimodal'
  | 'consistency'
  | 'dataset'
  | 'models'
  | 'text-models'
  | 'explainability'
  | 'experiments'
  | 'error-analysis'
  | 'reports'
  | 'about';

export interface ModelEntry {
  id: string;
  name: string;
  family?: string;
  architecture?: string;
  backbone_id?: string;
  checkpoint_file: string;
  checkpoint_path: string;
  checkpoint_available: boolean;
  status: 'checkpoint_ready' | 'model_not_trained' | string;
  legacy_status?: string;
  registry_status?: TextModelStatus;
  model_version?: string;
  dataset?: string | null;
  error_message?: string | null;
  size_mb: number | null;
  param_count?: number | null;
  input_size: number;
  modality: 'image';
  description: string;
  training_config?: Record<string, unknown> | null;
  validation_metrics?: TextModelEvaluationMetrics | null;
  test_metrics?: TextModelEvaluationMetrics | null;
  metrics?: TextModelEvaluationMetrics | null;
  is_selected_best?: boolean;
  selection_reason?: string;
  updated_at?: string | null;
}

export interface FusionModelEntry {
  id: string;
  name: string;
  architecture: string;
  modality: 'fusion';
  checkpoint_file: string;
  checkpoint_path: string;
  checkpoint_available: boolean;
  status: 'Trained' | 'Not Trained' | string;
  size_mb: number | null;
  description: string;
}

export interface CheckpointsSummary {
  image_models: ModelEntry[];
  trained_count: number;
  total_models: number;
  best_image_model?: ModelEntry | null;
  text_models?: TextModelEntry[];
  text_trained_count?: number;
  text_total_models?: number;
  best_text_model?: TextModelEntry | null;
  fusion_models?: FusionModelEntry[];
}

export type TextModelStatus = 'Not Trained' | 'Configured' | 'Training' | 'Trained' | 'Failed';

export interface TextModelEvaluationMetrics {
  dataset_name: string | null;
  split: string | null;
  model_version?: string | null;
  accuracy: number | null;
  precision_macro: number | null;
  recall_macro: number | null;
  f1_macro: number | null;
  f1_weighted: number | null;
  precision_weighted?: number | null;
  recall_weighted?: number | null;
  roc_auc: number | null;
  pr_auc: number | null;
  ece?: number | null;
  train_time_sec: number | null;
  inference_time_ms: number | null;
  model_size_mb?: number | null;
  param_count?: number | null;
  confusion_matrix_json?: string | null;
  loss_history_json?: string | null;
  per_class_json?: string | null;
  evaluated_at?: string | null;
}

export interface TextModelEntry {
  id: string;
  name: string;
  architecture: string;
  model_category: 'Transformer NLP' | 'Traditional ML Baseline' | string;
  backbone_id: string;
  checkpoint_file: string;
  checkpoint_path: string;
  checkpoint_available: boolean;
  status: TextModelStatus;
  model_version?: string;
  dataset: string | null;
  error_message: string | null;
  size_mb: number | null;
  param_count?: number | null;
  modality: 'text';
  description: string;
  training_config?: Record<string, unknown> | null;
  validation_metrics?: TextModelEvaluationMetrics | null;
  test_metrics?: TextModelEvaluationMetrics | null;
  metrics: TextModelEvaluationMetrics | null;
  is_selected_best?: boolean;
  selection_reason?: string;
  updated_at?: string | null;
}

export interface TextModelsResponse {
  text_models: TextModelEntry[];
  trained_count: number;
  total_models: number;
  best_text_model: TextModelEntry | null;
}

export interface ImageModelsResponse {
  image_models: ModelEntry[];
  trained_count: number;
  total_models: number;
  best_image_model: ModelEntry | null;
  architecture_policy: string;
}

export interface MLEnvironmentStatus {
  packages: Record<string, boolean>;
  text_training_ready: boolean;
  image_training_ready: boolean;
  tfidf_ready: boolean;
  gradcam_ready: boolean;
}

export interface TrainingJobItem {
  job_id: string;
  modality: 'text' | 'image';
  model_ids: string[];
  dataset_id: string | null;
  dataset_name: string | null;
  config: Record<string, unknown>;
  status: string;
  cli_command: string;
  environment_note: string | null;
  checkpoint_path: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface TrainingJobsResponse {
  jobs: TrainingJobItem[];
  total_jobs: number;
  environment: MLEnvironmentStatus;
}

export interface BestModelsResponse {
  best_text_model: TextModelEntry | null;
  best_image_model: ModelEntry | null;
  text_trained_count: number;
  image_trained_count: number;
  selection_policy: string;
}

export interface ModelEvaluation {
  id: number;
  model_id: string;
  dataset_name: string;
  split: string;
  accuracy: number | null;
  precision_macro: number | null;
  recall_macro: number | null;
  f1_macro: number | null;
  f1_weighted: number | null;
  roc_auc: number | null;
  pr_auc: number | null;
  train_time_sec: number | null;
  inference_time_ms: number | null;
  model_size_mb: number | null;
  param_count: number | null;
  ece: number | null;
  coverage: number | null;
  abstention_rate: number | null;
  confusion_matrix_json?: string;
  loss_history_json?: string;
  roc_curve_json?: string;
  pr_curve_json?: string;
  evaluated_at: string;
}

export interface ImageSample {
  id: number;
  sample_id: string;
  filename: string;
  file_path: string;
  sha256: string;
  label: 'REAL' | 'FAKE';
  image_format: string;
  width: number | null;
  height: number | null;
  file_size_bytes: number;
  blur_score: number | null;
  face_detected: number | null;
  source_group: string;
  manipulation_type: string | null;
  dataset_name: string;
  split: string | null;
  license_or_provenance: string | null;
  created_at: string;
}

export interface PreprocessingLog {
  id: number;
  dataset_name: string;
  step_name: string;
  status: string;
  details: string;
  created_at: string;
}

export interface DatasetUploadRecord {
  id: number;
  dataset_name: string;
  upload_type: string;
  source_filename: string;
  total_files: number;
  valid_images: number;
  corrupted_count: number;
  duplicate_count: number;
  license_or_provenance: string;
  created_at: string;
}

export interface DatasetSummary {
  total_images: number;
  real_count: number;
  fake_count: number;
  corrupted_count: number;
  duplicate_count: number;
  group_leakage_count: number;
  ingested_dataset_id?: string;
  validation_report?: Record<string, unknown>;
  split_summary?: SplitSummary;
  uploads: DatasetUploadRecord[];
  distributions: {
    class_label: Record<string, number>;
    format: Record<string, number>;
    dimensions: Record<string, number>;
    split: Record<string, number>;
    manipulation_type: Record<string, number>;
    task_subtype?: Record<string, number>;
  };
  preprocessing_logs: PreprocessingLog[];
  sample_preview: ImageSample[];
}

export interface ExperimentItem {
  key: string;
  number: number;
  title: string;
  description: string;
  prerequisites_met: boolean;
  missing_prerequisites: string[];
  ready_models_count: number;
  last_run: {
    id: number;
    status: string;
    dataset_name: string | null;
    split: string | null;
    results_json: string | null;
    notes: string | null;
    run_at: string;
  } | null;
}

export interface ErrorCaseItem {
  id: number;
  sample_id: string;
  ground_truth: string;
  xception_prediction: string | null;
  efficientnet_prediction: string | null;
  resnet_prediction: string | null;
  densenet_prediction: string | null;
  consensus_prediction: string | null;
  confidence: number | null;
  is_correct: number;
  error_category: string;
  evidence_summary: string | null;
  failure_explanation: string | null;
  possible_improvement: string | null;
  dataset_name: string | null;
}

export interface DetectionHistoryItem {
  id: number;
  detection_id: string;
  modality: 'text' | 'image' | 'multimodal' | string;
  input_summary: string | null;
  selected_models_json: string | null;
  prediction: string | null;
  confidence: number | null;
  probabilities_json: string | null;
  risk_level: string | null;
  fusion_strategy: string | null;
  status: string;
  created_at: string;
}

export interface OverviewResponse {
  dataset_total_images: number;
  real_images_count: number;
  fake_images_count: number;
  dataset_total_texts?: number;
  real_texts_count?: number;
  fake_texts_count?: number;
  trained_models_count: number;
  total_models_count: number;
  experiments_catalog_count?: number;
  experiments_executed_count?: number;
  best_image_model: ModelEvaluation | null;
  best_text_model?: TextModelEntry | null;
  multimodal_ready?: boolean;
  evaluations: ModelEvaluation[];
  latest_experiments: Array<Record<string, unknown>>;
  recent_analyses: Array<Record<string, unknown>>;
  detection_history?: DetectionHistoryItem[];
  error_cases_count: number;
  checkpoints: CheckpointsSummary;
  text_models?: TextModelsResponse;
  fusion_models?: FusionModelEntry[];
}

export interface HealthResponse {
  status: string;
  fastapi_connected: boolean;
  fastapi_url: string;
  python_cli_available: boolean;
  checkpoints: CheckpointsSummary;
  fastapi?: {
    status?: string;
    backend?: string;
    sqlite_connected?: boolean;
    device?: string;
    checkpoint_summary?: {
      nlp_trained: number;
      nlp_total: number;
      cnn_trained: number;
      cnn_total: number;
      fusion_trained: number;
      fusion_total: number;
    };
    sqlite_stats?: {
      experiments_logged: number;
      predictions_logged: number;
    };
  };
  note?: string;
}

export interface ImageModelPrediction {
  model_id: string;
  name?: string;
  status: string;
  prediction?: 'REAL' | 'FAKE' | 'UNCERTAIN';
  raw_binary_prediction?: 'REAL' | 'FAKE';
  confidence?: number;
  probabilities?: { REAL: number; FAKE: number };
  inference_time_ms?: number;
  checkpoint_path?: string;
  message?: string;
}

export interface GradCamResult {
  status: string;
  model_id: string;
  model_name?: string;
  original_png_base64?: string;
  heatmap_png_base64?: string;
  mean_activation?: number;
  peak_activation?: number;
  suspicious_regions?: Array<{
    x_pct: number;
    y_pct: number;
    width_pct: number;
    height_pct: number;
    peak_intensity: number;
  }>;
  faithfulness_deletion_drop?: number;
  caveat?: string;
  message?: string;
}

export interface ImageAnalysisResponse {
  analysis_id: string;
  status: string;
  fastapi_connected?: boolean;
  image_info?: {
    valid: boolean;
    format?: string;
    width?: number;
    height?: number;
  };
  preprocessing?: {
    quality?: {
      width: number;
      height: number;
      blur_variance: number;
      mean_brightness: number;
      contrast_std: number;
      quality_warnings: string[];
    };
    face_detection?: {
      face_detected: boolean;
      face_count: number;
      bbox: number[] | null;
    };
    preprocessed_png_base64?: string;
  };
  final_prediction: 'REAL' | 'FAKE' | 'UNCERTAIN';
  confidence: number | null;
  probabilities?: { REAL: number; FAKE: number } | null;
  risk_level?: 'Low' | 'Moderate' | 'High' | null;
  selected_model?: {
    id: string;
    name: string;
    family?: string;
    selection_reason?: string;
    inference_time_ms?: number;
  } | null;
  inter_model_std?: number;
  disagreement_detected?: boolean;
  consensus_note: string;
  model_predictions: ImageModelPrediction[];
  gradcam?: GradCamResult;
  gemini_explanation?: {
    status: string;
    model?: string;
    summary: string | null;
    message?: string;
  };
}

export interface TextTokenAttribution {
  token: string;
  importance: number;
  direction: 'REAL' | 'FAKE';
}

export interface TextDetectionResponse {
  detection_id: string;
  modality: 'text';
  status: string;
  fastapi_connected?: boolean;
  prediction: 'REAL' | 'FAKE' | null;
  confidence: number | null;
  probabilities: { REAL: number; FAKE: number } | null;
  risk_level: 'Low' | 'Moderate' | 'High' | null;
  selected_model: {
    id: string;
    name: string;
    architecture?: string;
    selection_reason?: string;
    inference_time_ms?: number;
  } | null;
  quality?: {
    valid: boolean;
    char_count: number;
    word_count: number;
    url_count: number;
    uppercase_ratio: number;
    exclamation_count: number;
    question_count: number;
    cleaned_text: string;
    warnings: string[];
  };
  text_xai?: {
    status: string;
    method?: string;
    tokens: TextTokenAttribution[];
    message?: string;
  } | null;
  available_models?: TextModelEntry[];
  gemini_explanation?: {
    status: string;
    model?: string;
    summary: string | null;
    message?: string;
  } | null;
  message?: string;
}

export interface MultimodalDetectionResponse {
  detection_id: string;
  modality: 'multimodal';
  status: string;
  fastapi_connected?: boolean;
  final_prediction: 'REAL' | 'FAKE' | null;
  confidence: number | null;
  probabilities: { REAL: number; FAKE: number } | null;
  risk_level: 'Low' | 'Moderate' | 'High' | null;
  fusion_strategy: 'late' | 'early' | string;
  missing_modalities?: string[];
  cross_modal_agreement?: boolean;
  fusion_metadata?: {
    method: string;
    checkpoint_used?: string | null;
    weights?: { text_weight: number; image_weight: number } | null;
    note: string;
  };
  text_result?: TextDetectionResponse;
  image_result?: ImageAnalysisResponse;
  text_xai?: TextDetectionResponse['text_xai'];
  image_gradcam?: GradCamResult | null;
  gemini_explanation?: {
    status: string;
    model?: string;
    summary: string | null;
    message?: string;
  } | null;
  message?: string;
}

export interface TextDatasetSummary {
  total_samples: number;
  real_count: number;
  fake_count: number;
  duplicate_count: number;
  invalid_count: number;
  avg_word_count: number;
  ingested_dataset_id?: string;
  validation_report?: Record<string, unknown>;
  split_summary?: SplitSummary;
  uploads: Array<Record<string, unknown>>;
  distributions: {
    class_label: Record<string, number>;
    split: Record<string, number>;
  };
  sample_preview: Array<{
    sample_id: string;
    text_content?: string;
    cleaned_text: string;
    label: 'REAL' | 'FAKE';
    word_count: number;
    split: string | null;
    dataset_name: string;
  }>;
}

export interface SplitSummary {
  config: {
    train_ratio: number;
    val_ratio: number;
    test_ratio: number;
    random_seed: number;
    stratify: boolean;
    group_by_duplicates: boolean;
  };
  splits: Record<'train' | 'val' | 'test' | 'unassigned', { total: number; REAL: number; FAKE: number }>;
  leakage_audit: {
    source_group_overlap_count: number;
    duplicate_hash_overlap_count: number;
    pair_split_mismatch_count: number;
    leak_free: boolean;
  };
}

export interface DatasetRegistryItem {
  dataset_id: string;
  dataset_name: string;
  description: string | null;
  dataset_type: 'Text' | 'Image' | 'Multimodal' | string;
  task_subtype: string | null;
  source_filename: string;
  total_rows: number;
  valid_samples: number;
  real_count: number;
  fake_count: number;
  invalid_count: number;
  duplicate_count: number;
  missing_modality_count: number;
  dataset_size_bytes: number;
  validation_status: 'validated' | 'validated_with_warnings' | 'failed' | string;
  split_summary: SplitSummary | null;
  created_at: string;
}

export interface DatasetListResponse {
  total_datasets: number;
  filtered_count: number;
  datasets: DatasetRegistryItem[];
}

export interface ColumnInspectionResponse {
  format: string;
  has_metadata: boolean;
  metadata_filename?: string;
  image_files_detected: number;
  columns: string[];
  total_rows: number;
  preview_rows: Array<Record<string, string>>;
  detected: {
    text_column?: string | null;
    label_column?: string | null;
    image_column?: string | null;
    sample_id_column?: string | null;
    source_group_column?: string | null;
  };
  candidates?: Record<string, string[]>;
  ambiguous: Record<string, boolean>;
}

export interface DatasetDetailsResponse {
  dataset: DatasetRegistryItem;
  validation_report: Record<string, unknown>;
  split_summary: SplitSummary;
  sample_preview: Array<Record<string, unknown>>;
}

export interface MultimodalDatasetSummary {
  total_pairs: number;
  real_count: number;
  fake_count: number;
  datasets_count: number;
  missing_modality_count: number;
  invalid_count: number;
  duplicate_count: number;
  ingested_dataset_id?: string;
  validation_report?: Record<string, unknown>;
  split_summary?: SplitSummary;
  distributions: {
    class_label: Record<string, number>;
    split: Record<string, number>;
  };
  sample_preview: Array<{
    sample_id: string;
    pair_key: string;
    dataset_name: string;
    original_text: string;
    cleaned_text: string;
    word_count: number;
    image_filename: string;
    image_format: string;
    image_width: number | null;
    image_height: number | null;
    label: 'REAL' | 'FAKE';
    split: string | null;
  }>;
}


