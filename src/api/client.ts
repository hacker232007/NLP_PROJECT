import type {
  BestModelsResponse,
  CheckpointsSummary,
  ColumnInspectionResponse,
  DatasetDetailsResponse,
  DatasetListResponse,
  DatasetSummary,
  DetectionHistoryItem,
  ErrorCaseItem,
  ExperimentItem,
  HealthResponse,
  ImageAnalysisResponse,
  ImageModelsResponse,
  ImageSample,
  MultimodalDatasetSummary,
  MultimodalDetectionResponse,
  OverviewResponse,
  TextDatasetSummary,
  TextDetectionResponse,
  TextModelsResponse,
  TrainingJobItem,
  TrainingJobsResponse,
} from '../types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const message =
      (data as { error?: string; detail?: string; message?: string }).error ||
      (data as { detail?: string }).detail ||
      (data as { message?: string }).message ||
      `Request failed (${res.status})`;
    throw new Error(message);
  }
  return data as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>('/api/health'),
  getOverview: () => requestJson<OverviewResponse>('/api/overview'),
  getModels: () => requestJson<CheckpointsSummary>('/api/models'),
  getRegistry: () => requestJson<Record<string, unknown>>('/api/registry'),
  getTextModels: () => requestJson<TextModelsResponse>('/api/text-models'),
  getImageModels: () => requestJson<ImageModelsResponse>('/api/models/image'),
  getBestModels: () => requestJson<BestModelsResponse>('/api/models/best'),
  selectBestModel: (payload: { modality: 'text' | 'image'; modelId?: string | null }) =>
    requestJson<BestModelsResponse>('/api/models/best/select', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  submitTextTraining: (payload: {
    models: string[];
    datasetId?: string;
    datasetName?: string;
    epochs: number;
    batchSize: number;
    learningRate: number;
    maxLength: number;
    warmupRatio: number;
    earlyStoppingPatience: number;
    fp16: boolean;
    randomSeed: number;
    modelVersion: string;
  }) =>
    requestJson<TrainingJobItem & { environment_note?: string }>('/api/training/text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  submitImageTraining: (payload: {
    models: string[];
    datasetId?: string;
    datasetName?: string;
    epochs: number;
    batchSize: number;
    learningRate: number;
    weightDecay: number;
    earlyStoppingPatience: number;
    useClassWeights: boolean;
    useFaceCrop: boolean;
    fp16: boolean;
    randomSeed: number;
    modelVersion: string;
  }) =>
    requestJson<TrainingJobItem & { environment_note?: string }>('/api/training/image', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getTrainingJobs: (modality?: 'text' | 'image', limit = 30) => {
    const sp = new URLSearchParams();
    if (modality) sp.set('modality', modality);
    sp.set('limit', String(limit));
    return requestJson<TrainingJobsResponse>(`/api/training/jobs?${sp.toString()}`);
  },
  getHistory: (limit = 25) =>
    requestJson<{ history: DetectionHistoryItem[] }>(`/api/history?limit=${encodeURIComponent(String(limit))}`),
  listDatasets: (params?: { search?: string; datasetType?: string; validationStatus?: string }) => {
    const sp = new URLSearchParams();
    if (params?.search) sp.set('search', params.search);
    if (params?.datasetType && params.datasetType !== 'all') sp.set('datasetType', params.datasetType);
    if (params?.validationStatus && params.validationStatus !== 'all') {
      sp.set('validationStatus', params.validationStatus);
    }
    const qs = sp.toString();
    return requestJson<DatasetListResponse>(`/api/dataset/list${qs ? `?${qs}` : ''}`);
  },
  getDatasetDetails: (datasetId: string) =>
    requestJson<DatasetDetailsResponse>(`/api/dataset/${encodeURIComponent(datasetId)}/details`),
  resplitDataset: (
    datasetId: string,
    payload: {
      trainRatio: number;
      valRatio: number;
      testRatio: number;
      randomSeed: number;
      stratify: boolean;
    },
  ) =>
    requestJson<DatasetDetailsResponse>(`/api/dataset/${encodeURIComponent(datasetId)}/split`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteDataset: (datasetId: string) =>
    requestJson<{ status: string; dataset_id: string; dataset_name: string; dataset_type: string }>(
      `/api/dataset/${encodeURIComponent(datasetId)}`,
      { method: 'DELETE' },
    ),
  inspectDatasetColumns: (payload: { filename: string; contentBase64: string }) =>
    requestJson<ColumnInspectionResponse>('/api/dataset/inspect-columns', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getDatasetSummary: () => requestJson<DatasetSummary>('/api/dataset/summary'),
  getTextDatasetSummary: () => requestJson<TextDatasetSummary>('/api/dataset/text/summary'),
  getMultimodalDatasetSummary: () => requestJson<MultimodalDatasetSummary>('/api/dataset/multimodal/summary'),
  getDatasetSamples: () => requestJson<{ samples: ImageSample[] }>('/api/dataset/samples'),
  uploadTextDataset: (payload: {
    filename: string;
    contentBase64: string;
    datasetName: string;
    description?: string;
    textColumn: string;
    labelColumn: string;
    sourceGroupColumn?: string;
    autoSplit: boolean;
    trainRatio?: number;
    valRatio?: number;
    testRatio?: number;
    randomSeed?: number;
    stratify?: boolean;
  }) =>
    requestJson<{ status: string; summary: TextDatasetSummary }>('/api/dataset/text/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  uploadMultimodalDataset: (payload: {
    filename: string;
    contentBase64: string;
    datasetName: string;
    description?: string;
    textColumn: string;
    imageColumn: string;
    labelColumn: string;
    sampleIdColumn?: string;
    imageLabelColumn?: string;
    sourceGroupColumn?: string;
    taskSubtype?: string;
    autoSplit: boolean;
    trainRatio?: number;
    valRatio?: number;
    testRatio?: number;
    randomSeed?: number;
    stratify?: boolean;
  }) =>
    requestJson<{ status: string; summary: MultimodalDatasetSummary }>('/api/dataset/multimodal/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  uploadZipDataset: (payload: {
    filename: string;
    zipBase64: string;
    datasetName: string;
    description?: string;
    licenseOrProvenance: string;
    manipulationType: string;
    taskSubtype?: string;
    autoSplit: boolean;
    trainRatio?: number;
    valRatio?: number;
    testRatio?: number;
    randomSeed?: number;
    stratify?: boolean;
  }) =>
    requestJson<{ status: string; summary: DatasetSummary }>('/api/dataset/upload-zip', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  uploadIndividualImages: (payload: {
    images: Array<{ filename: string; contentBase64: string }>;
    datasetName: string;
    description?: string;
    label: 'REAL' | 'FAKE';
    licenseOrProvenance: string;
    manipulationType: string;
    taskSubtype?: string;
    sourceGroup: string;
    autoSplit: boolean;
    trainRatio?: number;
    valRatio?: number;
    testRatio?: number;
    randomSeed?: number;
    stratify?: boolean;
  }) =>
    requestJson<{ status: string; summary: DatasetSummary }>('/api/dataset/upload-images', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  detectText: (payload: {
    text: string;
    modelId?: string;
    includeExplainability: boolean;
    includeGemini: boolean;
  }) =>
    requestJson<TextDetectionResponse>('/api/detection/text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  detectImage: (payload: {
    imageBase64: string;
    imageName: string;
    useFaceCrop: boolean;
    includeGradcam: boolean;
    gradcamModelId?: string;
    includeGemini: boolean;
  }) =>
    requestJson<ImageAnalysisResponse>('/api/detection/image', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  analyzeImage: (payload: {
    imageBase64: string;
    imageName: string;
    useFaceCrop: boolean;
    includeGradcam: boolean;
    gradcamModelId: string;
    includeGemini: boolean;
  }) =>
    requestJson<ImageAnalysisResponse>('/api/detection/image', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  detectMultimodal: (payload: {
    text: string;
    imageBase64: string;
    imageName: string;
    fusionStrategy: 'late' | 'early';
    useFaceCrop: boolean;
    includeExplainability: boolean;
    includeGemini: boolean;
  }) =>
    requestJson<MultimodalDetectionResponse>('/api/detection/multimodal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  detectConsistency: (text: string, image: File) => {
    const formData = new FormData();
    formData.append('text', text);
    formData.append('image', image);

    return requestJson<{
      analysis_id: string;
      status: string;
      prediction: 'MATCH' | 'MISMATCH';
      probabilities: { match: number; mismatch: number };
      threshold: number;
      clip_similarity: number;
      model: string;
      device: string;
      limitation: string;
    }>('/api/detection/consistency', {
      method: 'POST',
      body: formData,
    });
  },
  getExperiments: () => requestJson<{ experiments: ExperimentItem[] }>('/api/experiments'),
  runExperiment: (experimentKey: string) =>
    requestJson<Record<string, unknown>>('/api/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ experimentKey }),
    }),
  getExplainability: (sampleId: string, modelId = 'efficientnet_b0') =>
    requestJson<Record<string, unknown>>(
      `/api/explainability/${encodeURIComponent(sampleId)}?modelId=${encodeURIComponent(modelId)}`,
    ),
  getErrorAnalysis: () =>
    requestJson<{ total_cases: number; minimum_target: number; cases: ErrorCaseItem[] }>('/api/error-analysis'),
  getReports: () => requestJson<Record<string, unknown>>('/api/reports'),
};

