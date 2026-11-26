import { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  FileText,
  FolderArchive,
  GitBranch,
  ImagePlus,
  Layers,
  Loader2,
  Search,
  Trash2,
} from 'lucide-react';
import { api } from '../api/client';
import { DistributionBars } from '../components/Charts';
import { EmptyNotice, VerdictText } from '../components/StatusText';
import type {
  ColumnInspectionResponse,
  DatasetDetailsResponse,
  DatasetRegistryItem,
} from '../types';

type UploadMode = 'text' | 'zip' | 'images' | 'multimodal';

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DatasetManagementPage() {
  // Registry listing & filters
  const [datasets, setDatasets] = useState<DatasetRegistryItem[]>([]);
  const [totalDatasetsCount, setTotalDatasetsCount] = useState(0);
  const [loadingList, setLoadingList] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [typeFilter, setTypeFilter] = useState('all');
  const [statusFilter, setStatusFilter] = useState('all');

  // Selected dataset details
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [details, setDetails] = useState<DatasetDetailsResponse | null>(null);
  const [loadingDetails, setLoadingDetails] = useState(false);

  // Inline delete confirmation
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // Upload wizard state
  const [uploadMode, setUploadMode] = useState<UploadMode>('text');
  const [uploading, setUploading] = useState(false);
  const [datasetName, setDatasetName] = useState('');
  const [description, setDescription] = useState('');
  const [provenance, setProvenance] = useState('');

  // Image task separation
  const [taskSubtype, setTaskSubtype] = useState<
    'ai_generated_image' | 'face_swap_deepfake' | 'video_deepfake'
  >('ai_generated_image');
  const [manipulationType, setManipulationType] = useState('diffusion_synthesis');

  // Reproducible split controls (shared across upload & resplit)
  const [autoSplit, setAutoSplit] = useState(true);
  const [trainRatio, setTrainRatio] = useState(0.7);
  const [valRatio, setValRatio] = useState(0.15);
  const [testRatio, setTestRatio] = useState(0.15);
  const [randomSeed, setRandomSeed] = useState(42);
  const [stratify, setStratify] = useState(true);

  // Resplit controls for selected dataset
  const [resplitTrain, setResplitTrain] = useState(0.7);
  const [resplitVal, setResplitVal] = useState(0.15);
  const [resplitTest, setResplitTest] = useState(0.15);
  const [resplitSeed, setResplitSeed] = useState(42);
  const [resplitStratify, setResplitStratify] = useState(true);
  const [resplitting, setResplitting] = useState(false);

  // ZIP / Images upload state
  const [zipFile, setZipFile] = useState<File | null>(null);
  const [imageFiles, setImageFiles] = useState<File[]>([]);
  const [imageClass, setImageClass] = useState<'REAL' | 'FAKE'>('REAL');
  const [sourceGroup, setSourceGroup] = useState('');

  // Text & Multimodal schema inspection state
  const [tabularFile, setTabularFile] = useState<File | null>(null);
  const [tabularB64, setTabularB64] = useState<string>('');
  const [inspectingCols, setInspectingCols] = useState(false);
  const [colInspection, setColInspection] = useState<ColumnInspectionResponse | null>(null);
  const [textColumn, setTextColumn] = useState('text');
  const [labelColumn, setLabelColumn] = useState('label');
  const [imageColumn, setImageColumn] = useState('image_path');
  const [sampleIdColumn, setSampleIdColumn] = useState('');
  const [imageLabelColumn, setImageLabelColumn] = useState('');
  const [sourceGroupColumn, setSourceGroupColumn] = useState('');

  const [feedback, setFeedback] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const readFileAsDataUrl = (file: File): Promise<string> =>
    new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
      reader.readAsDataURL(file);
    });

  const loadDatasetDetails = useCallback(async (datasetId: string) => {
    setSelectedId(datasetId);
    setLoadingDetails(true);
    try {
      const data = await api.getDatasetDetails(datasetId);
      setDetails(data);
      const cfg = data.split_summary?.config;
      if (cfg) {
        setResplitTrain(cfg.train_ratio);
        setResplitVal(cfg.val_ratio);
        setResplitTest(cfg.test_ratio);
        setResplitSeed(cfg.random_seed);
        setResplitStratify(cfg.stratify);
      }
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Failed to load dataset details' });
    } finally {
      setLoadingDetails(false);
    }
  }, []);

  const loadDatasets = useCallback(
    async (selectDatasetId?: string | null) => {
      setLoadingList(true);
      try {
        const res = await api.listDatasets({
          search: searchQuery.trim() || undefined,
          datasetType: typeFilter,
          validationStatus: statusFilter,
        });
        setDatasets(res.datasets);
        setTotalDatasetsCount(res.total_datasets);

        const targetId = selectDatasetId || (selectedId && res.datasets.some((d) => d.dataset_id === selectedId) ? selectedId : res.datasets[0]?.dataset_id);
        if (targetId) {
          await loadDatasetDetails(targetId);
        } else {
          setSelectedId(null);
          setDetails(null);
        }
      } catch (err) {
        setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Failed to list datasets' });
      } finally {
        setLoadingList(false);
      }
    },
    [searchQuery, typeFilter, statusFilter, selectedId, loadDatasetDetails],
  );

  useEffect(() => {
    const timer = setTimeout(() => {
      loadDatasets();
    }, 150);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchQuery, typeFilter, statusFilter]);

  const handleInspectFile = async (file: File | null) => {
    setTabularFile(file);
    setColInspection(null);
    setTabularB64('');
    if (!file) return;

    setInspectingCols(true);
    setFeedback(null);
    try {
      const b64 = await readFileAsDataUrl(file);
      setTabularB64(b64);
      const info = await api.inspectDatasetColumns({ filename: file.name, contentBase64: b64 });
      setColInspection(info);
      if (info.detected.text_column) setTextColumn(info.detected.text_column);
      if (info.detected.label_column) setLabelColumn(info.detected.label_column);
      if (info.detected.image_column) setImageColumn(info.detected.image_column);
      if (info.detected.sample_id_column) setSampleIdColumn(info.detected.sample_id_column);
      if (info.detected.source_group_column) setSourceGroupColumn(info.detected.source_group_column);
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Column inspection failed' });
    } finally {
      setInspectingCols(false);
    }
  };

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setFeedback(null);

    if (autoSplit && Math.abs(trainRatio + valRatio + testRatio - 1.0) > 0.02) {
      setFeedback({ type: 'err', text: 'Train, Val, and Test split ratios must sum to 1.0.' });
      return;
    }

    setUploading(true);
    try {
      let ingestedId: string | undefined;
      let successMsg = '';

      if (uploadMode === 'text') {
        if (!tabularFile) throw new Error('Select a .csv, .json, or .jsonl text dataset file.');
        const b64 = tabularB64 || (await readFileAsDataUrl(tabularFile));
        const res = await api.uploadTextDataset({
          filename: tabularFile.name,
          contentBase64: b64,
          datasetName: datasetName.trim() || tabularFile.name.replace(/\.(csv|json|jsonl)$/i, ''),
          description: description.trim(),
          textColumn: textColumn.trim() || 'text',
          labelColumn: labelColumn.trim() || 'label',
          sourceGroupColumn: sourceGroupColumn.trim() || undefined,
          autoSplit,
          trainRatio,
          valRatio,
          testRatio,
          randomSeed,
          stratify,
        });
        ingestedId = res.summary.ingested_dataset_id;
        const rpt = res.summary.validation_report as Record<string, unknown> | undefined;
        successMsg = `Ingested text dataset: ${rpt?.valid_samples ?? res.summary.total_samples} valid rows (REAL=${rpt?.real_count ?? res.summary.real_count}, FAKE=${rpt?.fake_count ?? res.summary.fake_count}), ${rpt?.duplicate_count ?? res.summary.duplicate_count} duplicates & ${rpt?.invalid_count ?? res.summary.invalid_count} invalid rows logged.`;
        setTabularFile(null);
        setColInspection(null);
        setTabularB64('');
      } else if (uploadMode === 'zip') {
        if (!zipFile) throw new Error('Select a .zip archive containing REAL/ and FAKE/ folders.');
        const zipBase64 = await readFileAsDataUrl(zipFile);
        const res = await api.uploadZipDataset({
          filename: zipFile.name,
          zipBase64,
          datasetName: datasetName.trim() || zipFile.name.replace(/\.zip$/i, ''),
          description: description.trim(),
          licenseOrProvenance: provenance.trim() || 'documented_image_dataset',
          manipulationType,
          taskSubtype,
          autoSplit,
          trainRatio,
          valRatio,
          testRatio,
          randomSeed,
          stratify,
        });
        ingestedId = res.summary.ingested_dataset_id;
        const rpt = res.summary.validation_report as Record<string, unknown> | undefined;
        successMsg = `Ingested ${taskSubtype} ZIP dataset: ${rpt?.valid_samples ?? res.summary.total_images} valid images (REAL=${rpt?.real_count ?? res.summary.real_count}, FAKE=${rpt?.fake_count ?? res.summary.fake_count}), ${rpt?.invalid_count ?? res.summary.corrupted_count} invalid/unlabeled, ${rpt?.duplicate_count ?? res.summary.duplicate_count} SHA-256 duplicates.`;
        setZipFile(null);
      } else if (uploadMode === 'images') {
        if (imageFiles.length === 0) throw new Error('Select one or more .jpg, .jpeg, .png, or .webp images.');
        const images = await Promise.all(
          imageFiles.map(async (f) => ({
            filename: f.name,
            contentBase64: await readFileAsDataUrl(f),
          })),
        );
        const res = await api.uploadIndividualImages({
          images,
          datasetName: datasetName.trim() || 'manual_image_batch',
          description: description.trim(),
          label: imageClass,
          licenseOrProvenance: provenance.trim() || 'documented_image_upload',
          manipulationType: imageClass === 'FAKE' ? manipulationType : 'authentic',
          taskSubtype,
          sourceGroup,
          autoSplit,
          trainRatio,
          valRatio,
          testRatio,
          randomSeed,
          stratify,
        });
        ingestedId = res.summary.ingested_dataset_id;
        const rpt = res.summary.validation_report as Record<string, unknown> | undefined;
        successMsg = `Validated ${imageFiles.length} ${imageClass} (${taskSubtype}) image(s): ${rpt?.valid_samples ?? imageFiles.length} stored on disk.`;
        setImageFiles([]);
      } else {
        if (!tabularFile) throw new Error('Select a paired multimodal .zip (metadata + images) or .csv/.json/.jsonl file.');
        const b64 = tabularB64 || (await readFileAsDataUrl(tabularFile));
        const res = await api.uploadMultimodalDataset({
          filename: tabularFile.name,
          contentBase64: b64,
          datasetName: datasetName.trim() || tabularFile.name.replace(/\.(zip|csv|json|jsonl)$/i, ''),
          description: description.trim(),
          textColumn: textColumn.trim() || 'text',
          imageColumn: imageColumn.trim() || 'image_path',
          labelColumn: labelColumn.trim() || 'label',
          sampleIdColumn: sampleIdColumn.trim() || undefined,
          imageLabelColumn: imageLabelColumn.trim() || undefined,
          sourceGroupColumn: sourceGroupColumn.trim() || undefined,
          taskSubtype: 'multimodal_verification',
          autoSplit,
          trainRatio,
          valRatio,
          testRatio,
          randomSeed,
          stratify,
        });
        ingestedId = res.summary.ingested_dataset_id;
        const rpt = res.summary.validation_report as Record<string, unknown> | undefined;
        successMsg = `Ingested multimodal pairs: ${rpt?.valid_pairs ?? res.summary.total_pairs} aligned pairs (missing modality: ${rpt?.missing_modality_count ?? 0}, corrupted images: ${rpt?.corrupted_image_count ?? 0}, duplicates: ${rpt?.duplicate_pair_count ?? 0}).`;
        setTabularFile(null);
        setColInspection(null);
        setTabularB64('');
      }

      setFeedback({ type: 'ok', text: successMsg });
      setDatasetName('');
      setDescription('');
      await loadDatasets(ingestedId || null);
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Dataset upload failed' });
    } finally {
      setUploading(false);
    }
  };

  const handleResplit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedId) return;
    setFeedback(null);
    if (Math.abs(resplitTrain + resplitVal + resplitTest - 1.0) > 0.02) {
      setFeedback({ type: 'err', text: 'Train + Val + Test ratios must sum to 1.0.' });
      return;
    }
    setResplitting(true);
    try {
      const updated = await api.resplitDataset(selectedId, {
        trainRatio: resplitTrain,
        valRatio: resplitVal,
        testRatio: resplitTest,
        randomSeed: resplitSeed,
        stratify: resplitStratify,
      });
      setDetails(updated);
      await loadDatasets(selectedId);
      setFeedback({
        type: 'ok',
        text: `Re-split '${updated.dataset.dataset_name}' deterministically (seed=${resplitSeed}, leak-free=${String(updated.split_summary.leakage_audit.leak_free)}).`,
      });
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Resplit failed' });
    } finally {
      setResplitting(false);
    }
  };

  const handleDeleteDataset = async (datasetId: string) => {
    setDeletingId(datasetId);
    setFeedback(null);
    try {
      const res = await api.deleteDataset(datasetId);
      setConfirmDeleteId(null);
      setFeedback({
        type: 'ok',
        text: `Deleted ${res.dataset_type} dataset '${res.dataset_name}' from SQLite and disk.`,
      });
      if (selectedId === datasetId) {
        setSelectedId(null);
        setDetails(null);
      }
      await loadDatasets();
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Failed to delete dataset' });
    } finally {
      setDeletingId(null);
    }
  };

  const totalValidSamples = datasets.reduce((acc, d) => acc + d.valid_samples, 0);
  const totalReal = datasets.reduce((acc, d) => acc + d.real_count, 0);
  const totalFake = datasets.reduce((acc, d) => acc + d.fake_count, 0);
  const totalInvalid = datasets.reduce((acc, d) => acc + d.invalid_count, 0);
  const totalDuplicates = datasets.reduce((acc, d) => acc + d.duplicate_count, 0);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div>
          <h2 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
            Dataset Management &amp; Preprocessing Infrastructure
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Ingest, validate, inspect, and reproducibly split <span className="font-medium">Text</span>,{' '}
            <span className="font-medium">Image</span> (AI-generated vs face-swap separated), and paired{' '}
            <span className="font-medium">Multimodal</span> datasets in SQLite.
          </p>
        </div>
        <div className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
          {totalDatasetsCount} registered dataset(s) · {totalValidSamples} valid samples
        </div>
      </div>

      {/* Registry KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Registered Datasets</p>
          <p className="mt-1 font-mono text-xl font-semibold tabular-nums">{totalDatasetsCount}</p>
        </div>
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Valid Samples</p>
          <p className="mt-1 font-mono text-xl font-semibold tabular-nums">{totalValidSamples}</p>
        </div>
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">REAL / FAKE Balance</p>
          <p className="mt-1 font-mono text-xl font-semibold tabular-nums">
            <span className="text-emerald-700 dark:text-emerald-400">{totalReal}</span>
            <span className="text-slate-400 mx-1">/</span>
            <span className="text-rose-700 dark:text-rose-400">{totalFake}</span>
          </p>
        </div>
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Invalid / Missing Flagged</p>
          <p className="mt-1 font-mono text-xl font-semibold tabular-nums">{totalInvalid}</p>
        </div>
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-4 bg-white dark:bg-slate-900">
          <p className="text-xs text-slate-500 dark:text-slate-400">Duplicates Filtered</p>
          <p className="mt-1 font-mono text-xl font-semibold tabular-nums">{totalDuplicates}</p>
        </div>
      </div>

      {/* Mode Switcher */}
      <div className="inline-flex flex-wrap items-center gap-1 p-1 bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg">
        <button
          type="button"
          onClick={() => {
            setUploadMode('text');
            setColInspection(null);
            setTabularFile(null);
          }}
          className={`inline-flex items-center gap-2 px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
            uploadMode === 'text'
              ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100 shadow-sm'
              : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
          }`}
        >
          <FileText className="w-3.5 h-3.5" />
          Text Dataset (.csv / .json / .jsonl)
        </button>
        <button
          type="button"
          onClick={() => setUploadMode('zip')}
          className={`inline-flex items-center gap-2 px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
            uploadMode === 'zip'
              ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100 shadow-sm'
              : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
          }`}
        >
          <FolderArchive className="w-3.5 h-3.5" />
          Image ZIP (REAL/ &amp; FAKE/)
        </button>
        <button
          type="button"
          onClick={() => setUploadMode('images')}
          className={`inline-flex items-center gap-2 px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
            uploadMode === 'images'
              ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100 shadow-sm'
              : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
          }`}
        >
          <ImagePlus className="w-3.5 h-3.5" />
          Individual Images
        </button>
        <button
          type="button"
          onClick={() => {
            setUploadMode('multimodal');
            setColInspection(null);
            setTabularFile(null);
          }}
          className={`inline-flex items-center gap-2 px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
            uploadMode === 'multimodal'
              ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100 shadow-sm'
              : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          Multimodal Paired (Text + Image)
        </button>
      </div>

      {/* Upload & Preprocessing Form */}
      <form
        onSubmit={handleUploadSubmit}
        className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4"
      >
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label htmlFor="ds-name" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
              Dataset Name
            </label>
            <input
              id="ds-name"
              type="text"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
              placeholder={
                uploadMode === 'text'
                  ? 'e.g., liar_fake_news_v1'
                  : uploadMode === 'multimodal'
                    ? 'e.g., fakeddit_paired_subset'
                    : 'e.g., midjourney_vs_real_v1'
              }
              className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>
          <div className="md:col-span-2">
            <label htmlFor="ds-desc" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
              Dataset Description &amp; Provenance Notes
            </label>
            <input
              id="ds-desc"
              type="text"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Document collection scope, generator family, or source domain..."
              className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>
        </div>

        {(uploadMode === 'zip' || uploadMode === 'images') && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-1">
            <div>
              <label htmlFor="ds-task" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                Image Detection Task (Separated)
              </label>
              <select
                id="ds-task"
                value={taskSubtype}
                onChange={(e) =>
                  setTaskSubtype(
                    e.target.value as 'ai_generated_image' | 'face_swap_deepfake' | 'video_deepfake',
                  )
                }
                className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
              >
                <option value="ai_generated_image">AI-Generated Image Detection (Diffusion / GAN)</option>
                <option value="face_swap_deepfake">Face-Swap Deepfake Detection (FaceForensics++ / DFDC)</option>
                <option value="video_deepfake">Video Deepfake Frames Detection</option>
              </select>
            </div>
            <div>
              <label htmlFor="ds-manip" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                Manipulation / Synthesis Artifact Type
              </label>
              <select
                id="ds-manip"
                value={manipulationType}
                onChange={(e) => setManipulationType(e.target.value)}
                className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
              >
                <option value="diffusion_synthesis">Diffusion / GAN Synthesis</option>
                <option value="face_swap">Face Swap (Deepfakes / FaceSwap)</option>
                <option value="face_reenactment">Facial Reenactment (Face2Face / NeuralTextures)</option>
                <option value="inpainting">Localized Inpainting</option>
                <option value="unspecified">Mixed / Unspecified</option>
              </select>
            </div>
            <div>
              <label htmlFor="ds-prov" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                License / Source Provenance
              </label>
              <input
                id="ds-prov"
                type="text"
                value={provenance}
                onChange={(e) => setProvenance(e.target.value)}
                placeholder="e.g., CIFAKE / FaceForensics++ / Custom"
                className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
          </div>
        )}

        {uploadMode === 'zip' ? (
          <div>
            <label htmlFor="zip-input" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
              ZIP Archive (.zip containing <code className="font-mono">REAL/</code> and{' '}
              <code className="font-mono">FAKE/</code> image folders)
            </label>
            <input
              id="zip-input"
              type="file"
              accept=".zip,application/zip"
              onChange={(e) => setZipFile(e.target.files?.[0] || null)}
              className="w-full text-xs text-slate-600 dark:text-slate-400 file:mr-3 file:py-2 file:px-3 file:rounded-md file:border-0 file:text-xs file:font-medium file:bg-slate-100 dark:file:bg-slate-800 file:text-slate-800 dark:file:text-slate-200"
            />
          </div>
        ) : uploadMode === 'images' ? (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label htmlFor="img-class" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                Class Label
              </label>
              <select
                id="img-class"
                value={imageClass}
                onChange={(e) => setImageClass(e.target.value as 'REAL' | 'FAKE')}
                className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
              >
                <option value="REAL">REAL (Authentic)</option>
                <option value="FAKE">FAKE (AI-Generated / Deepfake)</option>
              </select>
            </div>
            <div>
              <label htmlFor="src-group" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                Source / Identity Group (prevents split leakage)
              </label>
              <input
                id="src-group"
                type="text"
                value={sourceGroup}
                onChange={(e) => setSourceGroup(e.target.value)}
                placeholder="e.g., subject_014 or generator_batch_2"
                className="w-full px-3 py-2 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label htmlFor="multi-img" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                Image Files (.jpg, .jpeg, .png, .webp)
              </label>
              <input
                id="multi-img"
                type="file"
                multiple
                accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                onChange={(e) => setImageFiles(Array.from(e.target.files || []))}
                className="w-full text-xs text-slate-600 dark:text-slate-400 file:mr-3 file:py-2 file:px-3 file:rounded-md file:border-0 file:text-xs file:font-medium file:bg-slate-100 dark:file:bg-slate-800 file:text-slate-800 dark:file:text-slate-200"
              />
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-end">
              <div>
                <label htmlFor="tabular-file" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  {uploadMode === 'text'
                    ? 'Text Dataset File (.csv, .json, .jsonl)'
                    : 'Paired Multimodal Archive or Manifest (.zip with metadata+images, or .csv/.json/.jsonl)'}
                </label>
                <input
                  id="tabular-file"
                  type="file"
                  accept={
                    uploadMode === 'text'
                      ? '.csv,.json,.jsonl,text/csv,application/json'
                      : '.zip,.csv,.json,.jsonl,application/zip,text/csv,application/json'
                  }
                  onChange={(e) => handleInspectFile(e.target.files?.[0] || null)}
                  className="w-full text-xs text-slate-600 dark:text-slate-400 file:mr-3 file:py-2 file:px-3 file:rounded-md file:border-0 file:text-xs file:font-medium file:bg-slate-100 dark:file:bg-slate-800 file:text-slate-800 dark:file:text-slate-200"
                />
              </div>
              {inspectingCols ? (
                <div className="text-xs text-slate-500 flex items-center gap-2 pb-2">
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  Inspecting columns and sampling rows in Python...
                </div>
              ) : colInspection ? (
                <div className="text-xs font-mono text-slate-600 dark:text-slate-400 pb-2">
                  Detected {colInspection.total_rows} rows · {colInspection.columns.length} column(s)
                  {colInspection.image_files_detected > 0 ? ` · ${colInspection.image_files_detected} ZIP images` : ''}
                </div>
              ) : null}
            </div>

            {/* Column Mapping Controls */}
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
              <div>
                <label htmlFor="txt-col" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  Text Column {colInspection?.ambiguous.text_column ? '(Verify)' : ''}
                </label>
                <input
                  id="txt-col"
                  type="text"
                  list="cols-datalist"
                  value={textColumn}
                  onChange={(e) => setTextColumn(e.target.value)}
                  placeholder="text"
                  className="w-full px-3 py-1.5 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                />
              </div>
              <div>
                <label htmlFor="lbl-col" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  Label Column (REAL / FAKE)
                </label>
                <input
                  id="lbl-col"
                  type="text"
                  list="cols-datalist"
                  value={labelColumn}
                  onChange={(e) => setLabelColumn(e.target.value)}
                  placeholder="label"
                  className="w-full px-3 py-1.5 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                />
              </div>
              {uploadMode === 'multimodal' ? (
                <>
                  <div>
                    <label htmlFor="img-col" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                      Image Path Column
                    </label>
                    <input
                      id="img-col"
                      type="text"
                      list="cols-datalist"
                      value={imageColumn}
                      onChange={(e) => setImageColumn(e.target.value)}
                      placeholder="image_path"
                      className="w-full px-3 py-1.5 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                    />
                  </div>
                  <div>
                    <label htmlFor="sid-col" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                      Pair / Sample ID Column (Optional)
                    </label>
                    <input
                      id="sid-col"
                      type="text"
                      list="cols-datalist"
                      value={sampleIdColumn}
                      onChange={(e) => setSampleIdColumn(e.target.value)}
                      placeholder="sample_id"
                      className="w-full px-3 py-1.5 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                    />
                  </div>
                </>
              ) : null}
              <div>
                <label htmlFor="grp-col" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  Source Group Column (Optional)
                </label>
                <input
                  id="grp-col"
                  type="text"
                  list="cols-datalist"
                  value={sourceGroupColumn}
                  onChange={(e) => setSourceGroupColumn(e.target.value)}
                  placeholder="source_group"
                  className="w-full px-3 py-1.5 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                />
              </div>
              {uploadMode === 'multimodal' ? (
                <div>
                  <label htmlFor="img-lbl-col" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                    Secondary Image Label Col (Optional)
                  </label>
                  <input
                    id="img-lbl-col"
                    type="text"
                    list="cols-datalist"
                    value={imageLabelColumn}
                    onChange={(e) => setImageLabelColumn(e.target.value)}
                    placeholder="image_label"
                    className="w-full px-3 py-1.5 text-sm rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  />
                </div>
              ) : null}
            </div>

            {colInspection && colInspection.columns.length > 0 ? (
              <datalist id="cols-datalist">
                {colInspection.columns.map((col) => (
                  <option key={col} value={col} />
                ))}
              </datalist>
            ) : null}

            {/* Live Schema Preview Table */}
            {colInspection && colInspection.preview_rows.length > 0 ? (
              <div className="border border-slate-200 dark:border-slate-800 rounded-md overflow-x-auto bg-slate-50 dark:bg-slate-950">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                      {colInspection.columns.map((c) => (
                        <th key={c} className="py-1.5 px-3 font-mono font-semibold whitespace-nowrap">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                    {colInspection.preview_rows.slice(0, 3).map((r, i) => (
                      <tr key={i}>
                        {colInspection.columns.map((c) => (
                          <td key={c} className="py-1.5 px-3 text-slate-700 dark:text-slate-300 max-w-xs truncate">
                            {r[c] || '—'}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : null}
          </div>
        )}

        {/* Reproducible Split Controls */}
        <div className="pt-3 border-t border-slate-200 dark:border-slate-800 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="inline-flex items-center gap-2 text-slate-700 dark:text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={autoSplit}
                onChange={(e) => setAutoSplit(e.target.checked)}
                className="rounded border-slate-300 dark:border-slate-700"
              />
              <span>Leak-free Split</span>
            </label>
            {autoSplit ? (
              <>
                <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-400">
                  <span>Train</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.1"
                    max="0.9"
                    value={trainRatio}
                    onChange={(e) => setTrainRatio(Number(e.target.value))}
                    className="w-16 px-2 py-1 font-mono rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
                  />
                </label>
                <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-400">
                  <span>Val</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.0"
                    max="0.5"
                    value={valRatio}
                    onChange={(e) => setValRatio(Number(e.target.value))}
                    className="w-16 px-2 py-1 font-mono rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
                  />
                </label>
                <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-400">
                  <span>Test</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.0"
                    max="0.5"
                    value={testRatio}
                    onChange={(e) => setTestRatio(Number(e.target.value))}
                    className="w-16 px-2 py-1 font-mono rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
                  />
                </label>
                <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-400">
                  <span>Seed</span>
                  <input
                    type="number"
                    value={randomSeed}
                    onChange={(e) => setRandomSeed(Number(e.target.value))}
                    className="w-16 px-2 py-1 font-mono rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
                  />
                </label>
                <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-400 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={stratify}
                    onChange={(e) => setStratify(e.target.checked)}
                    className="rounded border-slate-300 dark:border-slate-700"
                  />
                  <span>Stratified</span>
                </label>
              </>
            ) : null}
          </div>

          <button
            type="submit"
            disabled={uploading}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-md bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-50 whitespace-nowrap shrink-0 self-start lg:self-auto"
          >
            {uploading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : uploadMode === 'zip' ? (
              <FolderArchive className="w-3.5 h-3.5" />
            ) : uploadMode === 'images' ? (
              <ImagePlus className="w-3.5 h-3.5" />
            ) : uploadMode === 'multimodal' ? (
              <Layers className="w-3.5 h-3.5" />
            ) : (
              <FileText className="w-3.5 h-3.5" />
            )}
            {uploading ? 'Validating & Ingesting...' : 'Upload, Validate & Split Dataset'}
          </button>
        </div>

        {feedback ? (
          <div
            className={`p-3 rounded-md border text-xs flex items-start gap-2 ${
              feedback.type === 'ok'
                ? 'border-emerald-200 dark:border-emerald-900 bg-emerald-50 dark:bg-emerald-950/40 text-emerald-800 dark:text-emerald-300'
                : 'border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 text-rose-800 dark:text-rose-300'
            }`}
          >
            {feedback.type === 'ok' ? (
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
            ) : (
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            )}
            <span>{feedback.text}</span>
          </div>
        ) : null}
      </form>

      {/* Dataset Registry Catalog (Search, Filtering, Delete Confirmation) */}
      <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Uploaded Datasets Registry
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Inspect validation reports, reconfigure reproducible splits, or delete datasets cleanly.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search name, task, file..."
                className="pl-8 pr-3 py-1.5 text-xs rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 w-48"
              />
            </div>
            <select
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value)}
              aria-label="Filter by dataset type"
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              <option value="all">All Types</option>
              <option value="Text">Text</option>
              <option value="Image">Image</option>
              <option value="Multimodal">Multimodal</option>
            </select>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              aria-label="Filter by validation status"
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              <option value="all">All Validation</option>
              <option value="validated">Validated Clean</option>
              <option value="validated_with_warnings">With Warnings</option>
            </select>
          </div>
        </div>

        {loadingList ? (
          <div className="py-8 text-center text-xs text-slate-500 flex items-center justify-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin" />
            Loading dataset registry...
          </div>
        ) : datasets.length === 0 ? (
          <EmptyNotice
            title="No datasets match the active filter"
            description="Upload a Text (.csv/.json/.jsonl), Image (.zip or batch), or Multimodal paired dataset above to begin."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-4 font-semibold">Dataset &amp; Description</th>
                  <th className="py-2 pr-4 font-semibold">Type &amp; Task</th>
                  <th className="py-2 pr-4 font-semibold text-right">Samples</th>
                  <th className="py-2 pr-4 font-semibold text-right">REAL / FAKE</th>
                  <th className="py-2 pr-4 font-semibold text-right">Size</th>
                  <th className="py-2 pr-4 font-semibold">Validation</th>
                  <th className="py-2 pr-4 font-semibold">Uploaded</th>
                  <th className="py-2 font-semibold text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {datasets.map((ds) => {
                  const isSelected = selectedId === ds.dataset_id;
                  return (
                    <tr
                      key={ds.dataset_id}
                      className={isSelected ? 'bg-indigo-50/50 dark:bg-indigo-950/20' : ''}
                    >
                      <td className="py-2.5 pr-4">
                        <div className="font-medium text-slate-900 dark:text-slate-100">{ds.dataset_name}</div>
                        <div className="text-slate-500 dark:text-slate-400 truncate max-w-xs">
                          {ds.description || ds.source_filename}
                        </div>
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-slate-700 dark:text-slate-300 whitespace-nowrap">
                        {ds.dataset_type}
                        {ds.task_subtype ? ` · ${ds.task_subtype}` : ''}
                      </td>
                      <td className="py-2.5 pr-4 text-right font-mono tabular-nums">
                        {ds.valid_samples}
                        <span className="text-slate-400"> / {ds.total_rows}</span>
                      </td>
                      <td className="py-2.5 pr-4 text-right font-mono tabular-nums whitespace-nowrap">
                        <span className="text-emerald-700 dark:text-emerald-400">{ds.real_count}</span>
                        <span className="text-slate-400 mx-1">/</span>
                        <span className="text-rose-700 dark:text-rose-400">{ds.fake_count}</span>
                      </td>
                      <td className="py-2.5 pr-4 text-right font-mono tabular-nums whitespace-nowrap">
                        {formatBytes(ds.dataset_size_bytes)}
                      </td>
                      <td className="py-2.5 pr-4 whitespace-nowrap">
                        <span
                          className={`font-medium ${
                            ds.validation_status === 'validated'
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-amber-700 dark:text-amber-400'
                          }`}
                        >
                          {ds.validation_status === 'validated'
                            ? 'Validated'
                            : `Warnings (${ds.invalid_count} inv · ${ds.duplicate_count} dup)`}
                        </span>
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-slate-500 dark:text-slate-400 whitespace-nowrap">
                        {ds.created_at.slice(0, 10)}
                      </td>
                      <td className="py-2.5 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => loadDatasetDetails(ds.dataset_id)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-200 dark:border-slate-700 text-xs hover:bg-slate-100 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
                          >
                            <Eye className="w-3 h-3" />
                            Inspect
                          </button>
                          {confirmDeleteId === ds.dataset_id ? (
                            <div className="inline-flex items-center gap-1">
                              <button
                                type="button"
                                disabled={deletingId === ds.dataset_id}
                                onClick={() => handleDeleteDataset(ds.dataset_id)}
                                className="px-2 py-1 rounded bg-rose-600 text-white text-xs hover:bg-rose-700 whitespace-nowrap shrink-0"
                              >
                                {deletingId === ds.dataset_id ? 'Deleting...' : 'Confirm'}
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="px-2 py-1 rounded border border-slate-200 dark:border-slate-700 text-xs whitespace-nowrap shrink-0"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(ds.dataset_id)}
                              className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 dark:border-slate-700 text-rose-600 dark:text-rose-400 hover:bg-rose-50 dark:hover:bg-rose-950/40 whitespace-nowrap shrink-0"
                            >
                              <Trash2 className="w-3 h-3" />
                              Delete
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Selected Dataset Detailed Inspector */}
      {loadingDetails ? (
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-8 bg-white dark:bg-slate-900 text-center text-xs text-slate-500 flex items-center justify-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin" />
          Loading validation report, leakage audit, and sample previews...
        </div>
      ) : details ? (
        <div className="space-y-6">
          {/* Validation Report + Reproducible Split Configurator */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Validation Report */}
            <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Validation Report · {details.dataset.dataset_name}
                </h3>
                <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
                  {details.dataset.dataset_type}
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div>
                  <span className="text-slate-500 dark:text-slate-400 block">Valid / Total</span>
                  <span className="font-mono font-semibold tabular-nums">
                    {details.dataset.valid_samples} / {details.dataset.total_rows}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 dark:text-slate-400 block">Duplicates Skipped</span>
                  <span className="font-mono font-semibold tabular-nums">{details.dataset.duplicate_count}</span>
                </div>
                <div>
                  <span className="text-slate-500 dark:text-slate-400 block">Invalid / Corrupted</span>
                  <span className="font-mono font-semibold tabular-nums">{details.dataset.invalid_count}</span>
                </div>
                <div>
                  <span className="text-slate-500 dark:text-slate-400 block">Missing Modality</span>
                  <span className="font-mono font-semibold tabular-nums">
                    {details.dataset.missing_modality_count}
                  </span>
                </div>
              </div>

              {/* Detailed Breakdown */}
              <div className="text-xs border-t border-slate-200 dark:border-slate-800 pt-3 space-y-1.5 text-slate-600 dark:text-slate-400">
                {details.dataset.dataset_type === 'Text' ? (
                  <>
                    <div className="flex justify-between font-mono">
                      <span>Missing Text / Empty Short:</span>
                      <span>
                        {String(details.validation_report.missing_text_count ?? 0)} /{' '}
                        {String(details.validation_report.empty_text_count ?? 0)}
                      </span>
                    </div>
                    <div className="flex justify-between font-mono">
                      <span>Missing Label / Invalid Label:</span>
                      <span>
                        {String(details.validation_report.missing_label_count ?? 0)} /{' '}
                        {String(details.validation_report.invalid_label_count ?? 0)}
                      </span>
                    </div>
                    <div className="flex justify-between font-mono">
                      <span>Exact Dup / Near Dup:</span>
                      <span>
                        {String(details.validation_report.exact_duplicate_count ?? 0)} /{' '}
                        {String(details.validation_report.near_duplicate_count ?? 0)}
                      </span>
                    </div>
                    {details.validation_report.text_length_stats ? (
                      <div className="flex justify-between font-mono">
                        <span>Word Length (min / avg / max):</span>
                        <span>
                          {String((details.validation_report.text_length_stats as Record<string, unknown>).min_words ?? 0)} /{' '}
                          {String((details.validation_report.text_length_stats as Record<string, unknown>).avg_words ?? 0)} /{' '}
                          {String((details.validation_report.text_length_stats as Record<string, unknown>).max_words ?? 0)}
                        </span>
                      </div>
                    ) : null}
                  </>
                ) : details.dataset.dataset_type === 'Multimodal' ? (
                  <>
                    <div className="flex justify-between font-mono">
                      <span>Missing Text / Image Path / Missing File:</span>
                      <span>
                        {String(details.validation_report.missing_text_count ?? 0)} /{' '}
                        {String(details.validation_report.missing_image_path_count ?? 0)} /{' '}
                        {String(details.validation_report.missing_image_file_count ?? 0)}
                      </span>
                    </div>
                    <div className="flex justify-between font-mono">
                      <span>Corrupted Image / Incompatible Labels:</span>
                      <span>
                        {String(details.validation_report.corrupted_image_count ?? 0)} /{' '}
                        {String(details.validation_report.incompatible_label_count ?? 0)}
                      </span>
                    </div>
                  </>
                ) : (
                  <>
                    <div className="flex justify-between font-mono">
                      <span>Image Task Subtype:</span>
                      <span>{details.dataset.task_subtype || 'ai_generated_image'}</span>
                    </div>
                    <div className="flex justify-between font-mono">
                      <span>Corrupted / Unlabeled Folder:</span>
                      <span>
                        {String(details.validation_report.corrupted_image_count ?? 0)} /{' '}
                        {String(details.validation_report.unlabeled_image_count ?? 0)}
                      </span>
                    </div>
                  </>
                )}
              </div>

              {/* Flagged Issues Sample */}
              {Array.isArray(details.validation_report.issues_sample) &&
              details.validation_report.issues_sample.length > 0 ? (
                <div className="border-t border-slate-200 dark:border-slate-800 pt-3 space-y-1.5">
                  <p className="text-xs font-medium text-slate-700 dark:text-slate-300">
                    Flagged Validation Issues ({details.validation_report.issues_sample.length} sampled)
                  </p>
                  <div className="max-h-36 overflow-y-auto divide-y divide-slate-100 dark:divide-slate-800 text-xs">
                    {(details.validation_report.issues_sample as Array<Record<string, unknown>>).map((iss, idx) => (
                      <div key={idx} className="py-1 flex justify-between gap-3">
                        <span className="font-mono text-amber-700 dark:text-amber-400 shrink-0">
                          {String(iss.issue || 'issue')}
                        </span>
                        <span className="text-slate-600 dark:text-slate-400 truncate">
                          {String(iss.detail || iss.item || '')}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ) : null}
            </div>

            {/* Reproducible Splitting & Leakage Audit */}
            <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
                  <GitBranch className="w-4 h-4 text-indigo-600 dark:text-indigo-400" />
                  Reproducible Split &amp; Leakage Audit
                </h3>
                <span
                  className={`font-mono text-xs font-medium ${
                    details.split_summary.leakage_audit.leak_free
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : 'text-rose-700 dark:text-rose-400'
                  }`}
                >
                  {details.split_summary.leakage_audit.leak_free ? 'Leak-Free Verified' : 'Overlap Detected'}
                </span>
              </div>

              <div className="grid grid-cols-3 gap-3 text-xs">
                {(['train', 'val', 'test'] as const).map((sp) => {
                  const s = details.split_summary.splits[sp];
                  return (
                    <div
                      key={sp}
                      className="p-2.5 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950"
                    >
                      <span className="uppercase font-mono text-[11px] text-slate-500">{sp}</span>
                      <p className="font-mono text-base font-semibold tabular-nums mt-0.5">{s.total}</p>
                      <p className="font-mono text-[11px] text-slate-500 tabular-nums">
                        R:{s.REAL} · F:{s.FAKE}
                      </p>
                    </div>
                  );
                })}
              </div>

              <div className="grid grid-cols-3 gap-2 text-xs font-mono text-slate-600 dark:text-slate-400">
                <div>Group Overlap: {details.split_summary.leakage_audit.source_group_overlap_count}</div>
                <div>Dup Overlap: {details.split_summary.leakage_audit.duplicate_hash_overlap_count}</div>
                <div>Pair Mismatch: {details.split_summary.leakage_audit.pair_split_mismatch_count}</div>
              </div>

              <form
                onSubmit={handleResplit}
                className="border-t border-slate-200 dark:border-slate-800 pt-3 flex flex-wrap items-end gap-2.5 text-xs"
              >
                <label className="block">
                  <span className="text-slate-500 block mb-1">Train</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.1"
                    max="0.9"
                    value={resplitTrain}
                    onChange={(e) => setResplitTrain(Number(e.target.value))}
                    className="w-16 px-2 py-1 font-mono rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
                  />
                </label>
                <label className="block">
                  <span className="text-slate-500 block mb-1">Val</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.0"
                    max="0.5"
                    value={resplitVal}
                    onChange={(e) => setResplitVal(Number(e.target.value))}
                    className="w-16 px-2 py-1 font-mono rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
                  />
                </label>
                <label className="block">
                  <span className="text-slate-500 block mb-1">Test</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.0"
                    max="0.5"
                    value={resplitTest}
                    onChange={(e) => setResplitTest(Number(e.target.value))}
                    className="w-16 px-2 py-1 font-mono rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
                  />
                </label>
                <label className="block">
                  <span className="text-slate-500 block mb-1">Seed</span>
                  <input
                    type="number"
                    value={resplitSeed}
                    onChange={(e) => setResplitSeed(Number(e.target.value))}
                    className="w-16 px-2 py-1 font-mono rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950"
                  />
                </label>
                <label className="inline-flex items-center gap-1.5 pb-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={resplitStratify}
                    onChange={(e) => setResplitStratify(e.target.checked)}
                    className="rounded border-slate-300 dark:border-slate-700"
                  />
                  <span>Stratify</span>
                </label>
                <button
                  type="submit"
                  disabled={resplitting}
                  className="ml-auto px-3 py-1.5 rounded-md bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 font-medium hover:opacity-90 disabled:opacity-50 whitespace-nowrap shrink-0"
                >
                  {resplitting ? 'Splitting...' : 'Re-Run Split'}
                </button>
              </form>
            </div>
          </div>

          {/* Distributions */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <DistributionBars
              title="Class Distribution (REAL vs FAKE)"
              data={{ REAL: details.dataset.real_count, FAKE: details.dataset.fake_count }}
            />
            <DistributionBars
              title="Split Allocation"
              data={{
                train: details.split_summary.splits.train.total,
                val: details.split_summary.splits.val.total,
                test: details.split_summary.splits.test.total,
              }}
            />
          </div>

          {/* Sample Previews */}
          <div className="border border-slate-200 dark:border-slate-800 rounded-lg p-5 bg-white dark:bg-slate-900 space-y-4">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Dataset Sample Preview ({details.sample_preview.length} shown)
            </h3>

            {details.dataset.dataset_type === 'Image' ? (
              <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-4">
                {details.sample_preview.map((s) => (
                  <div
                    key={String(s.sample_id)}
                    className="border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden bg-slate-50 dark:bg-slate-950 text-xs"
                  >
                    <img
                      src={`/api/dataset/image/${encodeURIComponent(String(s.sample_id))}`}
                      alt={String(s.filename || s.sample_id)}
                      className="w-full h-28 object-cover"
                      referrerPolicy="no-referrer"
                    />
                    <div className="p-2 space-y-1">
                      <VerdictText verdict={String(s.label)} />
                      <p className="font-mono text-slate-600 dark:text-slate-400 truncate">
                        {String(s.filename)}
                      </p>
                      <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        {String(s.width)}x{String(s.height)} · {String(s.split || 'unsplit')}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            ) : details.dataset.dataset_type === 'Text' ? (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                      <th className="py-2 pr-4 font-semibold">Sample ID</th>
                      <th className="py-2 pr-4 font-semibold">Label</th>
                      <th className="py-2 pr-4 font-semibold">Split</th>
                      <th className="py-2 pr-4 font-semibold text-right">Words</th>
                      <th className="py-2 pr-4 font-semibold">Original Text (XAI)</th>
                      <th className="py-2 font-semibold">Preprocessed Text</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {details.sample_preview.map((s) => (
                      <tr key={String(s.sample_id)}>
                        <td className="py-2 pr-4 font-mono whitespace-nowrap">{String(s.sample_id)}</td>
                        <td className="py-2 pr-4">
                          <VerdictText verdict={String(s.label)} />
                        </td>
                        <td className="py-2 pr-4 font-mono">{String(s.split || 'unsplit')}</td>
                        <td className="py-2 pr-4 text-right font-mono tabular-nums">{String(s.word_count)}</td>
                        <td className="py-2 pr-4 text-slate-700 dark:text-slate-300 max-w-xs truncate">
                          {String(s.text_content || '')}
                        </td>
                        <td className="py-2 text-slate-500 dark:text-slate-400 max-w-xs truncate">
                          {String(s.cleaned_text || '')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                      <th className="py-2 pr-4 font-semibold">Image</th>
                      <th className="py-2 pr-4 font-semibold">Pair Key</th>
                      <th className="py-2 pr-4 font-semibold">Label</th>
                      <th className="py-2 pr-4 font-semibold">Split</th>
                      <th className="py-2 pr-4 font-semibold">Dimensions</th>
                      <th className="py-2 font-semibold">Paired Text</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {details.sample_preview.map((s) => (
                      <tr key={String(s.sample_id)}>
                        <td className="py-2 pr-4">
                          <img
                            src={`/api/dataset/multimodal/image/${encodeURIComponent(String(s.sample_id))}`}
                            alt={String(s.image_filename || s.sample_id)}
                            className="w-12 h-12 object-cover rounded border border-slate-200 dark:border-slate-800"
                            referrerPolicy="no-referrer"
                          />
                        </td>
                        <td className="py-2 pr-4 font-mono whitespace-nowrap">{String(s.pair_key)}</td>
                        <td className="py-2 pr-4">
                          <VerdictText verdict={String(s.label)} />
                        </td>
                        <td className="py-2 pr-4 font-mono">{String(s.split || 'unsplit')}</td>
                        <td className="py-2 pr-4 font-mono tabular-nums whitespace-nowrap">
                          {String(s.image_width)}x{String(s.image_height)} · {String(s.image_format)}
                        </td>
                        <td className="py-2 text-slate-700 dark:text-slate-300 max-w-md truncate">
                          {String(s.original_text || '')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      ) : null}
    </div>
  );
}
