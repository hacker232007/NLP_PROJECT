import express from 'express';
import type { Request, Response } from 'express';
import { execFile } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { promisify } from 'node:util';
import { GoogleGenAI } from '@google/genai';
import dotenv from 'dotenv';
import { request as httpRequest } from 'node:http';

dotenv.config();

const execFileAsync = promisify(execFile);
const PORT = 3000;
const ROOT_DIR = process.cwd();
const PYTHON_CLI = path.join(ROOT_DIR, 'backend', 'app', 'cli_dataset.py');
const UPLOADS_DIR = path.join(ROOT_DIR, 'data', 'uploads');
const PYTHON_EXECUTABLE = path.join(
  ROOT_DIR,
  '.venv',
  'Scripts',
  'python.exe'
);
const PYTHON_BACKEND_URL = (process.env.PYTHON_BACKEND_URL || 'http://127.0.0.1:8001').replace(/\/$/, '');

fs.mkdirSync(UPLOADS_DIR, { recursive: true });

async function runPythonCli(args: string[]): Promise<Record<string, unknown>> {
  const { stdout } = await execFileAsync(PYTHON_EXECUTABLE, [PYTHON_CLI, ...args], {
    cwd: ROOT_DIR,
    maxBuffer: 25 * 1024 * 1024,
  });
  return JSON.parse(stdout.trim() || '{}') as Record<string, unknown>;
}

async function checkTruthLensFastApi(): Promise<Record<string, unknown> | null> {
  return new Promise((resolve) => {
    const url = `${PYTHON_BACKEND_URL}/api/health`;
    let settled = false;

    const finish = (data: Record<string, unknown> | null) => {
      if (settled) return;
      settled = true;
      resolve(data);
    };

    console.log('[FastAPI Diagnostic] PID:', process.pid);
    console.log('[FastAPI Diagnostic] URL:', url);

    const req = httpRequest(
      url,
      {
        method: 'GET',
        headers: {
          Accept: 'application/json',
        },
      },
      (response) => {
        console.log('[FastAPI Diagnostic] Response received:', {
          status: response.statusCode,
          headers: response.headers,
        });

        let body = '';

        response.setEncoding('utf8');

        response.on('data', (chunk: string) => {
          body += chunk;
        });

        response.on('aborted', () => {
          console.error('[FastAPI Diagnostic] Response aborted');
        });

        response.on('error', (error) => {
          console.error('[FastAPI Diagnostic] Response error:', error);
          finish(null);
        });

        response.on('close', () => {
          console.log('[FastAPI Diagnostic] Response closed');
        });

        response.on('end', () => {
          console.log('[FastAPI Diagnostic] Response ended. Body length:', body.length);

          try {
            if (response.statusCode !== 200) {
              console.error('[FastAPI Diagnostic] Non-200 status:', response.statusCode);
              finish(null);
              return;
            }

            const data = JSON.parse(body) as Record<string, unknown>;

            if (data.backend !== 'python_fastapi') {
              console.error('[FastAPI Diagnostic] Unexpected backend:', data.backend);
              finish(null);
              return;
            }

            console.log('[FastAPI Diagnostic] SUCCESS');
            finish(data);
          } catch (error) {
            console.error('[FastAPI Diagnostic] JSON parse error:', error);
            finish(null);
          }
        });
      }
    );

    req.on('socket', (socket) => {
      console.log('[FastAPI Diagnostic] Socket assigned');

      socket.on('connect', () => {
        console.log('[FastAPI Diagnostic] Socket connected:', {
          localAddress: socket.localAddress,
          localPort: socket.localPort,
          remoteAddress: socket.remoteAddress,
          remotePort: socket.remotePort,
        });
      });

      socket.on('close', (hadError) => {
        console.log('[FastAPI Diagnostic] Socket closed. Had error:', hadError);
      });

      socket.on('error', (error) => {
        console.error('[FastAPI Diagnostic] Socket error:', error);
      });
    });

    req.setTimeout(10000, () => {
      console.error('[FastAPI Diagnostic] Request timed out after 10 seconds');
      req.destroy();
      finish(null);
    });

    req.on('error', (error) => {
      console.error('[FastAPI Diagnostic] Request error:', error);
      finish(null);
    });

    req.end();
  });
}
async function probeFastApi(
  endpoint: string,
  init?: RequestInit
): Promise<globalThis.Response | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 120000);

  try {
    return await fetch(`${PYTHON_BACKEND_URL}${endpoint}`, {
      ...init,
      signal: controller.signal,
    });
  } catch (error) {
    console.error(`[FastAPI Proxy Error] ${endpoint}:`, error);
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function startServer() {
  const app = express();

  // Diagnostic route: register before every middleware.
  app.get('/__ping', (_req, res) => {
  console.log('[PING 1] Route entered');

  try {
    console.log('[PING 2] Before writeHead');

    res.writeHead(200, {
      'Content-Type': 'text/plain',
      'Connection': 'close',
    });

    console.log('[PING 3] After writeHead');

    res.flushHeaders();

    console.log('[PING 4] After flushHeaders');

    res.write('EXPRESS_WORKING');

    console.log('[PING 5] After write');

    res.end();

    console.log('[PING 6] After end', res.writableEnded);
  } catch (error) {
    console.error('[PING ERROR]', error);
  }
});
  app.use((req, res, next) => {
    console.log('[INCOMING REQUEST]', req.method, req.url);
    next();
  });

  app.use(express.json({ limit: '150mb' }));

  app.get('/api/health', async (_req: Request, res: Response) => {
  const fastApiData = await checkTruthLensFastApi();
  console.log('[Express Health Debug]', {
  fastApiData,
  backendUrl: PYTHON_BACKEND_URL,
});

  res.json({
    status: 'ok',
    fastapi_connected: Boolean(fastApiData),
    fastapi_url: PYTHON_BACKEND_URL,
    python_cli_available:
      fs.existsSync(PYTHON_EXECUTABLE) &&
      fs.existsSync(PYTHON_CLI),
    fastapi: fastApiData,
    device: fastApiData?.device ?? null,
    trained_checkpoints: fastApiData?.trained_checkpoints ?? 0,
    total_models: fastApiData?.total_models ?? 0,
    checkpoint_summary: fastApiData?.checkpoint_summary ?? null,
  });
});

  app.get('/api/overview', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/api/overview');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const data = await runPythonCli(['overview']);
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load overview' });
    }
  });

  app.get('/api/models', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/api/models');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const [imgData, txtData, fusionData] = await Promise.all([
        runPythonCli(['checkpoints']),
        runPythonCli(['text-models']),
        runPythonCli(['fusion-models']),
      ]);
      res.json({
        ...imgData,
        ...txtData,
        ...fusionData,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to inspect models registry' });
    }
  });

  app.get('/api/history', async (req: Request, res: Response) => {
    try {
      const limit = Number(req.query.limit || 25);
      const fastApiResp = await probeFastApi(`/api/history?limit=${encodeURIComponent(String(limit))}`);
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const overview = (await runPythonCli(['overview'])) as { detection_history?: unknown[] };
      res.json({ history: overview.detection_history || [] });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load prediction history' });
    }
  });

  app.get('/api/text-models', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/api/text-models');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const data = await runPythonCli(['text-models']);
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load text models registry' });
    }
  });

  app.get('/api/text-models/:modelId', async (req: Request, res: Response) => {
    try {
      const modelId = req.params.modelId;
      const fastApiResp = await probeFastApi(`/api/text-models/${encodeURIComponent(modelId)}`);
      if (fastApiResp) {
        res.status(fastApiResp.status).json(await fastApiResp.json());
        return;
      }
      const data = (await runPythonCli(['text-models'])) as { text_models?: Array<Record<string, unknown>> };
      const match = (data.text_models || []).find((m) => m.id === modelId);
      if (!match) {
        res.status(404).json({ error: `Unknown text model '${modelId}'.` });
        return;
      }
      res.json(match);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load text model details' });
    }
  });

  app.get('/api/registry', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/api/registry');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      res.json(await runPythonCli(['unified-registry']));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load unified model registry' });
    }
  });

  app.get('/api/models/image', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/api/models/image');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      res.json(await runPythonCli(['image-models']));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load CNN image models' });
    }
  });

  app.get('/api/models/comparison', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/api/models/comparison');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      res.json(await runPythonCli(['comparison']));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load model comparison metrics' });
    }
  });

  app.get('/api/models/best', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/api/models/best');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      res.json(await runPythonCli(['best-models']));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load best models' });
    }
  });

  app.post('/api/models/best/select', async (req: Request, res: Response) => {
    try {
      const { modality, modelId } = req.body as { modality?: string; modelId?: string | null };
      if (modality !== 'text' && modality !== 'image') {
        res.status(400).json({ error: "modality must be 'text' or 'image'." });
        return;
      }
      const fastApiResp = await probeFastApi('/api/models/best/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modality, model_id: modelId || null }),
      });
      if (fastApiResp) {
        res.status(fastApiResp.status).json(await fastApiResp.json());
        return;
      }
      const args = ['select-best', '--modality', modality];
      if (modelId) args.push('--model-id', modelId);
      res.json(await runPythonCli(args));
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to select best model' });
    }
  });

  const handleSubmitTraining = async (modality: 'text' | 'image', req: Request, res: Response) => {
    let tempConfigPath: string | null = null;
    try {
      const body = req.body as Record<string, unknown>;
      const snakePayload =
        modality === 'text'
          ? {
              models: body.models,
              dataset_id: body.datasetId ?? body.dataset_id ?? null,
              dataset_name: body.datasetName ?? body.dataset_name ?? null,
              epochs: body.epochs ?? 3,
              batch_size: body.batchSize ?? body.batch_size ?? 16,
              learning_rate: body.learningRate ?? body.learning_rate ?? 2e-5,
              max_length: body.maxLength ?? body.max_length ?? 256,
              warmup_ratio: body.warmupRatio ?? body.warmup_ratio ?? 0.1,
              early_stopping_patience: body.earlyStoppingPatience ?? body.early_stopping_patience ?? 2,
              fp16: body.fp16 ?? true,
              random_seed: body.randomSeed ?? body.random_seed ?? 42,
              model_version: body.modelVersion ?? body.model_version ?? 'v1.0.0',
            }
          : {
              models: body.models,
              dataset_id: body.datasetId ?? body.dataset_id ?? null,
              dataset_name: body.datasetName ?? body.dataset_name ?? null,
              epochs: body.epochs ?? 8,
              batch_size: body.batchSize ?? body.batch_size ?? 16,
              learning_rate: body.learningRate ?? body.learning_rate ?? 1e-4,
              weight_decay: body.weightDecay ?? body.weight_decay ?? 1e-4,
              early_stopping_patience: body.earlyStoppingPatience ?? body.early_stopping_patience ?? 2,
              use_class_weights: body.useClassWeights ?? body.use_class_weights ?? true,
              use_face_crop: body.useFaceCrop ?? body.use_face_crop ?? true,
              fp16: body.fp16 ?? true,
              random_seed: body.randomSeed ?? body.random_seed ?? 42,
              model_version: body.modelVersion ?? body.model_version ?? 'v1.0.0',
            };

      const fastApiResp = await probeFastApi(`/api/training/${modality}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(snakePayload),
      });
      if (fastApiResp) {
        res.status(fastApiResp.status).json(await fastApiResp.json());
        return;
      }

      tempConfigPath = path.join(UPLOADS_DIR, `train_cfg_${modality}_${Date.now()}.json`);
      fs.writeFileSync(tempConfigPath, JSON.stringify(snakePayload), 'utf-8');
      const result = await runPythonCli(['submit-training', '--modality', modality, '--config-file', tempConfigPath]);
      res.json(result);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : `Failed to submit ${modality} training configuration` });
    } finally {
      if (tempConfigPath && fs.existsSync(tempConfigPath)) {
        try {
          fs.unlinkSync(tempConfigPath);
        } catch {
          // ignore temp cleanup failure
        }
      }
    }
  };

  app.post('/api/training/text', (req: Request, res: Response) => handleSubmitTraining('text', req, res));
  app.post('/api/training/image', (req: Request, res: Response) => handleSubmitTraining('image', req, res));

  app.get('/api/training/jobs', async (req: Request, res: Response) => {
    try {
      const modality = req.query.modality ? String(req.query.modality) : '';
      const limit = Number(req.query.limit || 30);
      const qs = new URLSearchParams();
      if (modality) qs.set('modality', modality);
      qs.set('limit', String(limit));
      const fastApiResp = await probeFastApi(`/api/training/jobs?${qs.toString()}`);
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const args = ['training-jobs', '--limit', String(limit)];
      if (modality) args.push('--modality', modality);
      res.json(await runPythonCli(args));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list training jobs' });
    }
  });

  app.get('/api/dataset/list', async (req: Request, res: Response) => {
    try {
      const search = String(req.query.search || '');
      const datasetType = String(req.query.datasetType || req.query.type || 'all');
      const validationStatus = String(req.query.validationStatus || req.query.status || 'all');
      const fastApiResp = await probeFastApi(
        `/dataset/list?search=${encodeURIComponent(search)}&dataset_type=${encodeURIComponent(datasetType)}&validation_status=${encodeURIComponent(validationStatus)}`,
      );
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const data = await runPythonCli([
        'list-datasets',
        '--search',
        search,
        '--type',
        datasetType,
        '--status',
        validationStatus,
      ]);
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list datasets' });
    }
  });

  app.get('/api/dataset/summary', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/dataset/summary');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const data = await runPythonCli(['dataset-summary']);
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load dataset summary' });
    }
  });

  app.get('/api/dataset/text/summary', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/dataset/text/summary');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const data = await runPythonCli(['text-dataset-summary']);
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load text dataset summary' });
    }
  });

  app.get('/api/dataset/multimodal/summary', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/dataset/multimodal/summary');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const data = await runPythonCli(['multimodal-summary']);
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load multimodal dataset summary' });
    }
  });

  app.get('/api/dataset/multimodal/image/:sampleId', async (req: Request, res: Response) => {
    try {
      const info = (await runPythonCli(['get-mm-image', '--sample-id', req.params.sampleId])) as {
        file_path?: string;
      };
      if (!info.file_path || !fs.existsSync(info.file_path)) {
        res.status(404).json({ error: 'Multimodal image file not found.' });
        return;
      }
      res.sendFile(path.resolve(info.file_path));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to retrieve multimodal image' });
    }
  });

  app.post('/api/dataset/inspect-columns', async (req: Request, res: Response) => {
    let tempFilePath: string | null = null;
    try {
      const { filename, contentBase64 } = req.body as {
        filename?: string;
        contentBase64?: string;
      };
      if (!filename || !contentBase64) {
        res.status(400).json({ error: 'A .csv, .json, .jsonl, or .zip file is required for column inspection.' });
        return;
      }
      const ext = path.extname(filename).toLowerCase();
      if (!['.csv', '.json', '.jsonl', '.zip'].includes(ext)) {
        res.status(400).json({ error: 'Supported inspection formats: .csv, .json, .jsonl, .zip.' });
        return;
      }

      const cleanB64 = contentBase64.includes(',') ? contentBase64.split(',')[1] : contentBase64;
      const buf = Buffer.from(cleanB64, 'base64');

      const form = new FormData();
      form.append('file', new Blob([buf]), path.basename(filename));
      const fastApiResp = await probeFastApi('/dataset/inspect-columns', {
        method: 'POST',
        body: form,
      });
      if (fastApiResp) {
        const body = await fastApiResp.json();
        res.status(fastApiResp.status).json(body);
        return;
      }

      const safeName = `inspect_${Date.now()}_${path.basename(filename).replace(/[^a-zA-Z0-9._-]/g, '_')}`;
      tempFilePath = path.join(UPLOADS_DIR, safeName);
      fs.writeFileSync(tempFilePath, buf);
      const data = await runPythonCli(['inspect-columns', '--file', tempFilePath]);
      res.json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Column inspection failed' });
    } finally {
      if (tempFilePath && fs.existsSync(tempFilePath)) {
        try {
          fs.unlinkSync(tempFilePath);
        } catch {
          // ignore temp cleanup failure
        }
      }
    }
  });

  app.post('/api/dataset/text/upload', async (req: Request, res: Response) => {
    try {
      const {
        filename,
        contentBase64,
        datasetName,
        description,
        textColumn,
        labelColumn,
        sourceGroupColumn,
        autoSplit,
        trainRatio,
        valRatio,
        testRatio,
        randomSeed,
        stratify,
      } = req.body as {
        filename?: string;
        contentBase64?: string;
        datasetName?: string;
        description?: string;
        textColumn?: string;
        labelColumn?: string;
        sourceGroupColumn?: string;
        autoSplit?: boolean;
        trainRatio?: number;
        valRatio?: number;
        testRatio?: number;
        randomSeed?: number;
        stratify?: boolean;
      };
      if (!filename || !contentBase64) {
        res.status(400).json({ error: 'A .csv, .json, or .jsonl text dataset file is required.' });
        return;
      }
      const ext = path.extname(filename).toLowerCase();
      if (!['.csv', '.json', '.jsonl'].includes(ext)) {
        res.status(400).json({ error: 'Only .csv, .json, or .jsonl files are supported for text datasets.' });
        return;
      }

      const cleanB64 = contentBase64.includes(',') ? contentBase64.split(',')[1] : contentBase64;
      const buf = Buffer.from(cleanB64, 'base64');
      const safeName = `${Date.now()}_${path.basename(filename).replace(/[^a-zA-Z0-9._-]/g, '_')}`;
      const filePath = path.join(UPLOADS_DIR, safeName);
      fs.writeFileSync(filePath, buf);

      const args = ['ingest-text', '--file', filePath];
      if (datasetName?.trim()) args.push('--name', datasetName.trim());
      if (description?.trim()) args.push('--description', description.trim());
      if (textColumn?.trim()) args.push('--text-col', textColumn.trim());
      if (labelColumn?.trim()) args.push('--label-col', labelColumn.trim());
      if (sourceGroupColumn?.trim()) args.push('--group-col', sourceGroupColumn.trim());
      if (trainRatio !== undefined) args.push('--train-ratio', String(trainRatio));
      if (valRatio !== undefined) args.push('--val-ratio', String(valRatio));
      if (testRatio !== undefined) args.push('--test-ratio', String(testRatio));
      if (randomSeed !== undefined) args.push('--seed', String(randomSeed));
      if (stratify === false) args.push('--no-stratify');
      if (autoSplit === false) args.push('--no-split');

      const summary = await runPythonCli(args);
      res.json({ status: 'ok', summary });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Text dataset ingestion failed' });
    }
  });

  app.post('/api/dataset/multimodal/upload', async (req: Request, res: Response) => {
    try {
      const {
        filename,
        contentBase64,
        datasetName,
        description,
        textColumn,
        imageColumn,
        labelColumn,
        sampleIdColumn,
        imageLabelColumn,
        sourceGroupColumn,
        taskSubtype,
        autoSplit,
        trainRatio,
        valRatio,
        testRatio,
        randomSeed,
        stratify,
      } = req.body as {
        filename?: string;
        contentBase64?: string;
        datasetName?: string;
        description?: string;
        textColumn?: string;
        imageColumn?: string;
        labelColumn?: string;
        sampleIdColumn?: string;
        imageLabelColumn?: string;
        sourceGroupColumn?: string;
        taskSubtype?: string;
        autoSplit?: boolean;
        trainRatio?: number;
        valRatio?: number;
        testRatio?: number;
        randomSeed?: number;
        stratify?: boolean;
      };
      if (!filename || !contentBase64) {
        res.status(400).json({ error: 'A .zip (metadata + images) or .csv/.json/.jsonl file is required.' });
        return;
      }
      const ext = path.extname(filename).toLowerCase();
      if (!['.zip', '.csv', '.json', '.jsonl'].includes(ext)) {
        res.status(400).json({ error: 'Multimodal upload supports .zip, .csv, .json, or .jsonl.' });
        return;
      }

      const cleanB64 = contentBase64.includes(',') ? contentBase64.split(',')[1] : contentBase64;
      const buf = Buffer.from(cleanB64, 'base64');
      const safeName = `${Date.now()}_${path.basename(filename).replace(/[^a-zA-Z0-9._-]/g, '_')}`;
      const filePath = path.join(UPLOADS_DIR, safeName);
      fs.writeFileSync(filePath, buf);

      const args = ['ingest-multimodal', '--file', filePath];
      if (datasetName?.trim()) args.push('--name', datasetName.trim());
      if (description?.trim()) args.push('--description', description.trim());
      if (textColumn?.trim()) args.push('--text-col', textColumn.trim());
      if (imageColumn?.trim()) args.push('--image-col', imageColumn.trim());
      if (labelColumn?.trim()) args.push('--label-col', labelColumn.trim());
      if (sampleIdColumn?.trim()) args.push('--sample-id-col', sampleIdColumn.trim());
      if (imageLabelColumn?.trim()) args.push('--image-label-col', imageLabelColumn.trim());
      if (sourceGroupColumn?.trim()) args.push('--group-col', sourceGroupColumn.trim());
      if (taskSubtype?.trim()) args.push('--task-subtype', taskSubtype.trim());
      if (trainRatio !== undefined) args.push('--train-ratio', String(trainRatio));
      if (valRatio !== undefined) args.push('--val-ratio', String(valRatio));
      if (testRatio !== undefined) args.push('--test-ratio', String(testRatio));
      if (randomSeed !== undefined) args.push('--seed', String(randomSeed));
      if (stratify === false) args.push('--no-stratify');
      if (autoSplit === false) args.push('--no-split');

      const summary = await runPythonCli(args);
      res.json({ status: 'ok', summary });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Multimodal dataset ingestion failed' });
    }
  });

  app.get('/api/dataset/samples', async (_req: Request, res: Response) => {
    try {
      const samples = await runPythonCli(['samples']);
      res.json({ samples });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load image samples' });
    }
  });

  app.get('/api/dataset/image/:sampleId', async (req: Request, res: Response) => {
    try {
      const sample = (await runPythonCli(['get-sample', '--sample-id', req.params.sampleId])) as {
        file_path?: string;
      };
      if (!sample.file_path || !fs.existsSync(sample.file_path)) {
        res.status(404).json({ error: 'Image file not found.' });
        return;
      }
      res.sendFile(path.resolve(sample.file_path));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to retrieve image' });
    }
  });

  app.post('/api/dataset/upload-zip', async (req: Request, res: Response) => {
    try {
      const {
        filename,
        zipBase64,
        datasetName,
        description,
        licenseOrProvenance,
        manipulationType,
        taskSubtype,
        autoSplit,
        trainRatio,
        valRatio,
        testRatio,
        randomSeed,
        stratify,
      } = req.body as {
        filename?: string;
        zipBase64?: string;
        datasetName?: string;
        description?: string;
        licenseOrProvenance?: string;
        manipulationType?: string;
        taskSubtype?: string;
        autoSplit?: boolean;
        trainRatio?: number;
        valRatio?: number;
        testRatio?: number;
        randomSeed?: number;
        stratify?: boolean;
      };

      if (!filename || !zipBase64) {
        res.status(400).json({ error: 'A .zip file containing REAL/ and FAKE/ image folders is required.' });
        return;
      }
      if (path.extname(filename).toLowerCase() !== '.zip') {
        res.status(400).json({ error: 'Only .zip archives are accepted in ZIP upload mode.' });
        return;
      }

      const cleanB64 = zipBase64.includes(',') ? zipBase64.split(',')[1] : zipBase64;
      const buf = Buffer.from(cleanB64, 'base64');
      const safeName = `${Date.now()}_${path.basename(filename).replace(/[^a-zA-Z0-9._-]/g, '_')}`;
      const zipPath = path.join(UPLOADS_DIR, safeName);
      fs.writeFileSync(zipPath, buf);

      const args = ['ingest-zip', '--file', zipPath];
      if (datasetName?.trim()) args.push('--name', datasetName.trim());
      if (description?.trim()) args.push('--description', description.trim());
      if (licenseOrProvenance?.trim()) args.push('--provenance', licenseOrProvenance.trim());
      if (manipulationType?.trim()) args.push('--manipulation-type', manipulationType.trim());
      if (taskSubtype?.trim()) args.push('--task-subtype', taskSubtype.trim());
      if (trainRatio !== undefined) args.push('--train-ratio', String(trainRatio));
      if (valRatio !== undefined) args.push('--val-ratio', String(valRatio));
      if (testRatio !== undefined) args.push('--test-ratio', String(testRatio));
      if (randomSeed !== undefined) args.push('--seed', String(randomSeed));
      if (stratify === false) args.push('--no-stratify');
      if (autoSplit === false) args.push('--no-split');

      const summary = await runPythonCli(args);
      res.json({ status: 'ok', summary });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'ZIP image dataset ingestion failed' });
    }
  });

  app.post('/api/dataset/upload-images', async (req: Request, res: Response) => {
    try {
      const {
        images,
        datasetName,
        description,
        label,
        licenseOrProvenance,
        manipulationType,
        taskSubtype,
        sourceGroup,
        autoSplit,
        trainRatio,
        valRatio,
        testRatio,
        randomSeed,
        stratify,
      } = req.body as {
        images?: Array<{ filename: string; contentBase64: string }>;
        datasetName?: string;
        description?: string;
        label?: string;
        licenseOrProvenance?: string;
        manipulationType?: string;
        taskSubtype?: string;
        sourceGroup?: string;
        autoSplit?: boolean;
        trainRatio?: number;
        valRatio?: number;
        testRatio?: number;
        randomSeed?: number;
        stratify?: boolean;
      };

      if (!Array.isArray(images) || images.length === 0) {
        res.status(400).json({ error: 'Select at least one image (.jpg, .jpeg, .png, .webp).' });
        return;
      }
      const normLabel = (label || '').trim().toUpperCase();
      if (normLabel !== 'REAL' && normLabel !== 'FAKE') {
        res.status(400).json({ error: 'Class label must be REAL or FAKE.' });
        return;
      }

      const batchDir = path.join(UPLOADS_DIR, `batch_${Date.now()}`);
      fs.mkdirSync(batchDir, { recursive: true });
      const manifest: Array<{ path: string; filename: string }> = [];

      for (const item of images) {
        const fname = path.basename(item.filename || 'image.png').replace(/[^a-zA-Z0-9._-]/g, '_');
        const ext = path.extname(fname).toLowerCase();
        if (!['.jpg', '.jpeg', '.png', '.webp'].includes(ext)) continue;
        const cleanB64 = item.contentBase64.includes(',') ? item.contentBase64.split(',')[1] : item.contentBase64;
        const target = path.join(batchDir, fname);
        fs.writeFileSync(target, Buffer.from(cleanB64, 'base64'));
        manifest.push({ path: target, filename: fname });
      }

      if (manifest.length === 0) {
        res.status(400).json({ error: 'No valid .jpg, .jpeg, .png, or .webp files found.' });
        return;
      }

      const manifestPath = path.join(batchDir, 'manifest.json');
      fs.writeFileSync(manifestPath, JSON.stringify(manifest), 'utf-8');

      const args = ['ingest-images', '--manifest', manifestPath, '--label', normLabel];
      if (datasetName?.trim()) args.push('--name', datasetName.trim());
      if (description?.trim()) args.push('--description', description.trim());
      if (licenseOrProvenance?.trim()) args.push('--provenance', licenseOrProvenance.trim());
      if (manipulationType?.trim()) args.push('--manipulation-type', manipulationType.trim());
      if (taskSubtype?.trim()) args.push('--task-subtype', taskSubtype.trim());
      if (sourceGroup?.trim()) args.push('--source-group', sourceGroup.trim());
      if (trainRatio !== undefined) args.push('--train-ratio', String(trainRatio));
      if (valRatio !== undefined) args.push('--val-ratio', String(valRatio));
      if (testRatio !== undefined) args.push('--test-ratio', String(testRatio));
      if (randomSeed !== undefined) args.push('--seed', String(randomSeed));
      if (stratify === false) args.push('--no-stratify');
      if (autoSplit === false) args.push('--no-split');

      const summary = await runPythonCli(args);
      res.json({ status: 'ok', summary });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Image upload failed' });
    }
  });

  app.get('/api/dataset/:datasetId/details', async (req: Request, res: Response) => {
    try {
      const datasetId = req.params.datasetId;
      const fastApiResp = await probeFastApi(`/dataset/${encodeURIComponent(datasetId)}/details`);
      if (fastApiResp) {
        res.status(fastApiResp.status).json(await fastApiResp.json());
        return;
      }
      const data = await runPythonCli(['dataset-details', '--dataset-id', datasetId]);
      res.json(data);
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Dataset not found' });
    }
  });

  app.post('/api/dataset/:datasetId/split', async (req: Request, res: Response) => {
    try {
      const datasetId = req.params.datasetId;
      const { trainRatio, valRatio, testRatio, randomSeed, stratify } = req.body as {
        trainRatio?: number;
        valRatio?: number;
        testRatio?: number;
        randomSeed?: number;
        stratify?: boolean;
      };
      const fastApiResp = await probeFastApi(`/dataset/${encodeURIComponent(datasetId)}/split`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          train_ratio: trainRatio ?? 0.7,
          val_ratio: valRatio ?? 0.15,
          test_ratio: testRatio ?? 0.15,
          random_seed: randomSeed ?? 42,
          stratify: stratify !== false,
        }),
      });
      if (fastApiResp) {
        res.status(fastApiResp.status).json(await fastApiResp.json());
        return;
      }
      const args = [
        'resplit-dataset',
        '--dataset-id',
        datasetId,
        '--train-ratio',
        String(trainRatio ?? 0.7),
        '--val-ratio',
        String(valRatio ?? 0.15),
        '--test-ratio',
        String(testRatio ?? 0.15),
        '--seed',
        String(randomSeed ?? 42),
      ];
      if (stratify === false) args.push('--no-stratify');
      const data = await runPythonCli(args);
      res.json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Dataset resplit failed' });
    }
  });

  app.delete('/api/dataset/:datasetId', async (req: Request, res: Response) => {
    try {
      const datasetId = req.params.datasetId;
      const fastApiResp = await probeFastApi(`/dataset/${encodeURIComponent(datasetId)}`, {
        method: 'DELETE',
      });
      if (fastApiResp) {
        res.status(fastApiResp.status).json(await fastApiResp.json());
        return;
      }
      const data = await runPythonCli(['delete-dataset', '--dataset-id', datasetId]);
      res.json(data);
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Failed to delete dataset' });
    }
  });

  // Primary Function 1: Text Detection
  const handleTextDetect = async (req: Request, res: Response) => {
    try {
      const { text, modelId, includeExplainability, includeGemini } = req.body as {
        text?: string;
        modelId?: string;
        includeExplainability?: boolean;
        includeGemini?: boolean;
      };

      if (!text || text.trim().length < 3) {
        res.status(400).json({ error: 'Enter at least 3 characters of text content to classify as REAL or FAKE.' });
        return;
      }

      const fastApiResp = await probeFastApi('/api/detection/text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: text.trim(),
          model_id: modelId || null,
          include_explainability: includeExplainability !== false,
          include_gemini: Boolean(includeGemini),
        }),
      });

      if (fastApiResp) {
        const body = await fastApiResp.json();
        res.status(fastApiResp.status).json(body);
        return;
      }

      const registry = (await runPythonCli(['text-models'])) as {
        text_models?: Array<Record<string, unknown>>;
        trained_count?: number;
      };
      const trainedModels = (registry.text_models || []).filter((m) => m.checkpoint_available);

      res.json({
        detection_id: `pending-txt-${Date.now()}`,
        modality: 'text',
        status: trainedModels.length > 0 ? 'fastapi_offline' : 'model_not_trained',
        fastapi_connected: false,
        prediction: null,
        confidence: null,
        probabilities: null,
        risk_level: null,
        selected_model: null,
        available_models: registry.text_models || [],
        message:
          trainedModels.length > 0
            ? 'Trained NLP checkpoint(s) exist on disk, but FastAPI backend is not running. Start Python FastAPI (uvicorn app.main:app --port 8001) to execute real Text Detection.'
            : 'Model not trained or checkpoint unavailable. No trained NLP text checkpoints found in backend/checkpoints/text/.',
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Text detection failed' });
    }
  };

  app.post('/api/detection/text', handleTextDetect);
  app.post('/api/detect/text', handleTextDetect);

  // Primary Function 2: Image Detection
  const handleImageDetect = async (req: Request, res: Response) => {
    try {
      const { imageBase64, imageName, useFaceCrop, includeGradcam, gradcamModelId, includeGemini } = req.body as {
        imageBase64?: string;
        imageName?: string;
        useFaceCrop?: boolean;
        includeGradcam?: boolean;
        gradcamModelId?: string;
        includeGemini?: boolean;
      };

      if (!imageBase64 || !imageName) {
        res.status(400).json({ error: 'Upload an image (.jpg, .jpeg, .png, .webp) for deepfake detection.' });
        return;
      }

      const ext = path.extname(imageName).toLowerCase();
      if (!['.jpg', '.jpeg', '.png', '.webp'].includes(ext)) {
        res.status(400).json({ error: 'Unsupported image format. Use JPG, JPEG, PNG, or WEBP.' });
        return;
      }

      const cleanB64 = imageBase64.includes(',') ? imageBase64.split(',')[1] : imageBase64;
      const buf = Buffer.from(cleanB64, 'base64');

      const form = new FormData();
      form.append('image', new Blob([buf]), path.basename(imageName));
      form.append('use_face_crop', String(useFaceCrop !== false));
      form.append('include_gradcam', String(includeGradcam !== false));
      form.append('gradcam_model_id', gradcamModelId || '');
      form.append('include_gemini', String(Boolean(includeGemini)));

      const fastApiResp = await probeFastApi('/api/detection/image', {
        method: 'POST',
        body: form,
      });

      if (fastApiResp) {
        const body = await fastApiResp.json();
        res.status(fastApiResp.status).json(body);
        return;
      }

      const tmpPath = path.join(UPLOADS_DIR, `probe_${Date.now()}${ext}`);
      fs.writeFileSync(tmpPath, buf);
      const imageInfo = await runPythonCli(['inspect-image', '--file', tmpPath]);
      fs.unlinkSync(tmpPath);

      if (!imageInfo.valid) {
        res.status(400).json({ error: String(imageInfo.reason || 'Corrupted or invalid image file.') });
        return;
      }

      const ckpts = (await runPythonCli(['checkpoints'])) as {
        image_models: Array<Record<string, unknown>>;
      };

      const modelPredictions = ckpts.image_models.map((m) => ({
        model_id: m.id,
        name: m.name,
        status: m.checkpoint_available ? 'fastapi_offline' : 'model_not_trained',
        checkpoint_path: m.checkpoint_path,
        message: m.checkpoint_available
          ? 'Checkpoint found on disk. Start FastAPI server (uvicorn app.main:app --port 8001) to run PyTorch CNN inference.'
          : `Model not trained or checkpoint unavailable for ${String(m.name)}.`,
      }));

      res.json({
        analysis_id: `pending-img-${Date.now()}`,
        modality: 'image',
        status: 'model_not_trained',
        fastapi_connected: false,
        image_info: imageInfo,
        final_prediction: 'UNCERTAIN',
        confidence: null,
        selected_model: null,
        model_predictions: modelPredictions,
        message: 'Model not trained or checkpoint unavailable. No trained CNN image checkpoints found in backend/checkpoints/image/.',
        consensus_note: 'Model not trained or checkpoint unavailable. Cannot issue REAL or FAKE image prediction without a trained CNN checkpoint.',
        gradcam: {
          status: 'model_not_trained',
          model_id: gradcamModelId || 'efficientnet_b0',
          message: 'Model not trained or checkpoint unavailable for Grad-CAM heatmap generation.',
        },
        gemini_explanation: {
          status: 'no_model_predictions_available',
          summary: null,
          message: 'Gemini explanation assistant strictly requires verified Python CNN model predictions and refuses to fabricate classifications.',
        },
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Image analysis failed' });
    }
  };

  app.post('/api/detection/image', handleImageDetect);
  app.post('/api/detect/image', handleImageDetect);
  app.post('/api/analyze/image', handleImageDetect);

  // Primary Function 3: Multimodal Detection (Text + Associated Image)
  const handleMultimodalDetect = async (req: Request, res: Response) => {
    try {
      const { text, imageBase64, imageName, fusionStrategy, useFaceCrop, includeExplainability, includeGemini } =
        req.body as {
          text?: string;
          imageBase64?: string;
          imageName?: string;
          fusionStrategy?: 'late' | 'early';
          useFaceCrop?: boolean;
          includeExplainability?: boolean;
          includeGemini?: boolean;
        };

      if (!text || text.trim().length < 3 || !imageBase64 || !imageName) {
        res.status(400).json({ error: 'Both text content and its associated image are required for Multimodal Detection.' });
        return;
      }

      const ext = path.extname(imageName).toLowerCase();
      if (!['.jpg', '.jpeg', '.png', '.webp'].includes(ext)) {
        res.status(400).json({ error: 'Unsupported image format. Use JPG, JPEG, PNG, or WEBP.' });
        return;
      }

      const cleanB64 = imageBase64.includes(',') ? imageBase64.split(',')[1] : imageBase64;
      const buf = Buffer.from(cleanB64, 'base64');

      const form = new FormData();
      form.append('text', text.trim());
      form.append('image', new Blob([buf]), path.basename(imageName));
      form.append('fusion_strategy', fusionStrategy || 'late');
      form.append('use_face_crop', String(useFaceCrop !== false));
      form.append('include_explainability', String(includeExplainability !== false));
      form.append('include_gemini', String(Boolean(includeGemini)));

      const fastApiResp = await probeFastApi('/api/detection/multimodal', {
        method: 'POST',
        body: form,
      });

      if (fastApiResp) {
        const body = await fastApiResp.json();
        res.status(fastApiResp.status).json(body);
        return;
      }

      const tmpPath = path.join(UPLOADS_DIR, `probe_mm_${Date.now()}${ext}`);
      fs.writeFileSync(tmpPath, buf);
      const imageInfo = await runPythonCli(['inspect-image', '--file', tmpPath]);
      fs.unlinkSync(tmpPath);

      if (!imageInfo.valid) {
        res.status(400).json({ error: String(imageInfo.reason || 'Corrupted or invalid image file.') });
        return;
      }

      const [textCkpts, imgCkpts] = (await Promise.all([
        runPythonCli(['text-models']),
        runPythonCli(['checkpoints']),
      ])) as [
        { trained_count?: number; text_models?: Array<Record<string, unknown>> },
        { trained_count?: number; image_models?: Array<Record<string, unknown>> },
      ];

      const missing: string[] = [];
      if ((textCkpts.trained_count || 0) === 0) missing.push('text');
      if ((imgCkpts.trained_count || 0) === 0) missing.push('image');

      res.json({
        detection_id: `pending-mm-${Date.now()}`,
        modality: 'multimodal',
        status: missing.length > 0 ? 'model_not_trained' : 'fastapi_offline',
        fastapi_connected: false,
        image_info: imageInfo,
        final_prediction: null,
        confidence: null,
        probabilities: null,
        risk_level: null,
        fusion_strategy: fusionStrategy || 'late',
        missing_modalities: missing,
        message:
          missing.length > 0
            ? `Model not trained or checkpoint unavailable for modality: ${missing.join(' & ')}. Both trained NLP and CNN image checkpoints are required.`
            : 'Trained NLP and CNN checkpoints exist. Start Python FastAPI (uvicorn app.main:app --port 8001) to execute Multimodal Detection.',
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Multimodal detection failed' });
    }
  };

  app.post('/api/detection/multimodal', handleMultimodalDetect);
  app.post('/api/detect/multimodal', handleMultimodalDetect);

  app.post('/api/gemini/explain', async (req: Request, res: Response) => {
    try {
      const payload = (req.body.modelOutputs || req.body.imageOutputs || req.body) as Record<string, unknown>;
      const preds = (payload?.model_predictions as Array<Record<string, unknown>>) || [];
      const hasVerifiedOutput =
        payload?.status === 'ok' || preds.some((p) => p.status === 'ok');

      if (!hasVerifiedOutput) {
        res.status(422).json({
          status: 'no_model_predictions_available',
          message: 'Refusing to call Gemini without verified Python model predictions.',
        });
        return;
      }

      const ai = getGeminiClient();
      if (!ai) {
        res.status(503).json({
          status: 'gemini_key_missing',
          message: 'GEMINI_API_KEY is not configured in environment secrets.',
        });
        return;
      }

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents:
          'Summarize ONLY the verified Python classifier outputs, fusion weights, token attributions, or Grad-CAM metadata below. ' +
          'Never invent scores or claim manipulation without model evidence.\n\n' +
          JSON.stringify(payload, null, 2),
      });

      res.json({
        status: 'ok',
        model: 'gemini-4-hydrogen',
        summary: response.text,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Gemini explanation failed' });
    }
  });

  app.get('/api/experiments', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/experiments');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }

      const overview = (await runPythonCli(['overview'])) as Record<string, unknown>;
      const ds = (await runPythonCli(['dataset-summary'])) as {
        distributions: { split: Record<string, number> };
      };
      const textDs = (await runPythonCli(['text-dataset-summary'])) as {
        distributions: { split: Record<string, number> };
      };
      const ckpts = overview.checkpoints as {
        image_models: Array<{ checkpoint_available: boolean }>;
      };
      const textModelsOverview = overview.text_models as {
        trained_count?: number;
      };
      const testImgCount = ds.distributions?.split?.test || 0;
      const testTextCount = textDs.distributions?.split?.test || 0;
      const readyCnnCount = ckpts.image_models.filter((m) => m.checkpoint_available).length;
      const readyTextCount = textModelsOverview?.trained_count || 0;
      const savedRuns = (overview.latest_experiments as Array<Record<string, unknown>>) || [];

      const catalog = [
        {
          key: 'text_model_comparison',
          number: 1,
          title: 'Experiment 1: Text NLP & Baseline Benchmark',
          description:
            'Compares BERT, RoBERTa, DistilBERT, DeBERTa-v3, and TF-IDF + Logistic Regression on identical text splits to select the best NLP model by validation Macro F1.',
        },
        {
          key: 'four_model_comparison',
          number: 2,
          title: 'Experiment 2: Four CNN Image Model Comparison',
          description:
            'Evaluates XceptionNet, EfficientNet-B0, ResNet-50, and DenseNet-121 on identical test-split images across Accuracy, Precision, Recall, Macro F1, and Confusion Matrices.',
        },
        {
          key: 'multimodal_fusion_benchmark',
          number: 3,
          title: 'Experiment 3: Multimodal Early vs Late Fusion',
          description:
            'Combines the selected best NLP model and best CNN model via Early Fusion MLP and Late Fusion meta-classification, verifying improvement over unimodal baselines.',
        },
        {
          key: 'model_performance',
          number: 4,
          title: 'Experiment 4: Calibration, ROC-AUC & Latency Benchmark',
          description:
            'Compares ROC-AUC, PR-AUC, Expected Calibration Error (ECE), selective abstention coverage, model size (MB), and inference latency (ms).',
        },
        {
          key: 'error_analysis',
          number: 5,
          title: 'Experiment 5: Qualitative Error Analysis',
          description:
            'Catalogs misclassified and uncertain samples (short ambiguous text, compression artifacts, low sharpness, failed face crops) with failure causes.',
        },
        {
          key: 'gradcam_evaluation',
          number: 6,
          title: 'Experiment 6: Explainability Faithfulness (Token XAI & Grad-CAM)',
          description:
            'Measures Grad-CAM deletion faithfulness on CNN models and token perturbation consistency on trained NLP models.',
        },
      ];

      const experiments = catalog.map((exp) => {
        const missing: string[] = [];
        if (exp.key === 'text_model_comparison') {
          if (testTextCount === 0) missing.push('No test-split text samples ingested in Dataset Management');
          if (readyTextCount === 0) missing.push('No trained text model checkpoints in backend/checkpoints/text/');
        } else if (exp.key === 'multimodal_fusion_benchmark') {
          if (readyTextCount === 0) missing.push('No trained text model checkpoint available');
          if (readyCnnCount === 0) missing.push('No trained CNN image model checkpoint available');
        } else {
          if (testImgCount === 0) missing.push('No test-split images ingested in Dataset Management');
          if (readyCnnCount === 0) missing.push('No trained CNN checkpoints in backend/checkpoints/image/');
        }
        const lastRun = savedRuns.find((r) => r.experiment_key === exp.key) || null;
        return {
          ...exp,
          prerequisites_met: missing.length === 0,
          missing_prerequisites: missing,
          ready_models_count: exp.key === 'text_model_comparison' ? readyTextCount : readyCnnCount,
          last_run: lastRun,
        };
      });

      res.json({ experiments });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load experiments' });
    }
  });

  app.post('/api/experiments/run', async (req: Request, res: Response) => {
    try {
      const { experimentKey } = req.body as { experimentKey?: string };
      const fastApiResp = await probeFastApi('/experiments/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ experiment_key: experimentKey }),
      });
      if (fastApiResp) {
        res.status(fastApiResp.status).json(await fastApiResp.json());
        return;
      }
      res.status(409).json({
        status: 'prerequisites_missing',
        experiment_key: experimentKey,
        message: 'Python FastAPI backend and trained image checkpoints are required to run PyTorch evaluation experiments.',
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Experiment trigger failed' });
    }
  });

  app.get('/api/explainability/:sampleId', async (req: Request, res: Response) => {
    try {
      const sampleId = req.params.sampleId;
      const modelId = String(req.query.modelId || 'efficientnet_b0');
      const fastApiResp = await probeFastApi(`/explainability/${encodeURIComponent(sampleId)}?model_id=${encodeURIComponent(modelId)}`);
      if (fastApiResp) {
        res.status(fastApiResp.status).json(await fastApiResp.json());
        return;
      }
      const sample = (await runPythonCli(['get-sample', '--sample-id', sampleId])) as Record<string, unknown>;
      res.json({
        sample_id: sampleId,
        ground_truth: sample.label || null,
        image_url: sample.sample_id ? `/api/dataset/image/${encodeURIComponent(sampleId)}` : null,
        gradcam: {
          status: 'model_not_trained',
          model_id: modelId,
          message: 'Start Python FastAPI with trained image checkpoints to generate live Grad-CAM heatmaps and deletion faithfulness metrics.',
        },
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Explainability query failed' });
    }
  });

  app.get('/api/error-analysis', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/error-analysis');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const cases = (await runPythonCli(['error-cases'])) as unknown as Array<Record<string, unknown>>;
      res.json({
        total_cases: Array.isArray(cases) ? cases.length : 0,
        minimum_target: 15,
        cases: Array.isArray(cases) ? cases : [],
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load error analysis' });
    }
  });

  app.get('/api/reports', async (_req: Request, res: Response) => {
    try {
      const fastApiResp = await probeFastApi('/reports');
      if (fastApiResp && fastApiResp.ok) {
        res.json(await fastApiResp.json());
        return;
      }
      const [overview, dataset, textDataset, errorCases] = await Promise.all([
        runPythonCli(['overview']),
        runPythonCli(['dataset-summary']),
        runPythonCli(['text-dataset-summary']),
        runPythonCli(['error-cases']),
      ]);
      res.json({
        generated_from_real_db: true,
        dataset_summary: dataset,
        text_dataset_summary: textDataset,
        text_models: overview.text_models || null,
        image_models: overview.checkpoints || null,
        fusion_models: overview.fusion_models || [],
        model_evaluations: overview.evaluations || [],
        experiments: overview.latest_experiments || [],
        error_cases: Array.isArray(errorCases) ? errorCases : [],
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to generate report data' });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`TruthLens AI server running at http://0.0.0.0:${PORT}`);
  });
}

startServer();
