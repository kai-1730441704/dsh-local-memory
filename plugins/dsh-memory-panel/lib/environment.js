import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(__dirname, '..', '..', '..');
export const DEFAULT_WORKER_SCRIPT = path.resolve(__dirname, '../../../runtime/sandbox_v2/worker_v2.py');

export const BACKOFF_SCHEDULE_MS = [1000, 2000, 5000, 15000];
export const DEFAULT_RECALL_GUARD_MS = 450;
export const MAX_PENDING_RPCS = 32;
export const WARMING_PROBE_INTERVAL_MS = 1000;
export const WARMING_PROBE_MAX_ATTEMPTS = 10;
const USER_LIMIT_BYTES = 8192;
const MEMORY_LIMIT_BYTES = 17408;

export function buildSandboxAllowedRoots(dbPath, hotDir, workerScript = '') {
  const candidates = [];
  const rawEnv = String(process.env.DSH_MEM_ALLOWED_ROOTS || '').trim();
  if (rawEnv) {
    for (const part of rawEnv.split(path.delimiter)) {
      if (part && part.trim()) candidates.push({ dir: part.trim(), fromEnv: true });
    }
  }
  if (dbPath && dbPath !== ':memory:') candidates.push({ dir: path.dirname(dbPath), fromEnv: false });
  if (hotDir) candidates.push({ dir: hotDir, fromEnv: false });
  const tmpNorm = path.resolve(os.tmpdir()).toLowerCase();
  const baselineDb = workerScript
    ? path.resolve(path.dirname(workerScript), '..', 'mem.sqlite')
    : '';
  const baselineNorm = baselineDb
    ? (process.platform === 'win32' ? baselineDb.toLowerCase() : baselineDb)
    : '';
  const seen = new Set();
  const out = [];
  for (const item of candidates) {
    let abs;
    try {
      abs = path.resolve(item.dir);
    } catch {
      continue;
    }
    const parsed = path.parse(abs);
    if (abs === parsed.root) continue; // reject drive root
    const norm = process.platform === 'win32' ? abs.toLowerCase() : abs;
    if (norm === tmpNorm) continue; // reject bare tmpdir
    if (!item.fromEnv && baselineNorm) {
      const prefix = norm.endsWith(path.sep) ? norm : `${norm}${path.sep}`;
      if (norm === baselineNorm || baselineNorm.startsWith(prefix)) continue;
    }
    if (seen.has(norm)) continue;
    seen.add(norm);
    out.push(abs);
  }
  return out.join(path.delimiter);
}

export function isSandbox(config = {}) {
  if (typeof config.sandbox === 'boolean') return config.sandbox;
  if (process.env.DSH_MEM_SANDBOX === '0') return false;
  return true;
}

export function resolveWorkerScript(config = {}) {
  const raw = String(config.workerScript || process.env.DSH_MEM_WORKER_SCRIPT || '').trim();
  return path.resolve(raw || DEFAULT_WORKER_SCRIPT);
}

export function resolveDbPath(config = {}) {
  const raw = String(config.dbPath || process.env.DSH_MEM_DB || '').trim();
  if (raw === ':memory:') return ':memory:';
  return path.resolve(raw || path.join(os.homedir(), '.dsh', 'memory', 'mem_v2.sqlite'));
}

export function resolveHotDir(config = {}, dbPath = resolveDbPath(config)) {
  const raw = String(config.hotDir || process.env.DSH_MEM_HOT_DIR || '').trim();
  if (raw) return path.resolve(raw);
  const baseDir = dbPath === ':memory:'
    ? path.join(os.homedir(), '.dsh', 'memory')
    : path.dirname(dbPath);
  return path.resolve(path.join(baseDir, 'runtime'));
}

export function resolveModelAssetRoot(config = {}) {
  const root = config.modelAssetRoot ?? config.model_asset_root ?? process.env.DSH_MEM_MODEL_ROOT;
  if (root === undefined) return undefined;
  if (typeof root !== 'string' || !path.isAbsolute(root)) throw new Error('absolute_model_root_required');
  return path.resolve(root);
}

export function cloudSettings(config = {}, sandbox = isSandbox(config), recall = {}) {
  const cloudReverseRpcEnabled = (config.cloudReverseRpcEnabled ?? sandbox) === true;
  const distillEnabled = (config.distillEnabled ?? cloudReverseRpcEnabled) === true;
  return Object.freeze({
    sandbox,
    cloudReverseRpcEnabled,
    distillEnabled,
    enabled: cloudReverseRpcEnabled && distillEnabled && config.cloudEnabled !== false
      && config.cloud_llm_enabled !== false && config.enabled !== false && config.autoRecallEnabled !== false
      && config.paused !== true && config.shadow !== true && config.shadowNoCloud !== true
      && recall.enabled !== false && recall.cloudEnabled !== false && recall.paused !== true
      && recall.shadow !== true && recall.retrieval_profile !== 'c1_shadow',
  });
}

export function resolvePythonBin(configured) {
  if (configured) return configured;
  if (process.env.DSH_PYTHON_BIN) return process.env.DSH_PYTHON_BIN;
  if (process.platform === 'win32') {
    const winCandidates = [
      path.join(process.env.LOCALAPPDATA || '', 'Programs', 'Python', 'Python313', 'python.exe'),
      path.join(process.env.LOCALAPPDATA || '', 'Programs', 'Python', 'Python312', 'python.exe'),
      path.join(process.env.LOCALAPPDATA || '', 'Programs', 'Python', 'Python311', 'python.exe'),
    ];
    for (const candidate of winCandidates) {
      if (candidate && fsSync.existsSync(candidate)) return candidate;
    }
    return 'python';
  }
  return 'python3';
}

export async function readLocalHotUsage(hotDir) {
  async function safeBytes(filename) {
    try {
      const buf = await fs.readFile(path.join(hotDir, filename));
      return buf.byteLength;
    } catch {
      return 0;
    }
  }
  const [userBytes, memoryBytes] = await Promise.all([
    safeBytes('USER.md'),
    safeBytes('MEMORY.md'),
  ]);
  return {
    user_bytes: userBytes,
    user_limit: USER_LIMIT_BYTES,
    memory_bytes: memoryBytes,
    memory_limit: MEMORY_LIMIT_BYTES,
  };
}
