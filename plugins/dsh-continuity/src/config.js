import { existsSync } from 'node:fs';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { createStandardConfig, validateEnum } from './_shared/config-primitives.js';

export function detectDshRuntimeDir() {
  const candidates = [
    process.env.DSH_RUNTIME_DIR,
    process.resourcesPath ? join(process.resourcesPath, 'app', 'dsh') : null,
    process.execPath ? resolve(dirname(process.execPath), 'resources', 'app', 'dsh') : null,
  ].filter((p) => typeof p === 'string' && p.trim());
  for (const dir of candidates) {
    try {
      if (existsSync(join(dir, 'package.json'))) return dir;
    } catch {}
  }
  return '';
}

export const dshRuntime = detectDshRuntimeDir();

export function normalizeConfig(raw = {}) {
  const config = {
    mode: 'disabled',
    runtimeDir: dshRuntime,
    profileId: 'default',
    identityScope: 'default',
    identityAnchor: 'Use the identity anchor in the system prompt.',
    workerService: 'dshMemoryWorker',
    privateMode: false,
    compactAlertEnabled: false,
    metricsEnabled: true,
    idleToolPruneEnabled: true,
    ...raw,
  };
  validateEnum(config.mode ?? null, ['disabled', 'conservative', 'enabled'], 'disabled', 'continuity mode');
  if (typeof config.idleToolPruneEnabled !== 'boolean') throw new Error('Invalid continuity idleToolPruneEnabled');
  if (config.mode === 'disabled') return config;
  if (typeof config.dataDir !== 'string' || !isAbsolute(config.dataDir)
      || (process.platform === 'win32' && !/^(?:[a-z]:|[\\/]{2}[^\\/]+[\\/][^\\/]+)/i.test(config.dataDir))) {
    throw new Error('Configure an explicit absolute continuity dataDir');
  }
  config.dataDir = resolve(config.dataDir);
  for (const key of ['profileId', 'identityScope', 'workerService']) {
    if (typeof config[key] !== 'string' || !config[key].trim() || config[key].includes('\0')) {
      throw new Error(`Invalid continuity ${key}`);
    }
  }
  for (const key of ['privateMode', 'compactAlertEnabled', 'metricsEnabled']) {
    if (typeof config[key] !== 'boolean') throw new Error(`Invalid continuity ${key}`);
  }
  if (config.exposureProvider !== undefined && typeof config.exposureProvider !== 'function') {
    throw new Error('Invalid continuity exposureProvider');
  }
  if (config.onAlert !== undefined && typeof config.onAlert !== 'function') {
    throw new Error('Invalid continuity onAlert');
  }
  return Object.freeze(config);
}

export const Config = createStandardConfig('dsh-continuity', normalizeConfig);
