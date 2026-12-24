import { createStandardConfig } from './_shared/config-primitives.js';
import { cloudSettings, resolveModelAssetRoot } from './environment.js';

export function normalizeConfig(raw = {}) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new TypeError('Invalid memory panel config');
  const { sandbox, cloudReverseRpcEnabled, distillEnabled } = cloudSettings(raw);
  const modelAssetRoot = resolveModelAssetRoot(raw);
  // In particular, an absent autoRecallEnabled must leave the recall service alone.
  return {
    ...raw,
    sandbox,
    cloudReverseRpcEnabled,
    distillEnabled,
    prewarmModels: raw.prewarmModels !== false,
    retrieval_profile: raw.retrieval_profile ?? 'v2_safe',
    ...(modelAssetRoot !== undefined && { modelAssetRoot }),
  };
}

export const Config = createStandardConfig('dsh-memory-panel', normalizeConfig);
