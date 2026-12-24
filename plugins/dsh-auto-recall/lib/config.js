import { clampInt, createStandardConfig, validateEnum } from './_shared/config-primitives.js';
import { experiments } from './experiments.js';
import { DEFAULT_INJECT_BUDGET_RATIO } from './hot-ranking.js';
import { FULL_MAX_TOKENS } from './limits.js';

const profiles = ['v2_safe', 'c1_shadow', 'c1_live'];
const flags = {
  enabled: false, paused: false, contextualRecall: true, recallIntentGate: true,
  focusedRecall: true, recallEvidenceGate: true, activeRecallEnabled: false,
  privateMode: false, noTraceMode: false, allowPrivateRecall: true,
  qqCompact: false, logRawText: false,
};

const validRatio = value => Number.isFinite(value) && value >= 0 && value <= 1;

export function normalizeProfile(value) {
  try {
    return validateEnum(value, profiles, 'v2_safe', 'retrieval_profile');
  } catch {
    return 'v2_safe';
  }
}

export function normalizeConfig(raw = {}) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new TypeError('Invalid auto-recall config');
  const config = { ...raw };
  for (const [key, fallback] of Object.entries(flags)) config[key] = Boolean(raw[key] ?? fallback);
  for (const key of experiments) config[key] = raw[key] === true;
  config.shadow = raw.shadow === true;
  config.cloudEnabled = raw.cloudEnabled !== false;
  // Startup has always fallen back to the safe profile. Runtime changes are strict.
  config.retrieval_profile = normalizeProfile(raw.retrieval_profile);
  config.k = Number(raw.k ?? 6);
  config.budgetTokens = Number(raw.budgetTokens ?? FULL_MAX_TOKENS);
  config.injectBudgetRatio = validRatio(raw.injectBudgetRatio) ? raw.injectBudgetRatio : DEFAULT_INJECT_BUDGET_RATIO;
  config.privateKeywords = Array.isArray(raw.privateKeywords) ? raw.privateKeywords.map(String) : [];
  return config;
}

export const Config = createStandardConfig('dsh-auto-recall', normalizeConfig);

// Keep host paths, provider options and unknown settings out of the runtime snapshot.
export function createRuntimeConfig(config) {
  let shadowOnly = config.shadow;
  const keys = [...experiments, ...Object.keys(flags), 'cloudEnabled', 'retrieval_profile', 'injectBudgetRatio', 'privateKeywords'];
  return {
    ...Object.fromEntries(keys.map(key => [key, config[key]])),
    get shadow() { return this.retrieval_profile === 'c1_shadow' || shadowOnly; },
    set shadow(value) { shadowOnly = value; },
    defaultK: config.k,
    defaultBudget: config.budgetTokens,
  };
}

export function updateRuntimeLimits(runtime, patch) {
  if (validRatio(patch.injectBudgetRatio)) runtime.injectBudgetRatio = patch.injectBudgetRatio;
  if (typeof patch.defaultK === 'number' && patch.defaultK > 0) {
    runtime.defaultK = clampInt(patch.defaultK, 0, 20, 20);
  }
  if (typeof patch.defaultBudget === 'number' && patch.defaultBudget >= 100) {
    runtime.defaultBudget = clampInt(patch.defaultBudget, 100, FULL_MAX_TOKENS, FULL_MAX_TOKENS);
  }
}
