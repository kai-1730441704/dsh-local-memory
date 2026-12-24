import { exposureFlags } from './privacy-fields.js';
import { siblingEntries } from './hot-ranking.js';
import {
  blocksRetrievedContent, matchesPrivateKeyword as isPrivate,
  suppressWorkRecall, validExposurePolicy,
} from './auth-gate.js';
import { HOT_PRIVATE_TAG_PATTERNS } from './limits.js';
import { isLifeAutoSession } from './message.js';

export function createPrivacy({ ctx, runtimeConfig, isV2 }) {
  function resolveMoodExposure(sessionId, pre) {
    try {
      const dshMood = ctx.get?.('dshMood') ?? ctx.dshMood ?? null;
      const moodState = dshMood?.getState?.(sessionId) ?? null;
      const policy = dshMood?.getExposurePolicy?.(
        sessionId,
        pre?.preTurn ? pre : { readOnly: true, ...(pre && typeof pre === 'object' ? pre : {}) },
      ) ?? null;
      if (!dshMood || validExposurePolicy(policy)) return projectExposure(sessionId, dshMood, moodState, policy);
    } catch {
      // A failing host, including a throwing policy accessor, revokes the turn.
    }
    return {
      hasMoodPlugin: true, unavailable: true, shielded: true, policy: null, moodState: null,
      moodRuntime: null, suppressWork: true,
    };
  }

  function projectExposure(sessionId, dshMood, moodState, policy) {
    const flags = exposureFlags(runtimeConfig, policy, moodState);
    const { priv: privateMode, noTrace, workLocked } = flags;
    const wWork = Number(moodState?.tracks?.w_work ?? 0);
    const shielded = Boolean(privateMode || noTrace || flags.shielded
      || policy?.allowPrivateRecall === false || isLifeAutoSession(sessionId));
    const moodRuntime = moodState
      ? {
          mode: String(moodState.mode || 'off'),
          shielded,
        }
      : null;
    const suppressWork = Boolean(policy?.suppressWork || moodState?.suppressWork
      || (moodState && suppressWorkRecall(moodState)));
    const authVersion = policy?.authVersion;
    const recallCacheKey = JSON.stringify([
      runtimeConfig.retrieval_profile, runtimeConfig.shadow, moodRuntime?.mode,
      authVersion, policy?.binding_epoch, policy?.forgetEpoch, privateMode, noTrace, shielded, workLocked,
      suppressWork, runtimeConfig.allowPrivateRecall,
    ]);
    return {
      dshMood, hasMoodPlugin: Boolean(dshMood), unavailable: false,
      moodState: moodState && {
        ...moodState,
        sessionGapBeforeTurnSec: policy?.sessionGapBeforeTurnSec ?? moodState.sessionGapBeforeTurnSec,
      },
      policy, privateMode, noTrace, wWork, workLocked,
      shielded, moodRuntime, authVersion, recallCacheKey, suppressWork,
    };
  }

  function matchesPrivateKeyword(text) {
    return isPrivate(text, runtimeConfig.privateKeywords);
  }

  function containsCredential(...values) {
    return blocksRetrievedContent(values, runtimeConfig.privateKeywords);
  }

  function isHotSectionPrivate(sectionText, shielded = false) {
    if (matchesPrivateKeyword(sectionText)) return true;
    if (shielded || !runtimeConfig.allowPrivateRecall) {
      return HOT_PRIVATE_TAG_PATTERNS.some((re) => re.test(sectionText));
    }
    return false;
  }

  function filterAllowedRecallItems(items, allowPrivate, exposure) {
    if (!Array.isArray(items)) return [];
    return items.flatMap((item) => {
      if (item?.status !== 'live' || (item.privacy === 'private' && !allowPrivate)
          || containsCredential(item.source, item.subject, item.heading, item.heading_full, item.text)) return [];
      const text = String(item.text || '');
      const sibling_context = siblingEntries(item.sibling_context).filter((entry) => (
        !entry.continuity
        && Boolean(item.privacy && item.zone && item.mem_id && item.source)
        && entry.privacy === item.privacy && entry.zone === item.zone
        && entry.mem_id === item.mem_id && entry.source === item.source
        && !(exposure?.suppressWork && entry.zone === 'work')
        && !containsCredential(entry.source, entry.heading, entry.text, entry.snippet)
      ));
      return [{ ...item, text, sibling_context }];
    });
  }

  function traceQueryValue(query, isPrivateTurn, worker) {
    if (runtimeConfig.noTraceMode) return '[REDACTED_NO_TRACE]';
    if (isPrivateTurn) return '[REDACTED]';
    return runtimeConfig.logRawText && !isV2(worker) ? query : '[MASKED]';
  }

  return {
    resolveMoodExposure, matchesPrivateKeyword, containsCredential, isHotSectionPrivate,
    filterAllowedRecallItems, traceQueryValue,
  };
}
