import { exposureFlags } from './privacy-fields.js';
import { siblingEntries } from './hot-ranking.js';
import {
  blocksRetrievedContent, matchesPrivateKeyword as isPrivate,
  suppressWorkRecall, validExposurePolicy,
} from './auth-gate.js';
import { HOT_PRIVATE_TAG_PATTERNS } from './limits.js';
import { isLifeAutoSession } from './message.js';

const TURN_SRC_TAIL = /\/D\d+:\d+$/u;

function stripTurnTail(source) {
  if (typeof source !== 'string') return '';
  const trimmed = source.trim();
  return trimmed ? trimmed.replace(TURN_SRC_TAIL, '') : '';
}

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
      const itemSourceGroup = stripTurnTail(item.source);
      const sibling_context = siblingEntries(item.sibling_context).filter((entry) => {
        if (!entry || typeof entry !== 'object' || entry.continuity) return false;
        if (!item.privacy || !item.zone || !item.source) return false;
        if (entry.privacy !== item.privacy || entry.zone !== item.zone) return false;
        if (entry.privacy === 'private' && !allowPrivate) return false;
        if (exposure?.suppressWork && entry.zone === 'work') return false;
        if (containsCredential(entry.source, entry.heading, entry.speaker, entry.text, entry.snippet)) return false;
        if (entry.role === 'prev' || entry.role === 'next') {
          if (typeof entry.text !== 'string' || !entry.text.trim() || typeof entry.source !== 'string') return false;
          const entrySourceGroup = stripTurnTail(entry.source);
          return Boolean(itemSourceGroup && entrySourceGroup && entrySourceGroup === itemSourceGroup);
        }
        return Boolean(item.mem_id)
          && entry.mem_id === item.mem_id
          && entry.source === item.source;
      });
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
