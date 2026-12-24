import crypto from 'node:crypto';
import { protectedExposure } from './exposure.js';
import { createStreamAssembler } from './_shared/stream-assembler.js';
import { cloudSettings } from './environment.js';

const defaultProviders = new Set(['deepseek-official', 'deepseek-account', 'deepseek', 'openai', 'anthropic']);
const defaultModels = new Set(['deepseek-flash', 'deepseek-pro', 'deepseek-chat', 'deepseek-reasoner', 'deepseek-v4-flash', 'deepseek-v4-pro']);

function failure(err, signal) {
  const status = Number(err?.status ?? err?.statusCode ?? err?.code ?? err?.response?.status);
  if (signal?.aborted || err?.name === 'AbortError') return 'aborted';
  if (status === 429 || err?.code === 'rate_limit') return 'rate_limit';
  if (err?.code === 'route_unconfigured') return 'route_unconfigured';
  if (['model_not_found', 'provider_not_found', 'route_unavailable', 'route_not_ready'].includes(err?.code)
      || status === 404) return 'route_not_ready';
  return 'network_error';
}

function protectedRoute(value) {
  return protectedExposure(value) || value?.restricted || value?.protected || value?.protected_view
    || value?.groupRestricted || value?.forgetFrozen || value?.credentialBlocked || value?.redacted
    || value?.hidden || value?.veil || value?.unavailable;
}

export function createReverseRpc({ ctx, config = {}, sandbox, state, authorize, getRoutePolicy }) {
  const allowedProviders = Array.isArray(config.allowedProviders)
    ? new Set(config.allowedProviders)
    : defaultProviders;
  const allowedModels = Array.isArray(config.allowedModels)
    ? new Set(config.allowedModels)
    : defaultModels;

  function allowed(provider, model) {
    if (!provider || !model) return false;
    if (config.distillProvider && config.distillModel
        && provider === config.distillProvider && model === config.distillModel) {
      return true;
    }
    return allowedProviders.has(provider) && allowedModels.has(model);
  }

  const settings = () => cloudSettings(config, sandbox, state.getRecallConfig?.());

  function routeStatus() {
    const enabled = settings().enabled && !state.disposed;
    const llm = enabled ? getHostLlm() : undefined;
    const provider = config.distillProvider ?? state.lastLlmRoute?.provider
      ?? (llm?.adapters instanceof Map
        ? [...allowedProviders].find(id => llm.adapters.has(id))
        : 'deepseek-official');
    const model = config.distillModel ?? state.lastLlmRoute?.model;
    const configured = allowed(provider, model);
    const ready = enabled && configured && !!llm
      && (!(llm.adapters instanceof Map) || llm.adapters.has(provider))
      && (typeof llm.prepareCall === 'function' || typeof llm.stream === 'function');
    return {
      enabled,
      ready,
      provider: configured || allowedProviders.has(provider) ? (provider || '') : '',
      model: configured || allowedModels.has(model) ? (model || '') : '',
      status: !enabled ? 'disabled' : !configured ? 'route_unconfigured' : ready ? 'ready' : 'route_not_ready',
    };
  }

  function ordinaryChat(options) {
    if (state.disposed || state.forgetFrozen || state.reconnecting || options.purpose || options.signal?.aborted
        || protectedRoute(options) || protectedRoute(options.policy) || protectedRoute(options.meta)) return false;
    const sid = options.sessionId;
    const turn = options.messages?.findLast?.(m => m?.role === 'user'
      && !['runtime-context', 'auto-recall'].includes(m.source?.kind ?? m.meta?.source?.kind));
    if (turn && (!['user', 'user-question-reply'].includes(turn.source?.kind ?? turn.meta?.source?.kind ?? 'user')
        || protectedRoute(turn) || protectedRoute(turn.source) || protectedRoute(turn.meta) || protectedRoute(turn.meta?.source))) return false;
    if ((getRoutePolicy && !sid) || ((getRoutePolicy || options.messages) && !turn)) return false;
    const service = name => ctx.get?.(name) ?? ctx[name];
    const mood = service('dshMood');
    const policy = getRoutePolicy ? getRoutePolicy(sid) : mood?.getExposurePolicy?.(sid, { readOnly: true });
    if (mood && getRoutePolicy && policy?.session_id !== sid) return false;
    if (protectedRoute(policy) || protectedRoute(service('dshAutoRecall')?.getRuntimeConfig?.())
        || mood?.isNoTraceMode?.()) return false;
    return true;
  }

  if (typeof ctx.on === 'function') {
    ctx.on('llm/stream', (options, next) => {
      let capture = false;
      try { capture = allowed(options?.provider, options?.model) && ordinaryChat(options); }
      catch { /* A missing or unloading policy cannot authorize a new route. */ }
      if (capture) {
        state.lastLlmRoute = { provider: options.provider, model: options.model };
        state.refreshRuntime?.();
      }
      return next?.();
    }, { global: true });
  }

  function getHostLlm() {
    try {
      return ctx.get?.('llm') ?? ctx.llm ?? null;
    } catch {
      return null;
    }
  }

  function pickLowestEffort(efforts) {
    if (!Array.isArray(efforts) || efforts.length === 0) return undefined;
    for (const preferred of ['off', 'none', 'minimal', 'low']) {
      const hit = efforts.find((e) => e?.id === preferred);
      if (hit) return hit.id;
    }
    return efforts[0]?.id;
  }

  async function handleReverseRpc(msg, signal, watch = stream => stream) {
    // Compatibility probe for existing host callers. It never opens an LLM stream.
    if (msg?.method === 'host.cloud_route_status') return routeStatus();
    if (!settings().enabled) return { ok: true, skipped: 'cloud_disabled' };
    if (msg?.method !== 'host.llm_complete') {
      return { ok: false, error: 'unknown_reverse_method' };
    }
    if (signal?.aborted) return { ok: false, error: 'aborted' };
    const meta = msg.params ?? {};
    function live() {
      if (!settings().enabled || !meta.sessionId || !meta.taskId
          || !Number.isSafeInteger(meta.forgetEpoch) || signal?.aborted || state.disposed || state.forgetFrozen) {
        return false;
      }
      try {
        if (authorize) return authorize(meta) === true;
        const mood = ctx.get?.('dshMood') ?? ctx.dshMood;
        const recallCfg = (ctx.get?.('dshAutoRecall') ?? ctx.dshAutoRecall)?.getRuntimeConfig?.();
        if (protectedExposure(recallCfg)) return false;
        if (!mood) return (state.forgetEpoch ?? 0) === meta.forgetEpoch;
        const policy = mood.getExposurePolicy?.(meta.sessionId);
        return policy?.session_id === meta.sessionId && !protectedExposure({ policy, moodState: recallCfg })
          && !mood.isNoTraceMode?.() && policy.binding_epoch === meta.bindingInstanceId
          && policy.authVersion === meta.authBaseVersion && (state.forgetEpoch ?? policy.forgetEpoch) === meta.forgetEpoch;
      } catch {
        return false;
      }
    }
    if (!live()) return { ok: false, error: 'aborted' };
    const llm = getHostLlm();
    const selected = routeStatus();
    if (!selected.ready) return { ok: false, error: selected.status };
    const { provider, model } = selected;
    const maxTokens = msg.params?.max_tokens >= 2048 ? 2048 : 1024;
    const system = String(msg.params?.system || '');
    const user = String(msg.params?.user || '');
    if (!user.trim()) return { ok: false, error: 'invalid_json' };

    const userMsg = Object.freeze({
      id: crypto.randomUUID(),
      role: 'user',
      content: Object.freeze([Object.freeze({ type: 'text', text: user })]),
      source: Object.freeze({ kind: 'dsh-mem-distill' }),
    });
    const messages = Object.freeze([userMsg]);
    try {
      let stream = null;
      if (typeof llm.prepareCall === 'function') {
        const prepared = await llm.prepareCall(
          { provider, model, maxTokens },
          signal,
          (controls, modelInfo) => {
            const effort = pickLowestEffort(modelInfo?.reasoning?.efforts);
            const thinkingDisabled = !effort || effort === 'off' || effort === 'none';
            return {
              ...controls,
              maxTokens,
              ...(thinkingDisabled ? { temperature: 0.1 } : {}),
              ...(effort ? { reasoningEffort: effort } : {}),
            };
          },
        );
        if (signal?.aborted) return { ok: false, error: 'aborted' };
        if (prepared?.config?.provider !== provider || prepared.config.model !== model) {
          return { ok: false, error: 'route_not_ready' };
        }
        const reg = llm.adapters instanceof Map ? llm.adapters.get(prepared.config.provider) : null;
        if (typeof reg?.adapter?.prepareCall === 'function') {
          const directCall = await reg.adapter.prepareCall(
            prepared.config.provider,
            prepared.config.model,
            signal,
          );
          if (signal?.aborted) return { ok: false, error: 'aborted' };
          if (!live()) return { ok: false, error: 'aborted' };
          stream = directCall.stream({
            ...prepared.config,
            maxTokens,
            system,
            messages,
            purpose: 'dsh-mem-distill',
            signal,
          });
        } else {
          if (!live()) return { ok: false, error: 'aborted' };
          stream = prepared.stream({
            ...prepared.config,
            maxTokens,
            system,
            messages,
            purpose: 'dsh-mem-distill',
            signal,
          });
        }
      } else if (typeof llm.stream === 'function') {
        if (!live()) return { ok: false, error: 'aborted' };
        stream = llm.stream({
          provider,
          model,
          maxTokens,
          reasoningEffort: 'off',
          system,
          messages,
          purpose: 'dsh-mem-distill',
          signal,
        });
      } else {
        return { ok: false, error: 'route_not_ready' };
      }

      const assembler = createStreamAssembler({
        acceptVendorAliases: true,
        trackUsage: true,
        allowBlockTypes: ['text'],
      });
      let streamError;
      for await (const ev of watch(stream)) {
        if (signal?.aborted) return { ok: false, error: 'aborted' };
        if (!ev || typeof ev !== 'object') continue;
        if (ev.type === 'error' || ev.type === 'abort') {
          streamError = ev.type === 'abort' ? 'aborted' : failure(ev.error ?? ev, signal);
          break;
        }
        assembler.push(ev);
        if (ev.type === 'finish' || ev.finish_reason || ev.choices?.[0]?.finish_reason) {
          break;
        }
      }
      if (!streamError && assembler.finished) {
        const reason = assembler.finish;
        const kind = reason?.kind ?? reason;
        if (['max-tokens', 'length', 'max_tokens'].includes(kind)) streamError = 'truncated';
        else if (['refused', 'refusal', 'content_filter', 'content-filter'].includes(kind)) streamError = 'refused';
        else if (kind === 'aborted') streamError = 'aborted';
        else if (kind === 'rate_limit') streamError = 'rate_limit';
        else if (kind === 'error') streamError = failure(reason?.error ?? reason, signal);
      }
      if (signal?.aborted) return { ok: false, error: 'aborted' };
      if (streamError) return { ok: false, error: streamError };
      if (!assembler.finished) return { ok: false, error: 'network_error' };
      const fullText = assembler.text().trim();
      try {
        const obj = JSON.parse(fullText);
        if (!obj || Array.isArray(obj) || typeof obj !== 'object') return { ok: false, error: 'invalid_json' };
      } catch {
        // Python classifies bare refusal text and supplies a bounded parser diagnostic.
        return { ok: false, error: 'invalid_json', text: fullText };
      }
      return { ok: true, text: fullText, refused: false };
    } catch (err) {
      return { ok: false, error: failure(err, signal) };
    }
  }

  handleReverseRpc.routeStatus = routeStatus;
  // Keep the original self-check contract for callers that inspect adapter selection.
  handleReverseRpc.selfCheck = () => {
    const { enabled, ready, provider, model, status } = routeStatus();
    return {
      ...settings(),
      enabled,
      route: ready ? { provider, model } : null,
      status: enabled && !ready ? 'route_unavailable' : status,
    };
  };
  state.cloudStartup = handleReverseRpc.selfCheck();
  return handleReverseRpc;
}
