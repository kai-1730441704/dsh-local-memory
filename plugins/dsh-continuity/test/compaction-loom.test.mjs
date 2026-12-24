import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BlockAssembler } from '../src/_shared/stream-assembler.js';
import { COMPACTION_INSTRUCTION, directive, journal, ownerDate, prepareLoom } from '../src/continuity/journal.js';
import { restrictedMessage } from '../src/continuity/privacy.js';
import { CacheAudit, normalizeUsage } from '../src/continuity/cache-audit.js';
import { toolResidue } from '../src/continuity/pruner.js';
import { hasCredential, safeText } from '../src/sanitizer.js';
import { fixture, message, response } from './fixtures.mjs';

test('documentation examples do not exempt adjacent credentials from Continuity privacy checks', () => {
  const example = 'api_key=<your-api-key>';
  const restricted = text => restrictedMessage({ ctx: {} }, message('user', text));
  assert.equal(restricted(example), false);
  assert.equal(safeText(example), example);
  const secrets = ['ASIA' + '1234567890ABCDEF', '令牌', 'eyJheader.payload.signature', 'token=abc123def'];
  for (const secret of secrets) {
    for (const mixed of [example + ' ' + secret, secret + ' ' + example]) {
      assert.ok(hasCredential(mixed));
      assert.ok(restricted(mixed));
      assert.equal(safeText(mixed), '');
      assert.doesNotMatch(journal('【此刻】安全内容\n' + mixed, null, '2026-12-31', null, 1500).text, /api_key/u);
    }
  }
});

function checkpoint() {
  const today = '2026-12-31';
  const previous = message('user', '【延续】\n[起12-30|↻0] 等书店到货', { kind: 'compact-checkpoint' });
  const refs = [];
  const loom = prepareLoom(previous, today, today, {
    allowed: true, checkpointGen: 2, scopeTag: 'scope', prior: () => [{ seq: 4 }],
    users: new Map([['u1', { date: today, text: '明天去滑冰', seq: 9 }]]),
    reference(user, text, targetDate) {
      const ref = { seq: user.seq, targetDate };
      refs.push(ref);
      return ref;
    },
  });
  const render = (ops, complete = true) => journal('【此刻】聊到冬天。\n【近事】围巾还没织完。\n§ops:' + ops,
    previous, today, null, 2000, today, loom, complete);
  return { render, refs };
}

test('a rejected ops batch preserves new prose, old slots and evidence without applying its valid prefix', () => {
  const { render, refs } = checkpoint();
  const untouched = render('');
  assert.match(untouched.text, /【此刻】聊到冬天。\n【延续】\n\[起12-30\|↻1\] 等书店到货\n【近事】围巾还没织完。/u);
  assert.deepEqual(untouched.evidence.refs, [{ seq: 4, slot: 1 }]);
  const prefix = '\ndrop k1\nadd u1: 明天去滑冰';
  for (const invalid of ['upd k2', 'drop k1', 'drop k2', 'add u2: 一起看雪', 'add u1: 用户喜欢滑冰']) {
    assert.deepEqual(render(prefix + '\n' + invalid), untouched, invalid);
  }
  assert.deepEqual(render(prefix, false), untouched);
  assert.deepEqual(refs, []);
});

test('ops accept existing wire delimiters, anchor the owner day and map evidence only to final slots', () => {
  const { render } = checkpoint();
  assert.equal(ownerDate('2026-12-31T16:00:00Z', 'Asia/Shanghai'), '2027-01-01');
  const result = render('\ndrop k1；add u1：明天去滑冰');
  assert.match(result.text, /\[起12-31\|↻0\] 明天\(01-01\)去滑冰/u);
  assert.doesNotMatch(result.text, /书店|§|\bu1\b|\bk1\b/u);
  assert.deepEqual(result.evidence.refs, [{ seq: 9, targetDate: '2027-01-01', slot: 1 }]);
  assert.deepEqual(render('\nupd k1 <- u1: 明天去滑冰'), result);
});

test('Loom enforces 7-day freshness, max 2 carry generations, credential stripping and fit() token budget', () => {
  const today = '2026-12-31';
  const gen1 = message('user', '【延续】\n[起12-30|↻1] 持续关注路由发布\n[起12-30|↻2] 应该淘汰的二代条目\n[起12-20|↻0] 超过七天的旧条目', { kind: 'compact-checkpoint' });
  const loom = prepareLoom(gen1, today, today, { allowed: true, checkpointGen: 3, scopeTag: 's', prior: () => [], users: new Map() });
  assert.equal(loom.old.size, 1);
  assert.equal(loom.old.get('k1').gen, 2);
  assert.equal(loom.old.get('k1').text, '持续关注路由发布');
  const out = journal('【此刻】继续讨论发布进度。\n§ops:', gen1, today, null, 2000, today, loom, true);
  assert.match(out.text, /\[起12-30\|↻2\] 持续关注路由发布/u);
  assert.doesNotMatch(out.text, /淘汰的二代条目|超过七天的旧条目/u);
  assert.equal(out.maxCarryGen, 2);
  assert.equal(out.carryCount, 1);

  // Directive uses neutral wording and omits persona leaks.
  const prompt = directive(2000, today, loom);
  assert.match(prompt, /§ops:/u);
  assert.match(prompt, /k1=旧条第1行/u);

  // Tight token budget trims recent -> items -> body via fit().
  const multi = message('user', '【延续】\n' + [
    '[起12-30|↻0] 第一条需要持续跟进的跨日项目计划与架构评审安排说明',
    '[起12-30|↻0] 第二条需要持续跟进的接口兼容性检查与测试回归清单',
    '[起12-30|↻0] 第三条需要持续跟进的存储迁移校验与备份恢复验证步骤',
    '[起12-30|↻0] 第四条需要持续跟进的文档更新与示例代码补充确认事项',
  ].join('\n'), { kind: 'compact-checkpoint' });
  const multiLoom = prepareLoom(multi, today, today, { allowed: true, checkpointGen: 2, scopeTag: 's', prior: () => [], users: new Map() });
  assert.equal(multiLoom.old.size, 4);
  const tight = journal('【此刻】' + '今天重点讨论了核心模块的架构解耦与测试验证计划。'.repeat(10) + '\n【近事】还有很多待办。\n§ops:',
    multi, today, null, 610, today, multiLoom, true);
  assert.ok(tight.summaryRatio < 1);
  assert.ok(tight.carryCount < 4, 'fit() must trim carry items under tight budget');
  assert.doesNotMatch(tight.text, /【近事】/u);
});

test('BlockAssembler sees only the journal in compaction output and retains native failures', async t => {
  const { ctx, makeSession, waterfall, api } = await fixture(t);
  const s = makeSession('assembler');
  const options = s.options([message('user', '一起去散步。'.repeat(300)), message('user', COMPACTION_INSTRUCTION)],
    { purpose: 'compaction' });
  const usage = { inputTokens: 1000, cacheReadTokens: 900, outputTokens: 25 };
  const run = async reason => {
    ctx.get('llm').stream = request => waterfall('llm/stream', request, () => response([
      { type: 'block-start', index: 0, blockType: 'reasoning' },
      { type: 'block-end', index: 0, block: { type: 'reasoning', text: 'ASSEMBLER_PRIVATE' } },
      { type: 'block-start', index: 1, blockType: 'text' },
      { type: 'text-delta', index: 1, text: 'ASSEMBLER_DRAFT' },
      { type: 'block-end', index: 1, block: { type: 'text', text: '【此刻】一起去散步。\n【延续】\n[起01-01|↻3] ASSEMBLER_OLD' } },
      { type: 'usage', usage }, { type: 'finish', reason },
    ]));
    const assembler = new BlockAssembler();
    for await (const chunk of ctx.get('llm').stream(options)) assembler.push(chunk);
    assert.equal(assembler.finish, reason);
    assert.equal(assembler.usage, usage);
    return assembler.blocks();
  };
  const rawOutput = await run({ kind: 'stop' });
  assert.equal(rawOutput.length, 1);
  assert.equal(rawOutput[0].type, 'text');
  assert.match(rawOutput[0].text, /手帐.*\n【此刻】一起去散步。/u);
  assert.doesNotMatch(JSON.stringify(rawOutput), /ASSEMBLER_|↻3/u);
  for (const kind of ['aborted', 'error', 'max-tokens']) {
    await run({ kind });
    assert.equal(api.getDiagnostics(s.session.id).fallbackReason, kind);
  }
});

test('compaction uses final visible blocks, ignores late deltas and preserves usage and finish identity', async context => {
  const { ctx, waterfall, makeSession } = await fixture(context);
  const session = makeSession('visible');
  const usage = { type: 'usage', usage: { inputTokens: 300 } };
  const finish = { type: 'finish', reason: { kind: 'stop' } };
  ctx.get('llm').stream = request => waterfall('llm/stream', request, () => response([
    { type: 'reasoning-delta', index: 3, text: '隐藏内容' },
    { type: 'text-delta', index: 1, text: '草稿' },
    { type: 'block-end', index: 1, block: { type: 'text', text: '【此刻】新的正文' } },
    { type: 'reasoning-delta', text: '隐藏内容' },
    { type: 'text-delta', text: '继续散步' },
    { type: 'reasoning-delta', text: '隐藏内容' },
    usage, finish, { type: 'text-delta', index: 4, text: '迟到内容' },
  ]));
  const stream = ctx.get('llm').stream(session.options([message('user', '散步'.repeat(800)),
    message('user', COMPACTION_INSTRUCTION)], { purpose: 'compaction' }));
  const chunks = await Array.fromAsync(stream);
  assert.equal(chunks.at(-2), usage);
  assert.equal(chunks.at(-1), finish);
  assert.match(chunks[1].text, /新的正文继续散步/u);
  assert.doesNotMatch(JSON.stringify(chunks), /草稿|隐藏内容|迟到内容/u);
});

test('privacy revocation stops both journal assembly and buffered fallback before the next read', async context => {
  const policy = {};
  const { ctx, waterfall, makeSession } = await fixture(context, {}, { exposureProvider: () => policy });
  for (const malformed of [false, true]) {
    const session = makeSession('revocation-' + malformed);
    let readPastRevocation = false;
    async function* provider() {
      try {
        yield { type: 'text-delta', index: malformed ? -1 : 0, text: '撤回前' };
        policy.privateMode = true;
        yield { type: 'text-delta', text: '撤回后' };
        readPastRevocation = true;
      } finally { policy.privateMode = false; }
    }
    ctx.get('llm').stream = request => waterfall('llm/stream', request, provider);
    const chunks = await Array.fromAsync(ctx.get('llm').stream(session.options([
      message('user', '现在去散步'), message('user', COMPACTION_INSTRUCTION),
    ], { purpose: 'compaction' })));
    assert.equal(readPastRevocation, false);
    assert.match(chunks[0].text, /隐私保护/u);
    assert.doesNotMatch(JSON.stringify(chunks), /撤回/u);
  }
});

test('KV-cache-aware idle tool pruner reclaims large residue via runMaintenance and updates cache audit', async t => {
  let now = Date.UTC(2026, 6, 1);
  const { api, ctx, makeSession } = await fixture(t, { idleToolPruneEnabled: true }, { now: () => now });
  const s = makeSession('prune-session');
  let maintenanceRuns = 0;
  s.agent.status = 'idle';
  s.agent.runMaintenance = async (fn) => { maintenanceRuns++; return fn(); };
  await s.created();

  const huge = 'X'.repeat(36_000);
  const toolEv = s.append('tool/result', {
    message: { role: 'tool', toolCallId: 'c1', content: [{ type: 'text', text: huge }] },
  });
  s.session.surface.nodes = [toolEv.seq];
  assert.equal(toolResidue(s.session).chars, 36_000);
  assert.equal(toolResidue(s.session).reclaimable, 36_000 - 5160);

  let prunedCalls = 0;
  ctx.provide('toolResultPruner', {
    async pruneSession(session) {
      prunedCalls++;
      session.events[toolEv.seq].data.pruned = true;
      return { pruned: [toolEv.seq], charsRemoved: 30_840 };
    },
  });

  // Too recent and < 6 turns since tool result -> skipped.
  assert.equal(await api.maybeIdlePrune(s.session), false);
  assert.equal(prunedCalls, 0);

  // Record a main cache sample so cacheAudit exists, then advance past idle cooldown.
  s.append('assistant/message', {
    usage: { inputTokens: 1000, cacheReadTokens: 9000, outputTokens: 100 },
    message: message('assistant', '分析完成。'),
  });
  now += 3_600_000;
  assert.equal(await api.maybeIdlePrune(s.session), true);
  assert.equal(prunedCalls, 1);
  assert.equal(maintenanceRuns, 1);

  const diag = api.getDiagnostics('prune-session');
  assert.equal(diag.idlePruneCount, 1);
  assert.equal(diag.lastIdlePruneReplacements, 1);
  assert.equal(diag.lastIdlePruneReclaimedChars, 30_840);
  assert.equal(diag.unprunedLargeToolChars, 0);

  // Next main low-hit request classifies as post-prune-refill and auxiliary usage does not consume the mark.
  assert.equal(api.recordAuxiliaryUsage('prune-session', 'distill', { inputTokens: 500, cacheReadTokens: 0 }), true);
  s.append('assistant/message', {
    usage: { inputTokens: 9000, cacheReadTokens: 1000, outputTokens: 50 },
    message: message('assistant', '继续下一轮。'),
  });
  const snap = api.getDiagnostics('prune-session').cacheAudit;
  assert.equal(snap.lastVerdict, 'post-prune-refill');
  assert.equal(snap.byKind.distill.requests, 1);
  // Burst already pruned -> idempotent second call returns false.
  assert.equal(await api.maybeIdlePrune(s.session), false);
  assert.equal(prunedCalls, 1);
});

test('CacheAudit classifies cold-start, normal, post-compaction, post-policy and unexpected refills', () => {
  assert.equal(normalizeUsage({ prompt_tokens: 10000, prompt_cache_hit_tokens: 8000 }).hitRatio, 0.8);
  assert.equal(normalizeUsage({ prompt_tokens: 100, prompt_cache_hit_tokens: 200 }), null);
  const audit = new CacheAudit({ capacity: 16 });
  assert.equal(audit.record('main', { inputTokens: 10000, cacheReadTokens: 0 }), 'cold-start');
  assert.equal(audit.record('main', { inputTokens: 2000, cacheReadTokens: 8000 }), 'normal');
  assert.equal(audit.record('main', { inputTokens: 9000, cacheReadTokens: 1000 }), 'unexpected-refill');
  audit.mark('compaction');
  assert.equal(audit.record('main', { inputTokens: 9000, cacheReadTokens: 1000 }), 'post-compaction-refill');
  audit.mark('policy');
  assert.equal(audit.record('main', { inputTokens: 9000, cacheReadTokens: 1000 }), 'post-policy-change');
  assert.equal(audit.record('main', { inputTokens: 9000, cacheReadTokens: 1000 }, { noTrace: true }), false);
  const snap = audit.snapshot();
  assert.equal(snap.size, 5);
  assert.equal(snap.recentVerdicts['unexpected-refill'], 1);
  assert.equal(snap.recentVerdicts['post-compaction-refill'], 1);
  assert.equal(snap.recentVerdicts['post-policy-change'], 1);
});
