export const experiments = Object.freeze([
  'careStateTopic',
  'groundedAssociationEnabled',
  'activeTokenBudgetEnabled',
]);

const TECHNICAL_QUESTION = /\b(?:api|sql|json|yaml|http|https|css|html|svg|git|npm|pnpm|node|python|typescript|javascript|error|exception|stack|trace|bug|config|schema|port|regex|docker|linux|windows)\b|代码|报错|异常|接口|函数|参数|配置|数据库|脚本|端口|命令|调试|编译|部署/iu;
const stop = /工作|调试|任务|代码|难过|低落|崩溃|伤心|生气|吵架|争执|算了|别|不想|不要|不说|换题|换个话题|再见|晚安|睡了|去躺|停止|私密|秘密|忘掉|删除|记得|之前说|帮我查/u;

export function sharingCue(text) {
  return !stop.test(text) && !TECHNICAL_QUESTION.test(text) && !/[？?]/u.test(text)
    && /又|还在|出摊|开张|路过|刚看到|刚看见|一起|老地方|外号|叫作|开关/u.test(text);
}

// The mention must be copied from a complete, already graded passage.
export function association(items, question, state, now = Date.now(), drops = {}) {
  const drop = key => { drops[key] = (drops[key] ?? 0) + 1; };
  if (!sharingCue(question) || state.noTrace || state.privateMode || state.shielded || state.workLocked
      || state.moodState?.tracks?.V < -0.2 || state.moodState?.ownerDistress || state.moodState?.reconcileBeat > 0) {
    drop('safety');
    return;
  }
  for (const x of items) {
    if (x.privacy !== 'normal' || !['daily', 'global'].includes(x.zone)) {
      drop('privacy');
      continue;
    }
    if (!x.parts?.c1 || !['L0', 'L1'].includes(x.parts.level) || !(x.parts.rr >= 0.25)) {
      drop('below_threshold');
      continue;
    }
    if (x.window?.excerpt !== false || x.excerpt || !x.text?.trim()) {
      drop('incomplete_body');
      continue;
    }
    if (x.tier !== 'A') {
      drop('tier');
      continue;
    }
    if (x.archive_id || /^cold\//u.test(x.source)
        || !Number.isSafeInteger(x.mem_id) || /假设|引用|冷库|吵架|拒绝|不要|不准|别再/u.test(x.text)
        || !/(?:我们|咱们|一起|你叫我|我叫你|你管|你把|你说过)/u.test(x.text)) {
      drop('safety');
      continue;
    }
    const quoted = x.text.match(/[「“『]([^」”』\r\n]{2,14})[」”』]/u)?.[1];
    const common = [...question.matchAll(/(?=([\p{Script=Han}]{3,6}))/gu)].map(m => m[1])
      .flatMap(t => [t, t.slice(0, 4), t.slice(0, 3)])
      .find(t => !/^我们|^一起|^刚看到|^刚看见/u.test(t) && x.text.includes(t));
    if (!common || (!quoted && !/一起.{1,18}(?:去|吃|买|喝|听|看|走|等)/u.test(x.text))) {
      drop('ungrounded');
      continue;
    }
    if ((x.association_until_ms ?? 0) > now) {
      drop('cooldown');
      continue;
    }
    return { item: x, phrase: quoted || common };
  }
}

export function modeHeader(mode, state, hasAssociation) {
  if (state === 'S3' || state === 'S4') return mode ? '线索不足，不猜细节。' : '';
  if (hasAssociation) return '可以顺口轻提这一件共同经历或称呼，只说一句，对方不接就停。';
  if (mode === 'explicit_recall') return '按原文明确回忆，保留来源和日期，缺失处说明。';
  if (mode === 'task') return '直接完成任务，相关事实只用于当前步骤。';
  return mode ? '参考背景事实即可，无需强行展开旧事。' : '';
}
