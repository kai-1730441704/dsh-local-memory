import {
  isAssistantSourceKind, isDeliveryStatusRecord, isFailedDeliveryStatus,
  isNoOpText, isProactiveSourceKind, isProactiveText, readEventChainId,
} from './_shared/proactive-protocol.js';

export const MAX_HISTORY_MESSAGES = 12;
export const MAX_HISTORY_CHARS = 480;
export const MAX_EVIDENCE_CHARS = 96;
export { stripContinuityMarkers } from './_shared/markers.js';
export { isAssistantSourceKind, isProactiveSourceKind };
export const RECALL_CONTEXT_SOURCES = new Set([
  'compact-checkpoint',
  'compaction',
  'auto-recall',
  'runtime-context',
  'skill-catalog',
  'tool-registry',
  'time-context',
  'tmux-context',
  'agent-instructions',
  'skill-invocation',
  'repeat-tool-reminder',
  'working-directory',
  'model-selection',
  'user-approval',
  'ptc-mode',
  'plan-mode',
]);

export function getMessageSourceKind(message) {
  if (!message || typeof message !== 'object') return undefined;
  const direct = message.source?.kind;
  if (typeof direct === 'string' && direct) return direct;
  const meta = message.meta?.source?.kind;
  if (typeof meta === 'string' && meta) return meta;
  return direct ?? meta;
}

function rawMessageText(message) {
  if (!message) return '';
  if (typeof message === 'string') return message;
  if (typeof message.text === 'string') return message.text;
  if (typeof message.content === 'string') return message.content;
  if (Array.isArray(message.content)) {
    return message.content
      .map((part) => (typeof part === 'string' ? part : typeof part?.text === 'string' ? part.text : ''))
      .filter(Boolean)
      .join('\n');
  }
  return '';
}

export function isDialogueRoleKind(role, kind) {
  const normalized = String(role || '').toLowerCase();
  if (normalized === 'assistant') return isAssistantSourceKind(kind);
  if (normalized === 'user') return !kind || kind === 'user' || kind === 'user-question-reply';
  return false;
}

export function isDeliveryStatusMessage(message) {
  return isDeliveryStatusRecord(message);
}

export function isProactiveTriggerMessage(message) {
  if (!message || typeof message !== 'object') return false;
  if (isProactiveSourceKind(getMessageSourceKind(message))) return true;
  const role = String(message.role || message.senderRole || '').toLowerCase();
  if (role && role !== 'user') return false;
  return isProactiveText(rawMessageText(message));
}

export function isNoOpOrSuppressedAssistant(message) {
  if (!message || typeof message !== 'object') return false;
  const role = String(message.role || message.senderRole || '').toLowerCase();
  if (role !== 'assistant') return false;
  if (message.suppressed === true || message.noop === true || message.autoWake === true || message.aborted === true) {
    return true;
  }
  const status = message.deliveryStatus ?? message.meta?.deliveryStatus ?? message.source?.deliveryStatus;
  if (isFailedDeliveryStatus(status)) return true;
  return isNoOpText(rawMessageText(message));
}

export function pairedProactiveIndices(messages, limit = messages?.length ?? 0) {
  const excluded = new Set();
  if (!Array.isArray(messages) || limit <= 0) return excluded;
  const bound = Math.min(messages.length, limit);
  const failedChains = new Set();
  for (let i = 0; i < messages.length; i += 1) {
    const m = messages[i];
    if (!isDeliveryStatusMessage(m)) continue;
    const data = m.data ?? m;
    const cid = data?.chainId;
    const status = data?.status;
    if (typeof cid === 'string' && cid) {
      if (isFailedDeliveryStatus(status)) failedChains.add(cid);
      else if (status === 'confirmed') failedChains.delete(cid);
    }
  }
  let inProactive = false;
  for (let i = 0; i < bound; i += 1) {
    const m = messages[i];
    if (!m || typeof m !== 'object') continue;
    if (isDeliveryStatusMessage(m)) {
      excluded.add(i);
      continue;
    }
    const kind = getMessageSourceKind(m);
    if (typeof kind === 'string' && RECALL_CONTEXT_SOURCES.has(kind)) continue;
    if (isProactiveTriggerMessage(m)) {
      excluded.add(i);
      inProactive = true;
      continue;
    }
    const role = String(m.role || m.senderRole || '').toLowerCase();
    if (role === 'user') {
      inProactive = false;
      continue;
    }
    const chainId = readEventChainId(m);
    if (inProactive || isNoOpOrSuppressedAssistant(m) || (typeof chainId === 'string' && failedChains.has(chainId))) {
      excluded.add(i);
    }
  }
  return excluded;
}

export const isConversationMessage = (message) => {
  if (!message || typeof message !== 'object') return false;
  if (isDeliveryStatusMessage(message)) return false;
  const sourceKind = getMessageSourceKind(message);
  if (typeof sourceKind === 'string') {
    if (RECALL_CONTEXT_SOURCES.has(sourceKind)) return false;
  }
  if (isProactiveTriggerMessage(message) || isNoOpOrSuppressedAssistant(message)) return false;
  const role = String(message.role || message.senderRole || '').toLowerCase();
  if (role === 'assistant' && !isAssistantSourceKind(sourceKind)) return false;
  return true;
};

export const SOCIAL = /^(?:你好(?:啊|呀|哇)?|您好|嗨|哈啰|哈喽|早[啊呀安]?|早上好|午安|下午好|晚上好|晚安|谢谢(?:你|啦|哈|啊)?|多谢|拜拜|再见|在[吗嘛]|周末愉快|(?:今天|最近)过得怎么样|好(?:的|呀|啊)?|哈{2,}|呵{2,}|嗯+|哦+|ok(?:ay)?|hey|hi|hello|good (?:morning|afternoon|evening|night)|thanks|thank you)(?=$|[\s,，。.!！?？~～、\p{Extended_Pictographic}])/iu;
export const SOCIAL_END = /^[\s\p{P}\p{Extended_Pictographic}\u200d\uFE0F]*$/u;
export const SOCIAL_SEPARATOR = /^[\s,，。.!！?？~～、]+/u;
export const PAST = /上(?:一)?次|上回|上(?:一)?[周月年版]|前(?:天|几天|一阵)|昨天|昨晚|以前|之前|先前|当时|当初|那次|那天|还记得|记不记得|说过|聊过|提过|做过|试过|原来/u;
export const RECURRENCE = /(?:^|[，,。！？\s])(?:我|它|这次|今天)?又(?:碰到|遇到|出现|卡|报错|失[败效]|崩|断|掉|没|打不开|连不上|出问题|不行|来了|忘)|老毛病/iu;
export const REFERENCE = /[这那](?:[个款件版套种条份]|[一两二三四五六七八九十\d]+[个条项种套版])|这些|^那些|它(?:们)?|同样的|一样的/u;
export const RECALL_SIGNALS = ['past', 'recall_particle', 'continuation', 'recurrence', 'persistence'];
export const STAGE_PREFIX = /^(?:\s*(?:（[^）]*）|\([^)]*\)|\*[^*]*\*))+\s*/u;
export const RECALL_QUESTION = /[？?]|态度|原因|怎么|为什么|到底|当时|记得/u;

export const MAX_FOCUSED_CHARS = 110;
export const ELLIPSIS = /^(?:那|所以|以及|还有|好[，,\s]+)?(?:上(?:一)?次|上回|之前|以前|当时|当初|后来|那次|那天|昨天|昨晚|前天|上周|上个月)(?:的|呢|吗|[？?]|怎么|怎样|为什么|是怎么|是谁|在哪|用的是|都做|还|$)/u;
export const BARE_RECALL = /^(?:你|那|所以)?(?:还记得|记不记得|想起来了)(?:吗|么|没|没有|不)?$/u;
export const LOCAL_REFERENCE = /^(?:那(?:就)?|所以)?(?:先|还是)?(?:选|用|看|试)(?:第[一二三四五六七八九十\d]+[个条项种套版]?|前者|后者|这个|那个)(?:吧|呀|呢|了|就行)?$/u;
export const LOCAL_QUESTION = /^(?:那|所以|刚才)?(?:刚刚|刚才)?(?:这个|那个|第[一二三四五六七八九十\d]+[个条项种套版]|前者|后者|它)(?:呢|是什么|什么意思|怎么(?:弄|用|做|改|选|处理)|为什么|怎么样|可以吗|行吗)$/u;
export const SWITCH = /^(?:另外|对了|顺便问(?:一下)?|换个话题|说回(?:正事)?|回到正事|另一个问题|(?:哈哈)?不说这个了)(?:[，,：:\s]+|$)/u;
export const MULTIPLE_TOPICS = /(?:另外|顺便|另一个|另一个问题|以及另一|要么|二选一|两个(?:主题|话题|问题)|换个话题)/u;
export const PAIR_REFERENCE = /[这那][两二2][个项种]/u;
export const PAIR_SEPARATOR = /和|与|以及|、|\band\b/iu;
export const SHARED_ATTRIBUTE = /尺寸|大小|多大|多宽|多高|多长|多重|规格|比例|参数|哪[儿里]|\b(?:size|width|height|ratio|where)\b/iu;
export const EVIDENCE_PREFACE = /^(?:(?:我|我们|刚才|现在|今天|正|在|刚|想|准备)+)?(?:聊的是|在谈的是|在说的是|说到|看到|浏览|在看|核对|研究|讨论|对比)\s*/u;
export const SENTENCE_BREAK = /[。！？!?；;\r\n]+/u;
export const CASUAL_SEPARATOR = /[，,。！？!?；;~～\r\n]+/u;
export const CASUAL_STATEMENT = /^(?:(?:我|今天|现在)?(?:刚|刚刚|才)?(?:醒|睡醒|起床|到家|下班|吃完饭|洗完澡)(?:了|啦|呀)?|(?:我|今天|现在)?(?:有点|有些|挺|很|好|太)?(?:累|困|饿)(?:了|啦|呀|啊|死了)?|(?:我)?想(?:睡一会(?:儿)?|歇一会(?:儿)?|躺一会(?:儿)?|休息一下)(?:了|啦|呀)?|(?:我)?(?:笑死(?:我)?了?|太好笑了)(?:哈+)?|(?:hey|hi|hello)\s+there)$/iu;
export const LOCAL_AGREEMENT = /^(?:那|就|那就|还是)?(?:先)?(?:按|照)(?:刚才|刚刚|前面)(?:说的|讲的|定的)?(?:来|做|办|弄|执行)?(?:吧|了|就行)?$/u;
export const LOOKUP_REQUEST = /^(?:请(?:你)?|帮我)?(?:检索|查找|查一下|搜一下|查询|搜索)|\b(?:lookup|search|recall)\b/iu;

export const SPECIFIC_IDENTIFIER = /[._\d-]|[a-z][A-Z]|^[A-Z][a-z]{3}|^[A-Z]{4,}$/;
export const GENERIC_IDENTIFIER = new Set(['docs', 'example', 'guide', 'manual', 'overview', 'report', 'section']);
export const WORDS = new Intl.Segmenter('zh', { granularity: 'word' });
export const GENERAL_WORDS = new Set(
  '我 你 他 她 它 我们 你们 他们 它们 怎么 怎样 为什么 什么 哪个 哪里 哪些 哪几 多少 什么样 是 是不是 有没有 有 没有 过 还 都 就 也 又 的 了 呢 吗 嘛 吧 啊 呀 和 与 或 还是 如果 因为 所以 之前 以前 过去 原来 当时 当初 昨天 昨晚 前天 后来 上次 上回 一次 那次 上周 那天 记得 知道 上一 这次 这个 那个 这些 那些 这种 那种 那条 这条 那份 这份 这套 那套 一样 同样 那 再 想 看 看看 讨论 聊聊 说 提 重新 做 弄 处理 问题 解决 方法 情况 方案 事情 结果 计划 内容 刚才 分别 跟 现在 已经 需要 应该 怎么样 提过 聊过 要不要 讨论过 用 选择 试 改 具体 最后 继续 一下 where what why the how was it and for'.split(' '),
);
export const FOLLOWUP_WORDS = new Set('来着 哪儿 一般 意思 解释 规定 对应 的是 哪一 到底 多大 干什么 提到 关系 究竟 特征 风格 体现 自己 我在 跟上 性的 以前 上回 找回 回来 找回来了 历史 还是 老毛病 原来的 还记得 记不记得 一起 真的 一会 一下子 平常 几个 儿 里 上 下 从 说的 按照 还是 这个 文件 回答 细节 相关 我们的 能不能'.split(' '));
export const SINGLE_STOP = new Set('的不了在和与被把那这又还就也都看调排组用能可按来去从要想对中个上下一两几条成改会没问做地得的性呀吗啦么说边往顺凑贴他她'.split(''));
export const ENGLISH_STOP = new Set('about above after again before could every hello other please should thank there these think those under which while would unsure'.split(' '));

export const NON_ENTITY = new Set('规格 规则 硬规则 规矩 定的 大小 方法 办法 地方 版本 这回 里头 之前 先前 原先 早先 以前 回去 按照 安排 一套 什么样 对应 一起 多少 处理 问过 交代 遇到 改成 换成'.split(' '));
export const BARE_REFERENCE = /[这那](?:[一两二2]?[个款件版套种条份])|这些|那些/u;
export const REFERENCE_FOLLOWUP = /^(?:[\s，。！？,!?]|是|要|该|应该|能|到底|怎么|究竟|现在|以前|之前|有什么|.{0,3}(?:多大|多少)|[^，。！？]{1,12}的(?:为什么|怎么|呢|[？?])|$)/u;
export const VAGUE_REFERENCE = /(?:怎么|咋)?又(?:变成)?[这那]样|(?:同一|还是同|原来那)[个件处]|[这那]份.{0,7}(?:名字|叫什么)|(?:^|[，,\s])它们?|同样的|一样的/u;
export const DEFERRED_CHOICE = /(?:按|照|跟|用|继续|沿用).{0,16}(?:以前|之前|先前|原来|上次|上回|定|说好|旧|惯例)/u;
