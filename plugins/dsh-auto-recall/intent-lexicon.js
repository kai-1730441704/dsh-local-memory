import { bodyOf } from './lib/human-turn.js';
import { RECALL_POLICY } from './lib/policy-tuning.js';
export { deniesMemoryWrite } from './lib/auth-gate.js';

export function isMemoryCorrection(text) {
  return /你(?:好像|又|把[^。！？]{1,12})?记(?:错|反|混)|^(?:记错了|记反了|别乱记)|不是我[，,\s]*是(?:我[的]?|他|她)|(?:那条|这条|这段|那段).{0,8}(?:记忆|记录).{0,8}(?:不对|错误)|(?:that memory|you remembered).{0,20}wrong/iu.test(text);
}

export function lifeContinuityTopic(text) {
  return /又(?:得|要|在|开始)?(加班|熬夜)/u.exec(text)?.[1];
}

const CUES = {
  reaction: /^(?:原来如此|原来是?这样|懂了|明白了|是吗|真的吗)/u,
  past: /上(?:一)?次|上回|上(?:一)?[周月年版]|上礼拜|前(?:天|几天|一阵)|昨[天晚]|以前|之前|先前|早先|当时|当初|那次|那天|那会儿?|说过|聊过|提过|做过|试过/u,
  recall_particle: /来着|还记得|记不记得|是不是说过|有没有说过/u,
  continuation: /老(?:规矩|样子|办法|一套|做法|配置)|照(?:旧|老样子|原样)|沿用|按惯例|(?:跟|和|同)(?:上次|之前|以前|原来|平时)一样|(?:按|照|用|从)(?:我们|咱们)?(?:原来|之前|上次|以前|说好|定好|定)(?:定|选|说)?(?:的|那个)|改回原来/u,
  session_local: /刚才|刚刚|前面|上面|你刚说/u,
  recurrence: /(?:怎么|咋)又|(?:又|再次)[^，。！？]{0,7}?(?:卡|崩|挂|炸|报错|失败|失效|闪退|爆|断|掉|连不上|打不开|出现|出问题|不行|没反应|来了|画成|变成?|这样)/u,
  personal_state: /又(?:饿|困|累|胖|瘦|下雨|下雪|堵车)/u,
  persistence: /(?:还是|依然|仍然|照样|一直|老是|总是)[^，。！？]{0,5}?(?:没好|不行|报错|卡|崩|失败|不对|那样|老样子)|老(?:毛病|问题|bug)|同样的(?:错|问题|报错)/iu,
  problem: /报错|错误|异常|error|exception|\boom\b|爆显存|超时|timeout|卡住|闪退|\b40[34]\b|\b500\b|失败|没好|不行/iu,
  question: /[?？]|怎么|什么|为何|多少|哪|有没有|几(?:个|种|条)|吗(?:[。！!]?$)/u,
};

export function scoreIntent(query, hasEntity) {
  query = bodyOf(query);
  const signals = [];
  let score = 0;
  const add = (name, weight, matched = CUES[name]?.test(query)) => {
    if (!matched) return;
    signals.push(name);
    score += weight;
  };
  const life = Boolean(lifeContinuityTopic(query));
  const personal = !life && CUES.personal_state.test(query);
  const reaction = CUES.reaction.test(query);
  add('reaction', -3, reaction);
  add('personal_state', -4, personal);
  add('life_continuity', RECALL_POLICY.lifeIntent, life);
  add('past', 3, !reaction && CUES.past.test(query));
  add('recall_particle', 3);
  add('continuation', 3, !CUES.session_local.test(query) && CUES.continuation.test(query));
  add('recurrence', 3, !personal && CUES.recurrence.test(query));
  add('persistence', 2);
  add('problem', 1);
  add('entity', 1, hasEntity);
  add('question', 1);
  return { intentScore: score, intentSignals: signals };
}
