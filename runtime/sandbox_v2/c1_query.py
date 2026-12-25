"""Zero-IO query routing, contrastive probes, actor alignment, and predicate coverage."""
from functools import lru_cache
import math
import re

from ._contracts import markers_py
from .retrieval_index import EN_STOP, FILLER

TOKEN = re.compile(r"[a-z0-9_]+(?:[.:/\\-][a-z0-9_]+)*", re.I)
STOP = frozenset("the and for from which what you that this with when where how was not are why can any his her have".split())
HARD_ACTOR_CONFLICTS = frozenset({"conflict_self_report", "conflict_no_mention", "conflict_mixed_pronoun"})

_EN_AUX_OR_VERB = (
    r"is|was|are|were|am|be|been|being|did|does|do|has|have|had|would|could|should|will|can|may|might|must|"
    r"brings?|makes?|takes?|helps?|keeps?|likes?|loves?|means?|needs?|shows?|wants?|works?|gives?|"
    r"says?|thinks?|feels?|gets?|goes?|comes?|happens?|seems?|looks?|runs?|uses?|prefers?|"
    r"causes?|inspires?|motivates?|matters?|belongs?|depends?|includes?|contains?|requires?|"
    r"provides?|supports?|allows?|prevents?|affects?|reminds?|tells?|holds?|becomes?|remains?|exists?|"
    r"sends?|creates?|drives?|breaks?|fixes?|solves?|generates?|triggers?|enables?|"
    r"knows?|believes?|hopes?|expects?|begins?|speaks?|hears?|sees?|watches?|stays?|sits?|puts?|lets?|"
    r"bothers?|scares?|excites?|calms?|cheers?|defines?|represents?|connects?|separates?|distinguishes?|"
    r"reduces?|increases?|improves?|produces?|follows?"
)
_EN_NON_PLURAL_NOUN = (
    rf"(?!(?:{_EN_AUX_OR_VERB}|"
    r"this|that|these|those|its|his|hers|ours|yours|theirs|always|perhaps|sometimes|else|besides|less|yes|thus|plus|"
    r"series|species|news|lens|alias|bias|canvas|atlas|christmas|chaos|cosmos|ethos|pathos|gas|bus)\b)"
)
_EN_NON_MODIFIER = (
    rf"(?!(?:{_EN_AUX_OR_VERB}|"
    r"he|she|they|we|you|it|there|who|whom|whose|where|when|why|how|if|whether|to|for|from|with|about|in|on|at|by)\b)"
)
_EN_PLURAL_NOUN = rf"{_EN_NON_PLURAL_NOUN}(?-i:[a-z]{{3,}}(?<![sui])s(?<!ics))\b"
MULTI_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:all|both|every|each|list|compare|comparison|difference|differences|between|"
    rf"(?:which|what)\s+(?:all\s+)?{_EN_PLURAL_NOUN}|"
    r"how\s+many|multiple|several|timeline|history|over\s+time|changes|changed|"
    r"before\s+and\s+after|first\s+and\s+second|together|besides|as\s+well\s+as)\b"
    r"|有哪些|哪几|所有|全部|分别|列出|清单|对比|比较[^，。！？!?]{1,12}(?:和|与|跟)|区别|不同|一共|总共|几次|几个|哪些|"
    r"前后|变化|历程|时间线|以及|还有哪些|都[^，。！？!?]{1,4}过|都喜欢"
    r")",
    re.I,
)
_TEMPORAL_ROUTE_RE = re.compile(
    r"(?:\b(?:when|what\s+(?:date|year|month|day|time)|which\s+(?:year|month|day|date)|"
    r"how\s+long|how\s+many\s+(?:days|weeks|months|years)|how\s+ago|since\s+when|"
    r"before\s+or\s+after|first\s+time|last\s+time)\b"
    r"|什么时候|何时|哪天|哪一天|哪年|哪一年|几月|几号|多久|多长时间|第几次|第一次|最后一次|之前还是之后)",
    re.I,
)
_INFER_ROUTE_RE = re.compile(
    r"(?:\b(?:likely(?:\s+to)?|probably|personality|traits?|values?|character|"
    r"what\s+kind\s+of\s+person|"
    r"(?:would|might)\s+\w+\s+(?:likely|probably|prefer|like|enjoy|choose|want|consider|"
    r"recommend|support|pursue|feel|react|agree|disagree|be\s+interested|be\s+described|be\s+considered))\b"
    r"|性格|为人|价值观|适合什么|可能|会不会|更偏向|倾向|什么样的人|会怎么选|会怎么想)",
    re.I,
)
_PARTIAL_ROUTE_RE = re.compile(
    r"(?:"
    rf"\b(?:(?:list|all|which|what)\s+{_EN_PLURAL_NOUN}"
    rf"|(?:list|all|which|what)\s+(?:of\s+)?(?:the\s+)?{_EN_NON_MODIFIER}(?-i:[a-z]{{2,}})\s+(?:of\s+(?:the\s+)?)?{_EN_PLURAL_NOUN}"
    r"|items|examples|things|activities|events)\b"
    r"|有哪些|哪几|列出|都[^，。！？!?]{1,4}过"
    r")",
    re.I,
)
_CONTRASTIVE_INTERROGATIVE_RE = re.compile(
    r"(?:[?？]$|^\s*(?:would|does|did|do|is|was|are|were|can|could|should|will|which|what|who|compare|between)\b|"
    r"\b(?:vs\.?|versus)\b|还是|或者|对比|比较)",
    re.I,
)
_CONTRASTIVE_SPLIT_EN_RE = re.compile(r"\s+(?:or|vs\.?|versus)\s+", re.I)
_CONTRASTIVE_SPLIT_ZH_RE = re.compile(r"\s*(?:还是|或者|对比)\s*")
_CONTRASTIVE_PREFIX_ZH_RE = re.compile(r"^(?:(?:请|麻烦)(?:帮我)?|帮我)?(?:对比|比较)(?:一下)?\s*(.+?)\s*(?:和|与|跟)\s*(.+)$")

_EN_ACTOR_STOP = frozenset((
    "i me my you your we us our he him his she her they them their it its this that these those there here "
    "what when where which who whom whose why how the a an and or but not no yes all any some both each every "
    "other another first second third last next monday tuesday wednesday thursday friday saturday sunday "
    "january february march april may june july august september october november december spring summer autumn "
    "fall winter christmas thanksgiving easter new north south east west united states america american english "
    "chinese french spanish german japanese korean lgbtq python redis postgres postgresql sqlite docker linux "
    "windows macos github google apple amazon microsoft openai claude qwen project kestrel neovim lua lsp nomad "
    "consul rust java node react typescript javascript http https json yaml sql fts cuda torch pytorch gpu cpu "
    "ram vram api cli sdk mcp user assistant system model server client worker plugin memory"
).split())
_ZH_ACTOR_STOP = frozenset((
    "用户 助手 系统 项目 我们 你们 他们 她们 它们 大家 这里 那里 这个 那个 今天 昨天 明天 上次 之前 最近 "
    "现在 以后 以前 怎么 什么 哪个 哪里 为什 如何 是否 可以 需要 应该 已经 一直 或者 以及 因为 所以 如果 "
    "但是 而且 关于 对于 通过 使用 运行 启动 停止 测试 检查 修复 更新 删除 忘记 记忆 文档 文件 代码 配置 "
    "服务 模型 接口 端口 数据 本地 桌面 工作 日常 私密 通用 小时 小心 小型 小说 小学 小事 小点 小块 小片 "
    "小段 小节 小步 老是 老旧 老实 老人 老化 阿里 老师 老板 请问 记得 知道 偏好 规则 习惯 工具 饮食 运动 "
    "周末 晚上 早上 上午 下午 中午 公司 学校 朋友 家人 对方 别人"
).split())
_EN_AUX_ACTOR = re.compile(
    r"\b(?i:did|does|do|has|have|had|is|was|are|were|will|would|can|could|should|might)\s+"
    r"(?:(?:Dr|Mr|Mrs|Ms)\.?\s+)?([A-Z][a-z]{1,20})(?:\s+(?i:and)\s+(?:(?:Dr|Mr|Mrs|Ms)\.?\s+)?([A-Z][a-z]{1,20}))?\b"
)
_EN_POSS_ACTOR = re.compile(r"\b([A-Z][a-z]{1,20})(?:'s|’s)\b")
_EN_INIT_SUBJ_ACTOR = re.compile(
    r"^\s*(?:(?:Dr|Mr|Mrs|Ms)\.?\s+)?([A-Z][a-z]{1,20})(?:\s+and\s+([A-Z][a-z]{1,20}))?\s+"
    r"(?:said|told|went|bought|made|moved|got|had|has|is|was|likes|loves|prefers|"
    r"works|lives|plays|reads|wrote|visited|adopted|started|finished|attended|joined|ran|"
    r"won|lost|gave|sent|received|met|saw|found|decided|planned|wanted|needed|used|thinks|"
    r"believes|mentioned|asked)\b"
)
_EN_WHO_OBJ_ACTOR = re.compile(r"\b(?i:who|whom)\s+[a-z]+\s+(?:(?i:to\s+))?([A-Z][a-z]{1,20})\b")
_EN_BETWEEN_ACTOR = re.compile(r"\b(?i:between)\s+([A-Z][a-z]{1,20})\s+(?i:and)\s+([A-Z][a-z]{1,20})\b")
_EN_ACCORDING_ACTOR = re.compile(r"\b(?i:according\s+to)\s+([A-Z][a-z]{1,20})\b")
_ZH_PREFIX_ACTOR = re.compile(
    r"(?:^|(?<=[\s，,。！？!?、：:和跟与对向给让被把问找看像比])|(?<=请问)|(?<=记得)|(?<=知道)|(?<=关于))"
    r"((?:小|老|阿)[\u4e00-\u9fff])"
    r"(?=$|[\s，,。！？!?、：:的说过觉得认为喜欢讨厌买去画住在做和跟与被把是从给向让叫吃喝玩看写跑问答讲提曾刚又也还都就没不会能要想上下回出进过了吗呢呀吧])"
)
_ZH_SUBJ_ACTOR = re.compile(
    r"(?:^|(?<=[\s，,。！？!?])|(?<=请问)|(?<=还记得)|(?<=记得)|(?<=你知道)|(?<=知道)|(?<=关于))"
    r"([\u4e00-\u9fff]{2,3}?)(?:(?:和|跟|与)([\u4e00-\u9fff]{2,3}?))?"
    r"(?:一起|都)?(?:说过|觉得|认为|喜欢|讨厌|买了|去了|画了|住在|做了|参加|提到|告诉|写了|看了|吃了|养了)"
)
_ZH_ACTOR_BAD_CHARS = frozenset("的了是在有和与这那什怎哪几多很太都也就还又被把让给对向从为我你您他她它咱不没能会要")
_FIRST_PERSON_EN = re.compile(r"\b(?:i|me|my|mine|myself|i'm|i've|i'd|i'll)\b", re.I)
_SECOND_OR_WE_EN = re.compile(
    r"\b(?:you|your|yours|yourself|yourselves|you're|you've|you'd|you'll|"
    r"we|us|our|ours|ourselves|we're|we've|we'd|we'll)\b",
    re.I,
)
_FIRST_PERSON_ZH = re.compile(r"(?<![你您他她它咱])我(?!们)")
_SECOND_OR_WE_ZH = re.compile(r"你|您|你们|我们|咱们")
_PRED_AUX_STOP = frozenset((
    "do does did has have had been being will would could should might may must was were are is am "
    "into onto about over after before during with without from that this these those their they them "
    "there here ever then than also just very went going go get got"
).split())
_speaker_prefix_re = markers_py.speaker_prefix_re


def route_instruct(query, purpose):
    """Select static allowlisted reranker instruction mode (open-domain permanently 'clue')."""
    if purpose != "active":
        return "strict_attr"
    q = query or ""
    if _INFER_ROUTE_RE.search(q):
        return "clue"
    if MULTI_CUE_RE.search(q) or _PARTIAL_ROUTE_RE.search(q):
        return "partial_fact"
    return "clue"


def route_embed_mode(query, purpose):
    if purpose != "active":
        return "auto"
    q = query or ""
    if _TEMPORAL_ROUTE_RE.search(q):
        return "temporal"
    if _INFER_ROUTE_RE.search(q):
        return "open_domain"
    if MULTI_CUE_RE.search(q) or _PARTIAL_ROUTE_RE.search(q):
        return "multi_hop"
    return "active"


def _quotes_balanced(text):
    return (
        text.count('"') % 2 == 0
        and text.count("“") == text.count("”")
        and text.count("「") == text.count("」")
        and text.count("『") == text.count("』")
    )


def _contrastive_probes(query):
    """Detect EN/ZH interrogative or comparative splits with >=2 units/side; return <=2 probes."""
    q = (query or "").strip()
    has_han = bool(re.search(r"[\u3400-\u9fff]", q))
    min_len = 6 if has_han else 12
    if len(q) < min_len or len(q) > 300 or not _CONTRASTIVE_INTERROGATIVE_RE.search(q):
        return ()
    body = re.sub(r"[?？!.。\s]+$", "", q).strip()
    en_parts = _CONTRASTIVE_SPLIT_EN_RE.split(body)
    is_zh = False
    if len(en_parts) == 2:
        left, right = en_parts[0].strip(), en_parts[1].strip()
    elif match := _CONTRASTIVE_PREFIX_ZH_RE.match(body):
        left, right, is_zh = match.group(1).strip(), match.group(2).strip(), True
    else:
        zh_parts = _CONTRASTIVE_SPLIT_ZH_RE.split(body)
        if len(zh_parts) != 2 or not zh_parts[0].strip() or not zh_parts[1].strip():
            return ()
        left, right, is_zh = zh_parts[0].strip(), zh_parts[1].strip(), True
    if not (_quotes_balanced(left) and _quotes_balanced(right)):
        return ()
    left_units = re.findall(r"[A-Za-z0-9_'-]+|[\u3400-\u9fff]", left)
    right_units = re.findall(r"[A-Za-z0-9_'-]+|[\u3400-\u9fff]", right)
    if len(left_units) < 2 or len(right_units) < 2:
        return ()
    p1 = left
    if not is_zh:
        lw_raw, rw_raw = left.split(), right.split()
        if len(lw_raw) > len(rw_raw) and len(rw_raw) >= 2:
            p2 = (" ".join(lw_raw[:-len(rw_raw)]) + " " + right).strip()
        else:
            p2 = right
    else:
        p2 = right
    return tuple(dict.fromkeys(p for p in (p1, p2) if p and p != body))[:2]


def _valid_en_actor(name):
    n = (name or "").strip()
    return 2 <= len(n) <= 24 and n.casefold() not in _EN_ACTOR_STOP


def queried_actors(query):
    """Deterministic EN/ZH queried person-subject extractor."""
    if not query or not isinstance(query, str):
        return []
    found, seen = [], set()

    def add(name):
        n = (name or "").strip()
        key = n.casefold()
        if n and key not in seen:
            seen.add(key)
            found.append(n)

    for m in _EN_AUX_ACTOR.finditer(query):
        for g in (m.group(1), m.group(2)):
            if g and _valid_en_actor(g):
                add(g)
    for m in _EN_POSS_ACTOR.finditer(query):
        if _valid_en_actor(m.group(1)):
            add(m.group(1))
    for pat in (_EN_INIT_SUBJ_ACTOR, _EN_WHO_OBJ_ACTOR, _EN_BETWEEN_ACTOR, _EN_ACCORDING_ACTOR):
        for m in pat.finditer(query):
            for g in m.groups():
                if g and _valid_en_actor(g):
                    add(g)
    if re.search(r"[\u3400-\u9fff]", query):
        for m in re.finditer(r"(?<![A-Za-z0-9_])([A-Z][a-z]{1,20})(?![A-Za-z0-9_])", query):
            if _valid_en_actor(m.group(1)):
                add(m.group(1))
    for m in _ZH_PREFIX_ACTOR.finditer(query):
        cand = m.group(1)
        if cand not in _ZH_ACTOR_STOP:
            add(cand)
    for m in _ZH_SUBJ_ACTOR.finditer(query):
        for cand in (m.group(1), m.group(2)):
            if cand and cand not in _ZH_ACTOR_STOP and not any(c in _ZH_ACTOR_BAD_CHARS for c in cand):
                add(cand)
    return found


def _actor_name_matches(cand_actor, query_actor):
    ca = (cand_actor or "").strip().casefold()
    qa = (query_actor or "").strip().casefold()
    if not ca or not qa:
        return False
    if ca == qa:
        return True
    c_parts, q_parts = ca.split(), qa.split()
    return bool(c_parts and q_parts and (c_parts[0] == qa or q_parts[0] == ca))


@lru_cache(maxsize=256)
def _actor_mention_re(actor):
    if actor.isascii():
        return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(actor) + r"(?:'s|’s)?(?![A-Za-z0-9_])", re.I)
    return re.compile(re.escape(actor))


def _strip_speaker_prefix(text, cand_actor):
    body = (text or "").strip()
    if cand_actor:
        clean = str(cand_actor).strip()
        if clean:
            body = markers_py.speaker_prefix_re(clean).sub("", body, count=1)
    return body


@lru_cache(maxsize=256)
def _vocative_res(qa):
    esc = re.escape(qa)
    if qa.isascii():
        return (
            (
                re.compile(
                    r"(?:^|(?<=[.!?。！？])\s*)(?:hey|hi|hello|dear|yo|oh|well|thanks|thank\s+you|"
                    r"wow|aww|haha|lol|omg|yeah|yes|no|sure|okay|ok|sorry|congrats|congratulations|"
                    r"good\s+(?:morning|afternoon|evening|night))[,!\s]+" + esc + r"\s*[!,.:;—-]\s*",
                    re.I,
                ),
                " ",
            ),
            (re.compile(r"(?:^|(?<=[.!?。！？])\s*)" + esc + r"\s*[,!]\s+", re.I), " "),
            (re.compile(r",\s*" + esc + r"\s*(?=[.!?。！？]|\s*$)", re.I), ""),
        )
    return (
        (
            re.compile(
                r"(?:^|(?<=[。！？!?])\s*)(?:嗨|嘿|哈喽|你好|谢谢|哇|哈哈|嗯|对啦|对了)?\s*" + esc + r"\s*[，,！!]\s*"
            ),
            " ",
        ),
        (re.compile(r"[，,]\s*" + esc + r"\s*(?=[。！？!?啊呀呢吧]*\s*$)"), ""),
    )


def _strip_vocatives(body, query_actors):
    out = body
    for qa in query_actors:
        for rx, repl in _vocative_res(qa):
            out = rx.sub(repl, out)
    return out


def _has_raw_actor_mention(query_actors, cand_actor, text):
    if not query_actors:
        return False
    body = _strip_speaker_prefix(text, cand_actor)
    return any(_actor_mention_re(qa).search(body) for qa in query_actors)


def classify_actor(query_actors, cand_actor, text):
    """Vocative-stripped actor alignment classifier."""
    if not query_actors or not cand_actor or not str(cand_actor).strip():
        return "none"
    cand_clean = str(cand_actor).strip()
    if any(_actor_name_matches(cand_clean, qa) for qa in query_actors):
        return "match_speaker"
    cand_ascii = cand_clean.isascii()
    if (cand_ascii and all(not qa.isascii() for qa in query_actors)) or (
        not cand_ascii and all(qa.isascii() for qa in query_actors)
    ):
        return "none"
    body = _strip_speaker_prefix(text, cand_clean)
    stripped = _strip_vocatives(body, query_actors)
    if any(_actor_mention_re(qa).search(stripped) for qa in query_actors):
        return "match_3p_mention"
    has_1p = bool(_FIRST_PERSON_EN.search(stripped) or _FIRST_PERSON_ZH.search(stripped))
    has_2p_or_we = bool(_SECOND_OR_WE_EN.search(stripped) or _SECOND_OR_WE_ZH.search(stripped))
    if has_1p and has_2p_or_we:
        return "conflict_mixed_pronoun"
    if has_1p:
        return "conflict_self_report"
    if has_2p_or_we:
        return "ambig_you_only"
    return "conflict_no_mention"


def _predicate_coverage(query, q_actors, pool_items, full_texts, *, raw_cos=0.0):
    """Speaker-stripped pool-IDF predicate coverage c(s); 1.0 when P(q) empty or cross-lingual."""
    if not query or not pool_items:
        return {}
    pred_q = query
    for qa in q_actors:
        pred_q = _actor_mention_re(qa).sub(" ", pred_q)
    actor_lows = {qa.casefold() for qa in q_actors}
    terms = set()
    for w in re.findall(r"[\u3400-\u9fff]{2,}", pred_q):
        for i in range(len(w) - 1):
            bg = w[i:i + 2]
            if bg not in FILLER and bg not in q_actors:
                terms.add(bg)
    for w in TOKEN.findall(pred_q):
        lw = w.lower()
        if len(lw) > 1 and lw not in EN_STOP and lw not in STOP and lw not in _PRED_AUX_STOP and lw not in actor_lows:
            terms.add(lw)
    if not terms:
        return {x["chunk_id"]: 1.0 for x in pool_items}
    q_has_han = bool(re.search(r"[\u3400-\u9fff]", pred_q))
    q_has_ascii = bool(re.search(r"[a-z]{3,}", pred_q, re.I))
    hays, cross = {}, {}
    for x in pool_items:
        cid = x["chunk_id"]
        cand_actor = x.get("_actor") if "_actor" in x else x.get("actor")
        raw = full_texts.get(cid, x["text"])
        body = _strip_speaker_prefix(raw, cand_actor)
        head = x.get("heading_full") or x.get("subject") or ""
        hays[cid] = (head + "\n" + body).lower().replace("\\", "/")
        s_has_han = bool(re.search(r"[\u3400-\u9fff]", body))
        s_has_ascii = bool(re.search(r"[a-z]{3,}", body, re.I))
        cross[cid] = bool(
            (q_has_han and not s_has_han)
            or (not q_has_han and q_has_ascii and not s_has_ascii)
        )
    n_docs = len(pool_items)
    weights = {}
    hits = {cid: set() for cid in hays}
    for t in terms:
        df = 0
        pat = re.compile(r"(?<![a-z0-9_.-])" + re.escape(t) + r"(?![a-z0-9_-]|\.[a-z0-9])") if t.isascii() else None
        for cid, hay in hays.items():
            if (pat.search(hay) if pat is not None else t in hay):
                hits[cid].add(t)
                df += 1
        weights[t] = math.log((n_docs + 1.0) / (df + 1.0)) + 0.5
    total_w = sum(weights.values())
    if total_w <= 0:
        return {x["chunk_id"]: 1.0 for x in pool_items}
    out = {}
    for cid in hays:
        cov = 1.0 if cross[cid] else sum(weights[t] for t in hits[cid]) / total_w
        rc = raw_cos.get(cid, 0.0) if isinstance(raw_cos, dict) else raw_cos
        if cov < 0.50 and not isinstance(rc, bool) and isinstance(rc, (int, float)) and math.isfinite(rc) and rc >= 0.45:
            cov = max(cov, 0.50)
        out[cid] = cov
    return out
