"""C1 two-route ranking. Inputs have already passed row visibility checks."""
from datetime import datetime, timezone
import math
import re
import time
from contextvars import ContextVar
import numpy as np
from .core import text as core_text
from .retrieval_index import search_clean_fts, FILLER, EN_STOP

PROFILES = ("v2_safe", "c1_shadow", "c1_live")
# Only local test code can attach an observer, never via RPC.
audit = ContextVar("c1_audit", default=None)
weight = ContextVar("c1_weight", default=.80)
TOKEN = re.compile(r"[a-z0-9_]+(?:[.:/\\-][a-z0-9_]+)*", re.I)
QUOTED = re.compile(r'''[“「『‘"'\x60]([^”」』’"'\x60\r\n]{1,80})[”」』’"'\x60]''')
STOP = set("the and for from which what you that this with when where how was not are why can any his her have".split())
HARD_ACTOR_CONFLICTS = frozenset({"conflict_self_report", "conflict_no_mention", "conflict_mixed_pronoun"})
MULTI_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:all|both|every|each|list|compare|comparison|difference|differences|between|"
    r"which\s+(?:ones|things|places|books|activities|events|movies|hobbies|cities|foods|pets|jobs)|"
    r"what\s+(?:all|things|places|activities|events|hobbies|books|movies|kinds|types)|"
    r"how\s+many|multiple|several|timeline|history|over\s+time|changes|changed|"
    r"before\s+and\s+after|first\s+and\s+second|together|besides|as\s+well\s+as)\b"
    r"|有哪些|所有|全部|分别|列出|清单|对比|比较|区别|不同|一共|总共|几次|几个|哪些|前后|变化|历程|时间线|以及|还有哪些|都去过|都做过|都喜欢"
    r")",
    re.I,
)
_EN_ACTOR_STOP = frozenset({
    "i", "me", "my", "you", "your", "we", "us", "our", "he", "him", "his", "she", "her",
    "they", "them", "their", "it", "its", "this", "that", "these", "those", "there", "here",
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "the", "a", "an", "and", "or", "but", "not", "no", "yes", "all", "any", "some", "both",
    "each", "every", "other", "another", "first", "second", "third", "last", "next",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "spring", "summer", "autumn", "fall", "winter", "christmas", "thanksgiving", "easter",
    "new", "north", "south", "east", "west", "united", "states", "america", "american",
    "english", "chinese", "french", "spanish", "german", "japanese", "korean", "lgbtq",
    "python", "redis", "postgres", "postgresql", "sqlite", "docker", "linux", "windows",
    "macos", "github", "google", "apple", "amazon", "microsoft", "openai", "claude", "qwen",
    "project", "kestrel", "neovim", "lua", "lsp", "nomad", "consul", "rust", "java", "node",
    "react", "typescript", "javascript", "http", "https", "json", "yaml", "sql", "fts",
    "cuda", "torch", "pytorch", "gpu", "cpu", "ram", "vram", "api", "cli", "sdk", "mcp",
    "user", "assistant", "system", "model", "server", "client", "worker", "plugin", "memory",
})
_ZH_ACTOR_STOP = frozenset({
    "用户", "助手", "系统", "项目", "我们", "你们", "他们", "她们", "它们", "大家",
    "这里", "那里", "这个", "那个", "今天", "昨天", "明天", "上次", "之前", "最近",
    "现在", "以后", "以前", "怎么", "什么", "哪个", "哪里", "为什", "如何", "是否",
    "可以", "需要", "应该", "已经", "一直", "或者", "以及", "因为", "所以", "如果",
    "但是", "而且", "关于", "对于", "通过", "使用", "运行", "启动", "停止", "测试",
    "检查", "修复", "更新", "删除", "忘记", "记忆", "文档", "文件", "代码", "配置",
    "服务", "模型", "接口", "端口", "数据", "本地", "桌面", "工作", "日常", "私密",
    "通用", "小时", "小心", "小型", "小说", "小学", "小事", "小点", "小块", "小片",
    "小段", "小节", "小步", "老是", "老旧", "老实", "老人", "老化", "阿里", "老师",
    "老板", "请问", "记得", "知道", "偏好", "规则", "习惯", "工具", "饮食", "运动",
})
_EN_AUX_ACTOR = re.compile(
    r"\b(?i:did|does|do|has|have|had|is|was|are|were|will|would|can|could|should|might)\s+"
    r"(?:(?:Dr|Mr|Mrs|Ms)\.?\s+)?([A-Z][a-z]{1,20})(?:\s+(?i:and)\s+(?:(?:Dr|Mr|Mrs|Ms)\.?\s+)?([A-Z][a-z]{1,20}))?\b"
)
_EN_POSS_ACTOR = re.compile(r"\b([A-Z][a-z]{1,20})(?:'s|’s)\b")
_EN_INIT_SUBJ_ACTOR = re.compile(
    r"^\s*(?:(?:Dr|Mr|Mrs|Ms)\.?\s+)?([A-Z][a-z]{1,20})(?:\s+and\s+([A-Z][a-z]{1,20}))?\s+"
    r"(?:said|told|went|bought|painted|made|moved|got|had|has|is|was|likes|loves|prefers|"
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
_DAY_IN_TEXT = re.compile(
    r"\b(20\d{2}-\d{2}-\d{2})\b|"
    r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*,?\s+20\d{2})\b|"
    r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+20\d{2})\b",
    re.I,
)
_TURN_SRC_TAIL = re.compile(r"/D\d+:\d+$")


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


def _actor_mention_re(actor):
    if actor.isascii():
        return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(actor) + r"(?:'s|’s)?(?![A-Za-z0-9_])", re.I)
    return re.compile(re.escape(actor))


def _strip_speaker_prefix(text, cand_actor):
    body = (text or "").strip()
    if cand_actor:
        esc = re.escape(str(cand_actor).strip())
        body = re.sub(
            r"^(?:\[[^\]]{1,24}\]\s*)?(?:\([^)]{1,48}\)\s*)?" + esc + r"\s*[:：]\s*",
            "",
            body,
            count=1,
            flags=re.I,
        )
    return body


def _strip_vocatives(body, query_actors):
    out = body
    for qa in query_actors:
        esc = re.escape(qa)
        if qa.isascii():
            out = re.sub(
                r"(?:^|(?<=[.!?。！？])\s*)(?:hey|hi|hello|dear|yo|oh|well|thanks|thank\s+you|"
                r"wow|aww|haha|lol|omg|yeah|yes|no|sure|okay|ok|sorry|congrats|congratulations|"
                r"good\s+(?:morning|afternoon|evening|night))[,!\s]+" + esc + r"\s*[!,.:;—-]\s*",
                " ",
                out,
                flags=re.I,
            )
            out = re.sub(r"(?:^|(?<=[.!?。！？])\s*)" + esc + r"\s*[,!]\s+", " ", out, flags=re.I)
            out = re.sub(r",\s*" + esc + r"\s*(?=[.!?。！？]|\s*$)", "", out, flags=re.I)
        else:
            out = re.sub(
                r"(?:^|(?<=[。！？!?])\s*)(?:嗨|嘿|哈喽|你好|谢谢|哇|哈哈|嗯|对啦|对了)?\s*" + esc + r"\s*[，,！!]\s*",
                " ",
                out,
            )
            out = re.sub(r"[，,]\s*" + esc + r"\s*(?=[。！？!?啊呀呢吧]*\s*$)", "", out)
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


def _score_to_margin(score, temp=2.5):
    p = min(1.0 - 1e-6, max(1e-6, float(score)))
    return float(temp * math.log(p / (1.0 - p)))


def _source_group(item):
    src = (item.get("source") or "").strip()
    if not src:
        return ""
    if _TURN_SRC_TAIL.search(src):
        return src.rsplit("/", 1)[0]
    return src


def _extract_day(item):
    for field in (item.get("heading_full"), item.get("subject"), (item.get("text") or "")[:96]):
        if not field:
            continue
        m = _DAY_IN_TEXT.search(field)
        if m:
            raw = next(g for g in m.groups() if g)
            return re.sub(r"\s+", " ", raw.replace(",", "")).strip().lower()
    obs = item.get("observed_at")
    if isinstance(obs, (int, float)) and math.isfinite(obs):
        try:
            return datetime.fromtimestamp(float(obs), timezone.utc).strftime("%Y-%m-%d")
        except (OSError, OverflowError, ValueError):
            pass
    mtime = item.get("mtime")
    if isinstance(mtime, str) and len(mtime) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", mtime):
        return mtime[:10]
    return ""


def _norm_heading(item):
    h = (item.get("heading_full") or item.get("subject") or item.get("heading") or "").strip()
    h = re.sub(r"\[D\d+:\d+\]", "", h)
    return core_text.normalize(h)


def _source_day_sig(item):
    grp = _source_group(item)
    day = _extract_day(item)
    head = _norm_heading(item)
    if grp == "auto/window":
        return (grp, head or day)
    return (grp, day or head)


def _session_key(item):
    return (
        (item.get("source") or "").strip(),
        _source_group(item),
        _norm_heading(item),
        _extract_day(item),
        item.get("mem_id"),
    )


def _session_penalty(item, selected, key_cache=None):
    if not selected:
        return 0.0
    src_x, grp_x, head_x, day_x, mid_x = (
        key_cache[id(item)] if key_cache is not None and id(item) in key_cache else _session_key(item)
    )
    worst = 0.0
    for y in selected:
        src_y, grp_y, head_y, day_y, mid_y = (
            key_cache[id(y)] if key_cache is not None and id(y) in key_cache else _session_key(y)
        )
        same_src = bool(src_x and src_x == src_y)
        same_grp = bool(grp_x and grp_x == grp_y)
        same_head = bool(head_x and head_x == head_y)
        same_day = bool(day_x and day_x == day_y)
        if same_src and (same_head or (mid_x is not None and mid_x == mid_y)):
            pen = 1.0
        elif same_grp and same_day:
            pen = 0.7
        elif same_grp or same_day:
            pen = 0.35
        else:
            pen = 0.0
        if pen > worst:
            worst = pen
            if worst >= 1.0:
                break
    return worst


def _max_vec_sim(item, selected, raw_vec_map):
    if not selected or not raw_vec_map:
        return 0.0
    vx = raw_vec_map.get(item["chunk_id"])
    if vx is None:
        return 0.0
    best_sim = 0.0
    for y in selected:
        vy = raw_vec_map.get(y["chunk_id"])
        if vy is not None and vx.shape == vy.shape:
            val = float(np.dot(vx, vy))
            if math.isfinite(val) and val > best_sim:
                best_sim = min(1.0, val)
    return best_sim


def _build_query_aspects(query, items):
    if not query or not items:
        return {}, {}
    raw_terms = {}
    for w in re.findall(r"[\u3400-\u9fff]{2,}", query):
        for i in range(len(w) - 1):
            bg = w[i:i + 2]
            if bg not in FILLER:
                raw_terms[bg] = max(raw_terms.get(bg, 0.0), 1.0)
    for w in TOKEN.findall(query):
        lw = w.lower()
        if len(lw) > 1 and lw not in EN_STOP and lw not in STOP:
            raw_terms[lw] = max(raw_terms.get(lw, 0.0), 1.0)
    for m in QUOTED.finditer(query):
        qspan = m[1].strip().lower()
        if len(qspan) >= 2:
            raw_terms[qspan] = max(raw_terms.get(qspan, 0.0), 1.5)
    for lit in literals(query):
        norm_lit = core_text.normalize(lit).replace("\\", "/")
        if len(norm_lit) >= 2:
            raw_terms[norm_lit] = max(raw_terms.get(norm_lit, 0.0), 1.5)
    if not raw_terms:
        return {}, {}
    hays = {
        x["chunk_id"]: ((x.get("heading_full") or x.get("subject") or "") + "\n" + (x.get("text") or "")).lower().replace("\\", "/")
        for x in items
    }
    n_docs = len(items)
    weights = {}
    cov_map = {cid: set() for cid in hays}
    for term, boost in raw_terms.items():
        df = 0
        for cid, hay in hays.items():
            if term in hay:
                cov_map[cid].add(term)
                df += 1
        idf = math.log((n_docs + 1.0) / (df + 1.0)) + 0.5
        weights[term] = boost * idf
    total_w = sum(weights.values())
    if total_w > 0:
        weights = {t: w / total_w for t, w in weights.items()}
    return weights, cov_map


def _aspect_gain(item, covered, cov_map, q_weights):
    if not q_weights:
        return 0.0
    terms = cov_map.get(item["chunk_id"])
    if not terms:
        return 0.0
    return sum(q_weights[t] for t in terms if t not in covered)


def _text_bigrams(text):
    norm = core_text.normalize(text or "")
    grams = set()
    for run in re.findall(r"[\u3400-\u9fff]{2,}", norm):
        for i in range(len(run) - 1):
            grams.add(run[i:i + 2])
    words = re.findall(r"[a-z0-9]+", norm)
    if len(words) >= 2:
        for i in range(len(words) - 1):
            grams.add(words[i] + " " + words[i + 1])
    elif words:
        grams.add(words[0])
    return grams


def bigram_jaccard(a, b):
    ga = _text_bigrams(a["text"] if isinstance(a, dict) else a)
    gb = _text_bigrams(b["text"] if isinstance(b, dict) else b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def literals(query):
    quotes=list(QUOTED.finditer(query))
    for match in quotes:
        if len(match[1].strip()) >= 2:
            yield match[1].strip()
    query=QUOTED.sub(" ",query)
    for token in TOKEN.findall(query):
        if len(token) >= 2 and any(c.isalnum() for c in token) and token.lower() not in STOP and re.search(
                r"[\d_./:\\-]|[a-z][A-Z]|[A-Z]{2}", token):
            yield token


def literal_hit(query, text):
    body = core_text.normalize(re.sub(r"[①-⑳]", " ", text)).replace("\\", "/")
    for term in literals(query):
        s = core_text.normalize(term).replace("\\", "/")
        if s.isascii():
            if re.search(r"(?<![a-z0-9_.-])"+re.escape(s)+r"(?![a-z0-9_-]|\.[a-z0-9])", body):
                return True
        elif re.search((r"(?<![a-z0-9_])" if re.match("[a-z0-9_]", s) else "")
                       + re.escape(s) + (r"(?![a-z0-9_])" if re.search("[a-z0-9_]$", s) else ""), body):
            return True
    return False


def lexical_scores(conn, query, aliases):
    direct = search_clean_fts(conn, query, precise=True)
    if aliases:
        extra = search_clean_fts(conn, " ".join(aliases), 40, precise=True)
        for cid, score in extra.items():
            direct[cid] = direct.get(cid, 0) + .12 * score
    return dict(sorted(direct.items(), key=lambda p: (-p[1], p[0]))[:90])


def successors(conn, ids, query):
    """Only outgoing edges of original seeds. Match obsolete identifiers even after retirement."""
    marks = ",".join("?" for _ in ids) or "NULL"
    pairs = conn.execute(f"""SELECT src_id,dst_id FROM edges WHERE type='supersedes'
        AND src_id IN ({marks})
        UNION SELECT a.id,b.id FROM supersession_links s
        JOIN chunks a ON a.mem_id=s.old_mem_id JOIN chunks b ON b.mem_id=s.new_mem_id
        WHERE a.id IN ({marks}) LIMIT 128""", (*ids, *ids)).fetchall()
    found = {}
    for old, new in pairs:
        found.setdefault(new, set()).add(old)
    for key, cid in conn.execute("""SELECT old_identifier,c.id FROM supersession_links s
            JOIN chunks c ON c.mem_id=s.new_mem_id WHERE length(old_identifier) BETWEEN 2 AND 128
            AND instr(lower(?),lower(old_identifier))>0 AND c.status='live' LIMIT 32""", (query,)):
        if core_text.literal_pattern(core_text.normalize(key)).search(core_text.normalize(query)):
            found.setdefault(cid, set())
    return found


def shell(text):
    return len(text.strip()) <= 40 and text.rstrip().endswith(("：", ":"))


def fragment_pair(left, right):
    """Only join a broken line, a continued enumeration, or a dependent clause."""
    end = left.rstrip()
    if shell(end) or end.endswith((",", "，", "、", "-", ":")):
        return True
    if end.endswith((";", "；")) and re.search(r"[①-⑳]",end) and re.search(r"[①-⑳]",right):
        return True
    if end.endswith(";") and end.count("```") % 2:
        # Continuation of a fenced listing broken at a statement boundary.
        return right.endswith(";") and bool(set(TOKEN.findall(right)) & set(TOKEN.findall(end)))
    return not end.endswith(("。","！","？",".","!","?")) and bool(
        re.search(r"(?:^|[ \n])[*_]*(?:但|而且|却|所以|否则|不过|因此)",right[:40]))


def dense_span(raw, cue, limit, corpus=None):
    """Sweep the legal start intervals of each hit. Count each term once."""
    text = re.sub(r"[①-⑳]", " ", raw).lower().replace("\\", "/")
    terms = {w[i:i+2]:1 for w in re.findall(r"[\u3400-\u9fff]{2,}",cue)
             for i in range(len(w)-1) if w[i:i+2] not in FILLER}
    terms.update({w.lower():1 for w in TOKEN.findall(cue) if len(w)>1 and w.lower() not in EN_STOP})
    terms.update({core_text.normalize(w).replace("\\","/"):4 for w in literals(cue)})
    if corpus:
        # Repeated query concepts and rare matches are more discriminative
        # than header boilerplate repeated throughout a document.
        for term in terms:
            df = sum(term in doc for doc in corpus)
            terms[term] *= (1 + int(cue.lower().count(term)>1)) / (1 + df)
        for m in QUOTED.finditer(cue):
            terms[m[1].lower()] = 4
    # A repeated generic word must not displace a quoted entity or identifier.
    anchors = {s.lower().replace("\\","/") for s in literals(cue)}
    terms.update({term:sum(terms.values())+1 for term in anchors if len(term)<=limit})
    events = {}
    last = len(raw)-limit
    for term, weight_ in terms.items():
        pattern = re.escape(term)
        if term.isascii():
            pattern = r"(?<![a-z0-9_.-])"+pattern+r"(?![a-z0-9_-]|\.[a-z0-9])"
        for match in re.finditer(pattern,text):
            lo, hi = max(0,match.end()-limit), min(last,match.start())
            if lo<=hi:
                for pos, delta in ((lo,1),(hi+1,-1)):
                    events.setdefault(pos,[]).append((term,delta,weight_,match.start()+match.end()))
    if not events:
        return None
    counts = {}
    score = mass = moment = 0
    best = None
    points = sorted(events)
    for i, start in enumerate(points[:-1]):
        for key, delta, value, center in events[start]:
            old = counts.get(key,0)
            counts[key] = old+delta
            score += value*(bool(old+delta)-bool(old))
            mass += delta*value
            moment += delta*value*center
        if mass:
            target = (moment/mass-limit)/2
            pos = min(points[i+1]-1,max(start,round(target)))
            best = max(best or (), (score,mass,-abs(pos-target),-pos))
    return -best[-1] if best else None


def passage(raw, cue, corpus, limit):
    """Extract verbatim clauses, with independent weight for rare query terms.

    Keep original order and mark gaps. Only the reranker sees this shorter
    view. The delivery window and all exposure checks use the source text.
    """
    if limit <= 0:
        return ""
    if len(raw)<=limit:
        return raw
    orig_limit = limit
    terms = {w[i:i+2] for w in re.findall(r"[\u3400-\u9fff]{2,}",cue)
             for i in range(len(w)-1) if w[i:i+2] not in FILLER}
    terms.update(w.lower() for w in TOKEN.findall(cue) if len(w)>1 and w.lower() not in EN_STOP)
    weights = {t:(1+int(cue.lower().count(t)>1))/(1+sum(t in doc for doc in corpus)) for t in sorted(terms)}
    weights.update({w.lower():4 for w in literals(cue)})
    weights.update({m[1].lower():4 for m in QUOTED.finditer(cue)})
    quantitative = re.search(r"多少|几|数值|比例|大小|[0-9%]",cue)
    parts = re.split(r"(?:[\r\n]+|(?<=[。；！？])\s*)",raw)
    scored = []
    for idx,part in enumerate(parts):
        part=part.strip()
        if not part:continue
        lower = part.lower()
        score = sum(w*min(3,lower.count(t)) for t,w in weights.items() if t in lower)
        if not score:continue
        if quantitative and re.search(r"\d",part):
            score *= 2
        if len(part)>limit:
            start=dense_span(part,cue,limit,corpus) or 0
            part=part[start:start+limit]
        scored.append((score,idx,part))
    selected = {}
    for score,idx,part in sorted(scored,key=lambda a:(-a[0],a[1])):
        if len(part)<=limit:
            selected[idx]=part
            limit-=len(part)+3
            # A matching clause may introduce a formula on its own line.
            # Prefer the actual value to unrelated surrounding prose.
            if quantitative and idx+1<len(parts) and idx+1 not in selected:
                value=parts[idx+1].strip()
                if len(value)<=limit and re.search(r"\b\w+\s*=\s*[-+]?\d",value):
                    selected[idx+1]=value
                    limit-=len(value)+3
    centers = [idx for _,idx,_ in scored if idx in selected]
    step = 1
    while limit >= 36 and centers:
        before = limit
        for idx in centers:
            for near in (idx+step,idx-step):
                if limit >= 36 and 0<=near<len(parts) and near not in selected and len(parts[near])<=limit:
                    selected[near]=parts[near]
                    limit-=len(parts[near])+3
        if limit == before:
            break
        step += 1
    out = " … ".join(selected[i] for i in sorted(selected)) if selected else raw[:orig_limit]
    anchors = list(dict.fromkeys(t.lower() for t in literals(cue)
                                 if len(t)<=orig_limit and t.lower() in raw.lower()))
    if not anchors or all(t in out.lower() for t in anchors):
        return out

    pos = dense_span(raw,cue,orig_limit,corpus)
    best = raw[pos:pos+orig_limit] if pos is not None else out
    if all(t in best.lower() for t in anchors):
        return best
    # Distant entities can share a reranker input as verbatim spans.
    room = orig_limit - 3*(len(anchors)-1)
    if room < sum(map(len,anchors)):
        return best
    extra = (room-sum(map(len,anchors)))//len(anchors)
    spans = []
    for term in anchors:
        offset = raw.lower().index(term)
        start = max(0,min(offset-extra//3,len(raw)-len(term)-extra))
        spans.append((start,start+len(term)+extra))
    merged = []
    for lo,hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0],max(hi,merged[-1][1]))
        else:
            merged.append((lo,hi))
    return " … ".join(raw[lo:hi] for lo,hi in merged)


def focus(item, cue, patterns, limit, corpus=None):
    raw = item["text"]
    start = dense_span(raw,cue,limit,corpus) if len(raw)>limit else None
    if start is not None:
        text = raw[start:start+limit]
        window = dict(start=start, end=start+limit, offset_unit="codepoint", excerpt=True)
    else:
        text, window = core_text.focus_window(raw, patterns, limit=limit)
    if item.get("window",{}).get("excerpt"):
        window["excerpt"] = True
    for label in dict.fromkeys(re.findall(r"\[(?:假设|引用)\]", raw, re.I)):
        if label not in text:
            text = label+" "+text
    item.update(text=text, window=window, tokens=core_text.est_tokens(len(text)))


def conflicts(a, b, links):
    if a is b or a.get("kind") == b.get("kind"):
        return False
    if a["chunk_id"] in links.get(b["chunk_id"], ()) or b["chunk_id"] in links.get(a["chunk_id"], ()):
        return True
    subject = (a.get("subject") or "").strip().casefold()
    return bool(subject and subject == (b.get("subject") or "").strip().casefold()
                and a.get("zone") == b.get("zone"))


def conflict_order(ordered, links):
    """Reassign only the positions of competing answers, retaining other priorities."""
    rows = list(ordered)
    for correction in ordered:
        if correction.get("kind") != "correction":
            continue
        indices = [i for i, x in enumerate(rows) if x is correction or conflicts(correction, x, links)]
        ranked = sorted((rows[i] for i in indices), key=lambda x: (-x["final"], x is not correction))
        for i, x in zip(indices, ranked):
            rows[i] = x
    return rows


def fuse(item, w=.80):
    rr = item["rr"]
    bonus = .05 if item.get("conflicting_correction") and rr >= .35 else 0
    raw = (w*rr + (1-w)*item["base"] + bonus) * (.88 + .12*item["strength"])
    item["raw_final"] = raw * (.75 if item.get("superseded") else 1.)
    item["final"] = item["raw_final"]


def choose(candidates, successors, limit, preferred, *, query="", raw_vec_map=None):
    rows = {x["chunk_id"]: x for x in candidates if not shell(x["text"])}
    if not rows or limit <= 0:
        return []
    for key in ("vec_rank", "fts_rank"):
        route = sorted((x for x in rows.values() if x.get(key)), key=lambda x: x[key])
        for i, x in enumerate(route, 1):
            x[key] = i
    replaced = {old for new, prior in successors.items() if new in rows for old in prior}
    for cid, x in rows.items():
        x["base"] = 13 * sum(w / (12 + x[k]) for w, k in ((.65, "vec_rank"), (.35, "fts_rank")) if x.get(k))
        x["superseded"] = cid in replaced
        x["final"] = x["base"]
    ranked = sorted(rows.values(), key=lambda x: (-x["base"], x["chunk_id"]))
    reserved = [x for x in ranked if min(x.get("vec_rank") or 99, x.get("fts_rank") or 99) <= 3]
    linked = [rows[k] for k in successors if k in rows]
    special = [rows[preferred]] if preferred in rows else []
    selected = list({x["chunk_id"]: x for x in reserved + special + linked}.values())[:limit]
    selected_ids = {x["chunk_id"] for x in selected}
    rem = [x for x in ranked if x["chunk_id"] not in selected_ids]
    if len(selected) < limit and rem:
        q_weights, cov_map = _build_query_aspects(query, ranked)
        sess_cache = {id(x): _session_key(x) for x in selected}
        sess_cache.update({id(x): _session_key(x) for x in rem})
        covered = set()
        for x in selected:
            covered.update(cov_map.get(x["chunk_id"], ()))
        while len(selected) < limit and rem:
            best_idx = 0
            best_key = None
            for idx, x in enumerate(rem):
                eff_alpha = 0.0 if x.get("superseded") else 0.18
                gain = _aspect_gain(x, covered, cov_map, q_weights) if eff_alpha else 0.0
                red = _max_vec_sim(x, selected, raw_vec_map)
                sess = _session_penalty(x, selected, sess_cache)
                delta = x["base"] + eff_alpha * gain - 0.12 * red - 0.06 * sess
                key = (-delta, -x["base"], x["chunk_id"])
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx
            chosen = rem.pop(best_idx)
            selected.append(chosen)
            covered.update(cov_map.get(chosen["chunk_id"], ()))
    return sorted(selected, key=lambda x: (-x["base"], x["chunk_id"]))


def rerank(candidates, *, query, cue, purpose, patterns, level, reranker, model,
           deadline, gate, successors, preferred, terms, top_k, budget, stitch, count_gray,
           cache_key=None, prewarm=None, raw_vec_map=None):
    from .retrieval import degraded_admit
    size, width = (16, 448) if purpose == "active" else ((8, 320) if level == "L1" else (10, 384))
    pool = choose(candidates, successors, size, preferred, query=query, raw_vec_map=raw_vec_map)
    observe = audit.get()
    if observe:
        observe("full", pool)
    full_texts = {}
    for x in pool:
        stitch(x)
        full_texts[x["chunk_id"]] = x.get("_raw_text") or x["text"]
        # Preserve the entire short block for rendering. Token budget is applied after grading.
        focus(x, cue, patterns, 900)
    if observe:
        observe("focus", pool)
    meta = dict(rerank_model_used=None, rerank_fallback=None, rerank_ms=0., rerank_prep_ms=0., level=level)
    rr_temp = 2.5
    if reranker and model and pool and deadline - time.monotonic() > .08:
        prep_start = time.monotonic()
        try:
            docs, views, centers = [], [], []
            def cost(t):
                return .32 * len(t) + .52 * len(re.findall(r"[^\x00-\x7f]", t))
            template = 75 + cost(cue)
            corpus = [x["text"].lower() for x in pool]
            for x in pool:
                view = dict(x)
                heading = x["heading_full"] or x["subject"] or ""
                leaf = heading.rsplit(" > ", 1)[-1].strip()
                if leaf and (x["text"].startswith((leaf + " ", leaf + "\n")) or
                             re.sub(r"[\s*_\x60]", "", leaf) in re.sub(r"[\s*_\x60]", "", x["text"])):
                    heading = heading.rpartition(" > ")[0]
                title = core_text.demark_heading(re.sub(r"[（(]\d{4}-\d\d-\d\d[^)）]*[)）]", "", heading))
                title = title[:24] + " … " + title[-21:] if len(title) > 48 else title
                # Reserve template, cue and heading tokens. The tokenizer in
                # the service supplies the final limit for atypical scripts.
                free = width - template - cost(title)
                if purpose == "auto":
                    # A single verbose passage sets the padded length of the
                    # whole batch. Score the densest local evidence separately
                    # from the larger window delivered to the caller.
                    free = min(free, (144 if x["base"] >= .64 else 72) - cost(title))
                ratio = cost(x["text"]) / max(1, len(x["text"]))
                room = max(0, min(int(free / max(.4, ratio)), int(1.85 * width)))
                view["text"] = passage(x["text"], cue, corpus, room)
                if leaf and leaf not in view["text"] and leaf not in title and leaf in x["text"]:
                    title = (title + " " + leaf[:32]).strip()
                # Preserve topic labels from the retrieved section. Only use
                # terms actually present in the section or its own title.
                doc = (title + "\n" + view["text"]).lower()
                matched = set()
                for phrase in re.findall(r"[\u3400-\u9fff]{2,}|[a-z0-9_./:\\-]+(?: [a-z0-9_./:\\-]+)*", cue.lower()):
                    if phrase.isascii():
                        if phrase in doc and phrase not in EN_STOP and len(phrase) > 1:
                            matched.add(phrase)
                        continue
                    for off in range(len(phrase) - 1):
                        term = phrase[off:off + 2]
                        if term not in doc or term in FILLER:
                            continue
                        while off + len(term) < len(phrase) and phrase[off:off + len(term) + 1] in doc:
                            term = phrase[off:off + len(term) + 1]
                        matched.add(term)
                keywords = []
                for t in sorted(matched, key=lambda t: (-len(t), cue.lower().find(t), t)):
                    if len(keywords) < 4 and not any(t.lower() in other.lower() for other in keywords):
                        keywords.append(t)
                if keywords:
                    title = ("关键词：" + "、".join(keywords) + "\n" + title).strip()
                if x["source"].endswith(".md"):
                    source = x["source"].rsplit("/", 1)[-1][:-3]
                    if source and source not in title + view["text"]:
                        title = ("[" + source[:32] + "] " + title).strip()
                while room > 0 and cost(view["text"]) > free:
                    room = max(0, min(room - 1, int(room * free / cost(view["text"]))))
                    view["text"] = passage(x["text"], cue, corpus, room)
                while title and cost(title + "\n" + view["text"]) > width - template:
                    title = title[:-1]
                views.append(view)
                docs.append((title + "\n" if title else "") + view["text"])
                radius = min(50, len(view["text"]) // 2)
                point = dense_span(view["text"], cue, 2 * radius) if radius and len(view["text"]) > 2 * radius else None
                centers.append(0 if point is None else max(0, len(docs[-1]) - len(view["text"])) + point + radius)
            from .retrieval import SupervisedReranker, score_documents
            instruct_mode = "strict_attr" if purpose == "auto" else "clue"
            opts = {"instruct_mode": instruct_mode}
            if isinstance(reranker, SupervisedReranker):
                opts["centers"] = centers
            score_start = time.monotonic()
            meta["rerank_prep_ms"] = round((score_start - prep_start) * 1000, 2)
            try:
                result = score_documents(reranker, cue, docs, cache_key=cache_key, prewarm=prewarm,
                                         metadata=meta, model=model, max_length=width, deadline=deadline - .02, **opts)
            finally:
                meta["rerank_ms"] = round((time.monotonic() - score_start) * 1000, 2)
            if observe:
                for view, doc, (lo, hi) in zip(views, docs, result.get("document_spans", [])):
                    body_start = len(doc) - len(view["text"])
                    view["text"] = doc[max(body_start, lo):hi]
                observe("rr_window", views)
            if len(result["scores"]) != len(pool) or not all(0 <= s <= 1 for s in result["scores"]):
                raise core_text.BackendUnavailable("invalid_scores")
            raw_temp = result.get("temp")
            if isinstance(raw_temp, (int, float)) and math.isfinite(raw_temp) and raw_temp > 0:
                rr_temp = float(raw_temp)
            raw_margins = result.get("margins")
            has_margins = (
                isinstance(raw_margins, list)
                and len(raw_margins) == len(pool)
                and all(isinstance(m, (int, float)) and math.isfinite(m) for m in raw_margins)
            )
            for idx, (x, rr) in enumerate(zip(pool, result["scores"])):
                x["rr"] = rr
                x["rr_margin"] = float(raw_margins[idx]) if has_margins else _score_to_margin(rr, rr_temp)
                x["conflicting_correction"] = x["kind"] == "correction" and any(conflicts(x, y, successors) for y in pool)
                fuse(x, weight.get())
            meta["rerank_model_used"] = result["model_used"]
        except TimeoutError:
            meta["rerank_fallback"] = "rerank_timeout"
        except core_text.BackendUnavailable as exc:
            meta["rerank_fallback"] = str(exc) or "rerank_unavailable"
    eligible = [x for x in pool if x["text"] and gate(x)]
    q_actors = queried_actors(query)
    for x in eligible:
        cand_actor = x.get("_actor") if "_actor" in x else x.get("actor")
        am = classify_actor(q_actors, cand_actor, full_texts.get(x["chunk_id"], x["text"]))
        x["actor_match"] = am
        x["actor_mismatch"] = am in HARD_ACTOR_CONFLICTS
    if q_actors:
        if purpose == "auto":
            eligible = [x for x in eligible if not x["actor_mismatch"]]
        elif purpose == "active":
            has_match_peer = any(x["actor_match"] in ("match_speaker", "match_3p_mention") for x in eligible)
            if has_match_peer:
                for x in eligible:
                    if x["actor_match"] == "conflict_self_report":
                        cand_actor = x.get("_actor") if "_actor" in x else x.get("actor")
                        if not _has_raw_actor_mention(q_actors, cand_actor, full_texts.get(x["chunk_id"], x["text"])):
                            x["final"] *= 0.70
    best = 0.0
    if meta["rerank_model_used"]:
        best = max((x["rr"] for x in eligible), default=0.0)
        best_margin = max((x["rr_margin"] for x in eligible if x.get("rr_margin") is not None), default=None)
        for x in eligible:
            other_margins = [o["rr_margin"] for o in eligible if o["source"] != x["source"] and o.get("rr_margin") is not None]
            best_other_margin = max(other_margins) if other_margins else None
            x_margin = x.get("rr_margin")
            margin_over_other = (
                x_margin - best_other_margin
                if x_margin is not None and best_other_margin is not None
                else None
            )
            x["rr_evidence"] = dict(
                best=best,
                pool_size=len(eligible),
                best_other_source=max((o["rr"] for o in eligible if o["source"] != x["source"]), default=0),
                has_pending_correction=any(
                    o["kind"] == "correction" and o["rr"] >= .50 and conflicts(x, o, successors) for o in eligible
                ),
                margin=x_margin,
                best_margin=best_margin,
                best_other_margin=best_other_margin,
                margin_over_other_source=margin_over_other,
                temp=rr_temp,
            )
        if observe:
            observe("ranked", sorted(eligible, key=lambda x: -x["final"]))
        if count_gray:
            meta["gray_count"] = sum(.18 <= x["rr"] < .25 for x in eligible)
        ordinary = best >= (.20 if purpose == "active" else .25)
        keep = [x for x in eligible if ordinary and x["rr"] >= .20]
        verified = [x for x in eligible if x["rr"] >= .13 and (x.get("fts_rank") or 99) <= 3
                    and literal_hit(query, x["text"])]
        if verified:
            x = max(verified, key=lambda x: x["final"])
            x["literal_track"] = True
            if x not in keep:
                keep.append(x)
        if purpose == "active":
            distinct_sigs = {_source_day_sig(x) for x in keep if (x.get("rr") or 0.0) >= 0.45}
            has_multi_signal = bool(MULTI_CUE_RE.search(query)) or len(distinct_sigs) >= 4
            target_k = min(5, top_k) if (has_multi_signal and best >= 0.40) else min(3, top_k)
        else:
            target_k = min(3, top_k)
    else:
        level = meta["level"] = "L3" if level == "L3" else "L2"
        for x in eligible:
            x["rr"] = None
            x["rr_margin"] = None
        top = {x["chunk_id"] for x in eligible if (x.get("vec_rank") or 99) <= 10}
        keep = [x for x in eligible if literal_hit(query, x["text"]) or
                level == "L2" and degraded_admit(x, query, level, top, terms, strict=True)]
        target_k = min(top_k, 2)
    # Avoid letting a recent, similarly worded record displace an exact identifier.
    # Only break close ties within already authorized, reranked survivors.
    identifiers = {t.lower() for t in literals(query) if len(t) >= 4 and re.search("[a-z]", t, re.I)
                   and re.search("[0-9]", t)}

    def exact_subject(x):
        return (identifiers and x.get("fts_rank") == 1 and not x.get("superseded")
                and x.get("retention_tier") == "L_long" and x.get("rr") is not None
                and x["rr"] >= max(.35, best - .12)
                and identifiers <= set(TOKEN.findall(x["subject"].lower()))
                and identifiers <= set(TOKEN.findall(x["text"].lower())))

    def _fit_budget(item, current_used):
        if budget and current_used + item["tokens"] > budget:
            room = int((budget - current_used) / .67)
            if room < 64:
                return False
            has_window = "window" in item
            prev = (item["text"], item.get("window"), item["tokens"])
            focus(item, cue, patterns, room)
            if not item["text"] or ((item.get("literal_track") or level == "L3") and not literal_hit(query, item["text"])):
                item["text"], prev_window, item["tokens"] = prev
                if has_window:
                    item["window"] = prev_window
                else:
                    item.pop("window", None)
                return False
        return True

    ordered = conflict_order(
        sorted(keep, key=lambda x: (x["chunk_id"] != preferred, not exact_subject(x), -x["final"], x["chunk_id"])),
        successors,
    )
    picked, used = [], 0
    picked_ids, skipped_ids, picked_sigs = set(), set(), set()
    if target_k <= 0 or not ordered:
        return picked, meta

    # Slot 1: strictly emit the first budget-fitting item of ordered (0.0pp Single-Hop R@1 regression).
    for x in ordered:
        if _fit_budget(x, used):
            used += x["tokens"]
            picked.append(x)
            picked_ids.add(x["chunk_id"])
            picked_sigs.add(_source_day_sig(x))
            break
        skipped_ids.add(x["chunk_id"])

    # Slots 2..target_k: submodular aspect coverage + Float32 cosine MMR.
    remaining = [x for x in ordered if x["chunk_id"] not in picked_ids and x["chunk_id"] not in skipped_ids]
    if picked and len(picked) < target_k and remaining:
        q_weights, cov_map = _build_query_aspects(query, keep)
        sess_cache = {id(x): _session_key(x) for x in picked}
        sess_cache.update({id(x): _session_key(x) for x in remaining})
        covered = set()
        for x in picked:
            covered.update(cov_map.get(x["chunk_id"], ()))
        rr_floor = max(0.20, best - (0.28 if purpose == "auto" else 0.35))
        slot45_rr_min = max(0.45, 0.55 * best)
        while len(picked) < target_k and remaining:
            if len(picked) >= 3:
                slot_cands = [
                    x for x in remaining
                    if (x.get("rr") or 0.0) >= slot45_rr_min
                    and _source_day_sig(x) not in picked_sigs
                    and all(bigram_jaccard(x, y) < 0.55 for y in picked)
                ]
            else:
                slot_cands = remaining
            if not slot_cands:
                break
            best_cand = None
            best_key = None
            for x in slot_cands:
                rr_val = x.get("rr")
                below_floor = rr_val is not None and rr_val < rr_floor
                eff_alpha = 0.0 if (x.get("superseded") or below_floor) else 0.14
                gain = _aspect_gain(x, covered, cov_map, q_weights) if eff_alpha else 0.0
                red = _max_vec_sim(x, picked, raw_vec_map)
                sess = _session_penalty(x, picked, sess_cache)
                delta = x["final"] + eff_alpha * gain - 0.16 * red - 0.08 * sess
                key = (-delta, x["chunk_id"] != preferred, not exact_subject(x), -x["final"], x["chunk_id"])
                if best_key is None or key < best_key:
                    best_key = key
                    best_cand = x
            remaining.remove(best_cand)
            if not _fit_budget(best_cand, used):
                continue
            used += best_cand["tokens"]
            sess_cache[id(best_cand)] = _session_key(best_cand)
            picked.append(best_cand)
            picked_ids.add(best_cand["chunk_id"])
            picked_sigs.add(_source_day_sig(best_cand))
            covered.update(cov_map.get(best_cand["chunk_id"], ()))

    # Ensure a conflicting eligible correction in keep that beats a picked item is never suppressed by MMR.
    if picked:
        unpicked_corrs = sorted(
            (x for x in keep if x.get("kind") == "correction" and x["chunk_id"] not in picked_ids),
            key=lambda x: (-x["final"], x["chunk_id"]),
        )
        for corr in unpicked_corrs:
            victims = [
                (i, p) for i, p in enumerate(picked)
                if conflicts(corr, p, successors) and corr["final"] >= p["final"]
            ]
            if not victims:
                continue
            idx, victim = min(victims, key=lambda pair: (pair[1]["final"], -pair[0]))
            trial_used = used - victim["tokens"]
            if _fit_budget(corr, trial_used):
                picked_ids.discard(victim["chunk_id"])
                picked[idx] = corr
                picked_ids.add(corr["chunk_id"])
                used = trial_used + corr["tokens"]
        picked = conflict_order(picked, successors)

    return picked, meta

