"""Evidence visibility, actor labels and admission rules for sandbox retrieval."""
import math
import re
import unicodedata
from decimal import Decimal, InvalidOperation

from quantities import quantities as extract_quantities

from . import database_core
from ._contracts import markers_py
from .c1_query import _EN_ACTOR_STOP, _ZH_ACTOR_STOP
from .core import security
from .policy import excluded, private_text

_NON_ACTOR_LABELS = frozenset({
    "note", "notes", "tip", "tips", "warning", "error", "info", "todo", "fixme", "bug",
    "source", "subject", "topic", "title", "summary", "result", "status", "reason",
    "rule", "rules", "fact", "memory", "context", "query", "document", "instruct",
    "question", "answer", "example", "step", "hint", "action", "update", "photo",
    "image", "file", "path", "link", "url", "http", "https", "command", "config",
    "input", "output", "project", "system", "user", "assistant", "admin", "bot",
    "mode", "zone", "kind", "tier", "privacy", "normal", "private", "work", "daily",
    "global", "local", "default", "hot", "cold", "auto", "manual", "seed", "none",
    "editor", "build", "legacy", "ci", "check", "workspace", "python", "redis", "sqlite",
    "postgres", "postgresql", "docker", "linux", "windows", "macos",
    "important", "remember", "preferred", "favorite", "meeting", "weekly", "overview",
    "decision", "decisions", "nginx", "frontend", "backend", "database", "architecture",
    "deployment", "security", "performance",
    "注意", "备注", "提示", "规则", "偏好", "事实", "纠正", "边界", "摘要", "总结",
    "问题", "回答", "项目", "系统", "用户", "助手", "状态", "记录", "日志", "日程",
    "提醒", "待办", "关键词", "来源", "标题", "正文", "时间", "地点", "背景", "原因",
    "结论", "结果", "建议", "计划", "目标", "测试", "配置", "环境", "文档", "参考",
})
_FORBIDDEN_SPEAKER_VALUES = frozenset({"private", "normal", "work", "daily", "global"})
_WRITE_ACTOR_MAP = {
    "user": "user",
    "agent_auto": "auto",
    "hot_sync": "hot",
    "seed": "seed",
}
_BODY_ACTOR_EN = re.compile(
    r"^(?:\[[^\]]{1,24}\]\s*)?(?:\([^)]{1,48}\)\s*)?"
    r"([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\s*:\s+\S"
)
_BODY_ACTOR_ZH = re.compile(
    r"^(?:\[[^\]]{1,24}\]\s*)?(?:\([^)]{1,48}\)\s*)?"
    r"((?:小|老|阿)[\u4e00-\u9fff]{1,2})\s*[：:]\s*\S"
)
_HEAD_ACTOR_EN = re.compile(
    rf"^([A-Z][a-z]{{1,20}}(?:\s+[A-Z][a-z]{{1,20}})?)\s*(?:\([^)]*(?:\d{{4}}|am|pm)[^)]*\)|{markers_py.TURN_TAG.pattern})"
)
_ASCII_VER_RE = re.compile(r"(?<!\d)\d+(?:\.\d+){2,}(?!\d)")
_ASCII_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_ASCII_TRAILING_ZERO_VER_RE = re.compile(r"(?<!\d)\d+\.\d*0(?!\d)")


def evidence_allowed(item, *, query="", active_lookup=False, allow_private=False,
                     suppress_work=False, mode="isolated", zone="daily", explicit=False,
                     fallback=False, pool=False, **_extra):
    if item.get("privacy") == "private" and not allow_private:
        return False
    if suppress_work and item.get("zone") == "work":
        return False
    return True


CHUNK_SELECT = """
SELECT COALESCE(m.kind,c.kind) AS kind, c.*, m.kind AS mem_kind, m.zone AS mem_zone, m.subject AS mem_subject, m.importance, m.use_count,
       m.observed_at AS mem_observed_at, m.created_at AS mem_created_at,
       CASE WHEN json_valid(m.meta) THEN json_extract(m.meta, '$.actor') END AS mem_actor,
       d.half_life_days, d.last_reinforced_at, d.expires_at, m.source_kind AS memory_source_kind,
       CASE WHEN m.privacy='private' THEN 'private' ELSE c.privacy END AS effective_privacy
FROM chunks c
LEFT JOIN memories m ON m.id=c.mem_id
LEFT JOIN memory_dynamics d ON d.mem_id=c.mem_id
WHERE c.id IN ({ph}) AND c.source NOT LIKE 'skills/%' AND c.status='live'
  AND (c.mem_id IS NULL OR m.status='live')
  AND COALESCE(d.quarantine_state,'none')='none'
"""
POOL_LIMIT = 10
EARLY_TIERS = {"T0_1d", "T1_7d"}


def _parse_timestamp(value):
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            num = float(s)
            return num if math.isfinite(num) else None
        except ValueError:
            pass
        try:
            ts = float(database_core.timestamp(s))
            return ts if math.isfinite(ts) else None
        except (ValueError, TypeError, OverflowError):
            return None
    return None


def _first_timestamp(*values):
    for val in values:
        ts = _parse_timestamp(val)
        if ts is not None:
            return ts
    return None


def _valid_actor_label(value):
    if not isinstance(value, str):
        return None
    clean = value.strip()[:40]
    if not clean or security.contains_credential(clean):
        return None
    low = clean.casefold()
    first = low.split()[0]
    if (
        low in _NON_ACTOR_LABELS
        or first in _NON_ACTOR_LABELS
        or low in _EN_ACTOR_STOP
        or first in _EN_ACTOR_STOP
        or clean in _ZH_ACTOR_STOP
    ):
        return None
    return clean


def _extract_actor(row):
    mem_actor = row["mem_actor"] if "mem_actor" in row.keys() else None
    if isinstance(mem_actor, str) and mem_actor.strip():
        return mem_actor.strip()[:40]
    raw = (row["text"] or "").strip()
    m = _BODY_ACTOR_EN.match(raw)
    if m:
        found = _valid_actor_label(m.group(1))
        if found:
            return found
    m = _BODY_ACTOR_ZH.match(raw)
    if m:
        found = _valid_actor_label(m.group(1))
        if found:
            return found
    for head in (row["mem_subject"], row["heading_full"], row["heading"]):
        if not head:
            continue
        m = _HEAD_ACTOR_EN.match(str(head).strip())
        if m:
            found = _valid_actor_label(m.group(1))
            if found:
                return found
    return None


def _format_speaker(actor, write_actor, *, privacy, allow_private):
    if privacy == "private" and not allow_private:
        return None
    if isinstance(actor, str):
        label = actor.strip()[:32]
        if label and label.casefold() not in _FORBIDDEN_SPEAKER_VALUES:
            return label
    mapped = _WRITE_ACTOR_MAP.get(write_actor)
    if mapped and mapped.casefold() not in _FORBIDDEN_SPEAKER_VALUES:
        return mapped
    return None


def _infer_provenance(raw_text, write_actor, source_kind):
    text = raw_text or ""
    if re.search(r"\[假设\]", text, re.I):
        return "h"
    if re.search(r"\[引用\]", text, re.I):
        return "q"
    if write_actor == "agent_auto" or source_kind in ("auto_distill", "auto_joke", "window_distill"):
        return "i"
    return "d"


def _has_digit_conflict(query, candidate_text):
    if not query or not re.search(r"\d", query):
        return False
    q_norm = unicodedata.normalize("NFKC", query).lower()
    cand_norm = unicodedata.normalize("NFKC", candidate_text or "").lower()
    # 1. Exact multi-dot version / IP literals (e.g. 3.13.2, 10.20.30.40)
    for ver in _ASCII_VER_RE.findall(q_norm):
        if not re.search(r"(?<!\d)" + re.escape(ver) + r"(?!\d)", cand_norm):
            return True
    # 2. Trailing-zero software versions (e.g. Python 3.10 vs 3.1) when not currency/percent
    if not re.search(r"[$￥€¥%]", q_norm):
        for ver in _ASCII_TRAILING_ZERO_VER_RE.findall(q_norm):
            if not re.search(r"(?<!\d)" + re.escape(ver) + r"(?!\d)", cand_norm):
                return True
    # 3. ASCII numeric/quantity literals checked against quantities.py + ASCII numeric tokens
    cand_nums = set()
    try:
        for val, _unit in extract_quantities(cand_norm):
            cand_nums.add(abs(val))
    except (InvalidOperation, ValueError, TypeError):
        pass
    for tok in _ASCII_NUM_RE.findall(cand_norm):
        try:
            cand_nums.add(abs(Decimal(tok)))
        except InvalidOperation:
            pass
    for tok in _ASCII_NUM_RE.findall(q_norm):
        try:
            q_num = abs(Decimal(tok))
        except InvalidOperation:
            continue
        if q_num not in cand_nums:
            return True
    return False


def profile(level, purpose):
    if level in ("L2","L3"):
        return 0, 0
    if purpose == "active":
        return 16, 448
    return (8, 320) if level == "L1" else (10, 384)


def literal_hit(query, text):
    """Require a complete phrase, quoted span, path or bounded identifier."""
    text = text.casefold()
    phrases = re.findall(r'[“「"]([^”」"]{2,80})[”」"]', query)
    if phrases:
        return any(p.casefold() in text for p in phrases)
    for word in re.findall(r"[a-zA-Z0-9_./:-]{3,}|[㐀-鿿]{3,}", query.casefold()):
        if not word.isascii():
            word = re.sub(r"^(?:你还记得|还记得|记得|你知道|知道|请问|我想问)", "", word)
            word = re.sub(r"[吗呢呀啊吧]$", "", word)
            if len(word)<3:
                continue
        if word in {"还记得","你知道","我想问","为什么","怎么了","之前的","the","and","what","that","this"}:
            continue
        if word.isascii():
            if re.search(r"(?<![a-z0-9_./:-])"+re.escape(word)+r"(?![a-z0-9_./:-])", text):
                return True
        elif word in text or any(word[:i] in text and word[i:] in text for i in range(2, len(word)-1)
                                 if len(word)>=5 and word[:i]!=word[i:]):
            return True
    return False


def degraded_admit(item, query, level, top_vectors, terms, strict=False):
    if not strict and literal_hit(query, item["text"]):
        return True
    if level != "L2" or item["fts"] < .60 or item["chunk_id"] not in top_vectors:
        return False
    hits = {x.casefold() for x in terms if len(x)>=2 and x.casefold() in item["text"].casefold()
            and x.casefold() in query.casefold() and x not in {"之前","什么","怎么","记得","我们","这个","那个"}}
    return any(a not in b and b not in a and not any(a[-k:]==b[:k] or b[-k:]==a[:k]
               for k in range(1,min(len(a),len(b)))) for a in hits for b in hits)


def rerank_pool(candidates, limit=POOL_LIMIT):
    ordered = sorted(candidates, key=lambda c: (-c["base"], c["chunk_id"]))
    reserved = [c for c in ordered if c.get("conflicting_correction")][:min(limit, 2)]
    ids = {c["chunk_id"] for c in reserved}
    early = sum(c["retention_tier"] in EARLY_TIERS for c in reserved)
    pool = reserved[:]
    for item in ordered:
        if len(pool) >= limit:
            break
        if item["chunk_id"] in ids:
            continue
        if item["retention_tier"] in EARLY_TIERS:
            if early >= 2:
                continue
            early += 1
        pool.append(item)
    return sorted(pool, key=lambda c: (-c["base"], c["chunk_id"]))


def effective_privacy(row):
    r = dict(row)
    return "private" if "private" in (r.get("privacy"),r.get("mem_privacy"),r.get("effective_privacy")) else r.get("privacy")


def effective_zone(row):
    r = dict(row)
    zone = r.get("zone")
    parent = r.get("mem_zone")
    if "private" in (zone, parent):
        return "private"
    if "work" in (zone, parent):
        return "work"
    if zone == "global":
        zone = parent or zone
    if zone == "global" and effective_privacy(r) == "private" and private_text(r.get("text") or ""):
        return "private"
    return zone


def exposure_fields(row):
    r = dict(row)
    source = r.get("source")
    mid = r.get("mem_id")
    if mid is None and source and "doc_id" in r and "id" in r:
        mid = "doc:" + source
    return dict(privacy=effective_privacy(r), zone=effective_zone(r), mem_id=mid, source=source)


def same_exposure(a, b, ctx, *, continuity=False):
    fields = exposure_fields(a)
    return (all(fields.values()) and fields == exposure_fields(b)
            and not excluded(fields["source"])
            and not (ctx.get("suppress_work") and fields["zone"] == "work")
            and (fields["privacy"] != "private" or ctx.get("allow_private") is True))


def turn_exposure_fields(row):
    r = dict(row)
    source = r.get("source")
    return dict(
        privacy=effective_privacy(r),
        zone=effective_zone(r),
        source_group=markers_py.strip_turn_tail(source),
    )


def same_turn_exposure(a, b, ctx):
    fa = turn_exposure_fields(a)
    fb = turn_exposure_fields(b)
    sa = dict(a).get("source")
    sb = dict(b).get("source")
    return (
        all(fa.values())
        and fa == fb
        and not excluded(sa)
        and not excluded(sb)
        and not (ctx.get("suppress_work") and fa["zone"] == "work")
        and (fa["privacy"] != "private" or ctx.get("allow_private") is True)
    )
