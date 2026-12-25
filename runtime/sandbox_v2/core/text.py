"""Lexical contracts shared by local retrieval, hot files and ingestion."""
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import groupby, pairwise
from pathlib import Path

from recall_window import focus_window, literal_pattern, normalize, window_patterns

MAX_CHUNK_CHARS = 900
MIN_CHUNK_CHARS = 8
MAX_CONTEXTUAL_TERMS = 3
KIND_PRIOR = dict(correction=1.5, boundary=1.5, preference=1.3, howto=1.2,
                  event=1.0, fact=1.0, relation=0.9)
SOURCE_PRIOR = dict(hot=.9, manual=.8, ref=.6, doc=.5, chat=.4, archive=.3, skill=.45)
ARCHIVE_SOURCES = ()
TIME_HINT_RE = re.compile(r"(上次|上回|前一?次|之前|那次|那天|当时|前几天|前两天|昨天|前天|今天|今晚|刚才|最近|近来|上周|上个?月|去年|还记得|当时)")
DATE_RE = re.compile(r"(20\d{2})[-/年.](\d{1,2})[-/月.](\d{1,2})")
_HAN = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
_CJK_STOP = frozenset("的了是在有和与就都而及着过把被让给对从向为以其之这那你我他她它们个不没也很还再又只才但或如若所因此且却吗呢吧啊呀哦哈嗯嘛之乎者")
_LATIN_STOP = set("the a an of to in is are and or for on with as at by it this that be from not".split())
GENERIC_EXT_TOKENS = set("py md json txt js ts yml yaml skill local ref skills".split())
_GENERIC = _LATIN_STOP | GENERIC_EXT_TOKENS
_BLOCKED = _GENERIC.union("用户 助手 参数 监听 上线 下线 通道 去重 发消息 回消息 发图 发文件 自检 压缩 表情包 开服务 停服务 提示词".split())
_EXACT = set()
_LABEL = re.compile(r"^\*\*(.+?)\*\*\s*[：:]\s*")


class BackendUnavailable(Exception):
    """Local model request could not complete."""


@dataclass
class ChunkDraft:
    heading: str
    text: str
    n_chars: int = 0

    def __post_init__(self):
        self.n_chars = len(self.text)


def sha1_bytes(data):
    return hashlib.sha1(data).hexdigest()


def sha1_text(text):
    return sha1_bytes(text.encode(errors="replace"))


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def norm_ws(value):
    return re.sub(r"[ \t\u3000]+", " ", re.sub(r"\r\n?", "\n", value)).strip()


def est_tokens(n_chars):
    return max(math.ceil(.67 * n_chars), 1)


def demark_heading(heading):
    return re.sub(r"[\s*\x60#>（()）\[\]【】]+", " ", heading or "").strip()


def first_sentence(text, limit=30):
    body = _LABEL.sub("", text.strip())
    body = re.sub(r"^[#>*\s-]+", "", body)
    first = re.match(r".+?[。！？；!?;\n]", body)
    return "".join((first[0] if first else body).split())[:limit]


def clean_heading(heading, limit=24):
    title = (heading or "").strip()
    if os.getenv("MEM_NO_HEADING_CLEAN"):
        return title
    title = title.lstrip("\ufeff").strip().replace("**", "").replace("__", "")
    title = re.sub(r"\s*[（(]\s*\d+\s*/\s*\d+\s*[）)]\s*$", "", title)
    title = re.sub(r"[（(][^（()）]{0,40}?(?:20\d{2}[-/年]\d{1,2}|第\s*\d+\s*次|\d+\s*/\s*\d+)[^（()）]{0,40}[）)]", "", title)
    title = re.sub(r"\s+", " ", title).strip(" 　:：·—-")
    return title if len(title) <= limit else title[:limit].rstrip("（(，,。 ")


def classify_kind(text):
    if re.search("不许|不准|不要|不得|别|禁止|永不|绝不|严禁|never", text):
        return "boundary"
    if re.search("喜欢|更愿意|讨厌|偏好|不爱|爱看|爱听|习惯|他说|原话|理想|想要|希望|期待|最温暖|口味", text):
        return "preference"
    if (re.search(r"20\d{2}[-/年]\d{1,2}|周[一二三四五六日]|昨天|前天|今天|那晚|凌晨|月\d+日|\d{1,2}[:：]\d{2}", text)
            and re.search("发生|掉了|断了|卡|报错|骂|哭|答应|说|凌晨|那晚", text)):
        return "event"
    if re.search(r"\.local|\.dsh|[A-Za-z]:\\|/[\w.-]+/|:\d{2,5}\b|v?\d+\.\d+|python|pwsh|pip |npm ", text):
        return "fact"
    relation = re.search("=|就是|其实是", text) and re.search(r"[\u4e00-\u9fff]{2}", text)
    return "relation" if relation else "fact"


def guess_subject(text):
    body = text.strip()
    for pattern in (_LABEL, r"^([\u4e00-\u9fffA-Za-z0-9_.·（）()\s-]{2,20})[：:]", r"^#+\s*(.+)$"):
        if match := re.match(pattern, body):
            return match[1].strip()[:40]
    return first_sentence(body)


def guess_importance(text, kind):
    if kind in ("boundary", "correction") or re.search("最高优先级|铁律|死定|绝不|永不|明确要求|硬规则|禁区", text):
        return 5
    return 4 if kind == "preference" or kind == "fact" and re.search("用户|我|称呼|名字|偏好", text) else 3


def summarize_body(text, limit=120):
    body = _LABEL.sub("", text.strip())
    first = re.match(r".+?[。！？；!?;]", body)
    return (first[0] if first else body)[:limit]


def is_private_path(rel):
    name = rel.replace("\\", "/").lower()
    return "/private/" in f"/{name}" or name.endswith(".private.md")


def is_private_text(text):
    return bool(re.search(r"\[private\]|#private\b|<!--\s*private\s*-->|privacy\s*[:=]\s*private", text or "", re.I))


def source_kind_of(source):
    for prefix, kind in (("runtime/", "hot"), ("skills/", "skill")):
        if source.startswith(prefix):
            return kind
    return "archive" if source in ARCHIVE_SOURCES else "ref"


def read_mem_flags():
    decay = float(os.getenv("MEM_DOC_DECAY", "").strip() or 0)
    if not 0 <= decay <= 1:
        raise ValueError("MEM_DOC_DECAY must be between 0 and 1")
    flags = {key: os.getenv(key, "").strip().lower() in ("1", "true", "on")
             for key in ("MEM_MIXED_TITLE_BOOST", "MEM_ALIAS_BOOST", "MEM_POST_SIBLING")}
    return {"MEM_DOC_DECAY": decay if decay < 1 else 0.0, **flags}


def local_rerank_model(purpose, use_rerank=None, rerank_model=None):
    mode = os.getenv("MEM_LOCAL_RERANK", "").strip().lower()
    if mode == "off" or use_rerank is False:
        return None
    for option in (rerank_model, os.getenv("MEM_RERANK_MODEL"), mode):
        name = (option or "").strip().lower()
        if name in {"off", "0.6b", "4b"}:
            return None if name == "off" else name
    return "0.6b" if purpose in {"active", "auto"} else None


def parse_ts(ts):
    if not ts:
        return None
    try:
        moment = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.astimezone()


def recency_score(ts):
    moment = parse_ts(ts)
    age = (datetime.now().astimezone() - moment).total_seconds() / 86400 if moment else 400
    return math.exp(-max(0, age) / 45)


def salience_of_chunk(row, source_kind=None):
    try:
        uses, importance = int(row["use_count"] or 0), int(row["importance"] or 0)
        kind = row["mem_kind"] or row["kind"] or "fact"
        if row["mem_id"]:
            score = math.log(uses + 1) * (importance / 5) * KIND_PRIOR.get(kind, 1.)
            return min(2., max(.2, score))
    except (TypeError, KeyError, IndexError):
        pass
    return SOURCE_PRIOR.get(source_kind, .6)


def _script(char):
    if ("\u3400" <= char <= "\u4dbf" or "\u4e00" <= char <= "\u9fff" or
            "\uf900" <= char <= "\ufaff" or "\u3000" <= char <= "\u303f"):
        return "cjk"
    return "word" if char.isalnum() or char in "_-./:%@#+" else None


def _pairs(run):
    return (left + right for left, right in pairwise(run) if left not in _CJK_STOP or right not in _CJK_STOP)


def fts_segment(text, *, bigrams=True):
    tokens = []
    for script, group in groupby(text, _script):
        run = "".join(group)
        if script == "cjk":
            tokens.extend(char for char in run if char not in _CJK_STOP)
            if bigrams:
                tokens.extend(_pairs(run))
        elif script and (len(run) > 1 or run.isdigit()) and run.lower() not in _LATIN_STOP:
            tokens.append(run)
    return " ".join(tokens)


def query_terms(query):
    precise, singles = [], []
    for term in dict.fromkeys(fts_segment(query).split()):
        (singles if len(term) == 1 else precise).append(term)
    return precise, singles


def cjk_bigrams(text):
    pairs = [run[index:index + 2] for run in re.findall(_HAN + "+", text) for index in range(max(1, len(run) - 1))]
    words = (word.lower() for word in re.findall(r"[A-Za-z][A-Za-z0-9_.-]+", text))
    return list(dict.fromkeys(pairs + [word for word in words if word not in _LATIN_STOP]))


def _lexical(text):
    value = " ".join(normalize(text).replace("\\", "/").split())
    return re.sub(rf"(?<=[a-z0-9]) (?={_HAN})|(?<={_HAN}) (?=[a-z0-9])", "", value)


def _mixed_tokens(text):
    value = _lexical(text)
    scores = {pair: 1. for run in re.findall(_HAN + "+", value) for pair in _pairs(run)}
    for word in re.findall(r"[a-z0-9][a-z0-9_.-]*", value):
        word = word.rstrip("._-")
        if word in _GENERIC or len(word) < 2:
            continue
        scores[word] = .5 if word.isdecimal() else 1.35
        for part in re.split(r"[._-]+", word):
            if len(part) > 1 and not part.isdecimal() and part not in _GENERIC:
                scores[part] = max(.65, scores.get(part, 0))
    return scores


@lru_cache(maxsize=4)
def _aliases(path, modified, size):
    with path.open(encoding="utf-8-sig") as source:
        data = source.read(65537)
    document = json.loads(data) if len(data) < 65537 else None
    if not isinstance(document, dict):
        return {}, {}

    def permitted(value, limit):
        return 2 <= len(value) <= limit and value not in _BLOCKED and sum(map(str.isalnum, value)) >= 2

    aliases = {}
    for name, targets in document.items():
        key = _lexical(name)
        if not permitted(key, 32) or not isinstance(targets, (list, str)):
            continue
        unique = {}
        for value in ([targets] if isinstance(targets, str) else targets):
            if isinstance(value, str):
                normalized = _lexical(value)
                if normalized != key and permitted(normalized, 64):
                    unique.setdefault(normalized, value.strip())
        if unique:
            aliases.setdefault(key, list(unique.values())[:4])
    context = document.get("$contextual")
    return aliases, context if isinstance(context, dict) else {}


def _load_aliases():
    path = Path(os.getenv("DSH_MEM_ALIASES_PATH") or (Path(__file__).resolve().parents[1] / "aliases.json"))
    if not path.is_file():
        path = Path(__file__).resolve().parents[2] / "aliases.json"
    try:
        stat = path.stat()
        return _aliases(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError):
        return {}, {}


def _alias_pattern(term):
    pattern = re.escape(term)
    if re.match("[a-z0-9_]", term):
        pattern = r"(?<![a-z0-9_])(?<![a-z0-9_][.-])" + pattern
    if re.search("[a-z0-9_]$", term):
        pattern += r"(?![a-z0-9_]|[.-][a-z0-9_])"
    return re.compile(pattern)


def expand_query_with_aliases(query, *, enabled=None):
    if enabled is None:
        enabled = read_mem_flags()["MEM_ALIAS_BOOST"]
    if not enabled or not query or len(query) > 512 or len(value := _lexical(query)) > 512:
        return query, []
    aliases, _ = _load_aliases()
    bare = value.strip(" 。!?，,、;:「」『』“”\"'()【】[]")
    matches = sorted((-len(key), match.start(), key) for key in aliases if key not in _EXACT or key == bare
                     for match in _alias_pattern(key).finditer(value))
    picked = {}
    for _, start, name in matches:
        end = start + len(name)
        if name not in picked and all(end <= low or high <= start for low, high in picked.values()):
            picked[name] = (start, end)
            if len(picked) == 3:
                break
    added = {}
    for name in sorted(picked, key=picked.get):
        for target in aliases[name]:
            key = _lexical(target)
            if not _alias_pattern(key).search(value):
                added.setdefault(key, target)
    return query, list(added.values())[:8]


def contextual_pattern(term):
    value = normalize(term)
    if re.fullmatch(r"[a-z][a-z0-9]*(?:[ ._/-][a-z0-9]+)*", value):
        phrase = "[ _-]+".join(re.escape(part) for part in re.split("[ _-]+", value))
        return re.compile(rf"(?<![a-z0-9]){phrase}(?![a-z0-9])")
    return re.compile(re.escape(value))


def contextual_expansions(query):
    _, aliases = _load_aliases()
    value = normalize(query)
    plain = re.sub(r"[了过着](?=[\u3400-\u9fff\uf900-\ufaff])", "", value)
    groups = {}
    for name in sorted(aliases, key=lambda name: -len(normalize(name))):
        key, choices = normalize(name), aliases[name]
        if not 2 <= len(key) <= 32 or not isinstance(choices, list) or any(key in other for other in groups):
            continue
        if key in value or key in plain:
            terms = [normalize(item) for item in choices if isinstance(item, str) and 2 <= len(item) <= 64]
            if terms:
                groups[key] = terms
            if len(groups) == MAX_CONTEXTUAL_TERMS:
                break
    primary = [group[0] for group in groups.values()]
    rest = [term for group in groups.values() for term in group[1:]]
    return tuple(dict.fromkeys(primary + rest))[:MAX_CONTEXTUAL_TERMS]


_RULE = re.compile(r"\b(?:MUST|NEVER|DO NOT|FORBIDDEN|Pitfall|Warning)\b|禁止|必须|严禁|不可|坑", re.I)
_FIELD = re.compile(r'"[A-Za-z0-9_.-]+"\s*:|\x60[A-Za-z0-9_.-]+\x60|^[-*]\s+\*{0,2}[A-Za-z0-9_.-]+\*{0,2}\s*[:：—-]')
_PARAM = re.compile(r"(?<!\w)--[a-z][\w-]*|\b[a-z][\w-]*\s*=|[0-9]+(?:\.[0-9]+)?", re.I)


def _anchors(body, query):
    terms = [(literal_pattern(key), score) for key, score in _mixed_tokens(query).items()]
    found = []
    for position, part in enumerate(re.split(r"[\r\n]+|(?<=[。！？；])", body)):
        line = part.strip()
        field = _FIELD.search(line)
        code = None if field else re.search(r"\x60[^\x60\n]+\x60", line)
        tests = [(8, field), (6, _RULE.search(line)), (4, code), (2, _PARAM.search(line))]
        normalized = normalize(line)
        tests.extend((weight, pattern.search(normalized)) for pattern, weight in terms)
        hits = [(weight, match.start()) for weight, match in tests if match]
        if hits:
            found.append((-sum(score for score, _ in hits), position, line, max(hits)[1]))
    return sorted(sorted(found)[:2], key=lambda hit: hit[1])


def rerank_document(candidate, query, *, limit=420):
    source = candidate["source"]
    title = candidate.get("heading_full") or candidate.get("heading") or ""
    tag = {"hot": "HOT_RULE", "skill": "SKILL"}.get(source_kind_of(source), "MEM")
    if candidate.get("kind") == "correction":
        tag = "CORRECTION"
    prefix = f"[{tag}] Source: {source[-70:]} > {title[-60:]}\n"
    body = re.sub(r"<!--.*?-->", "", candidate["text"].replace("\r\n", "\n"), flags=re.S)
    body = re.sub(r"^[ \t]*\|[ \t:|\-]+\|[ \t]*(?:\n|$)", "", body, flags=re.M)
    body = re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", body).strip()
    space = limit - len(prefix)
    if len(body) <= space:
        return prefix + body
    start = body[:min(space, 160)].rstrip()
    anchors = _anchors(body[len(start):-80], query)
    pieces, glue = [start], " ... "
    space -= len(start)
    budget = min(180, space - len(glue) * len(anchors))
    for remaining, (_, _, line, offset) in zip(range(len(anchors), 0, -1), anchors):
        width = budget // remaining
        if width <= 0:
            break
        left = max(0, min(len(line) - width, offset - width // 3))
        excerpt = line[left:left + width].strip()
        pieces.append(excerpt)
        budget -= len(excerpt)
        space -= len(glue) + len(excerpt)
    if space > len(glue):
        pieces.append(body[-min(space - len(glue), 80):].lstrip())
    return prefix + glue.join(pieces)


def project_supersessions(conn, old_id=None):
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'supersession_links'").fetchone():
        conn.execute("""REPLACE INTO edges(src_id, dst_id, type, weight)
            SELECT old.id, fresh.id, 'supersedes', 1.0 FROM supersession_links link
            JOIN chunks old ON old.mem_id = link.old_mem_id
            JOIN chunks fresh ON fresh.mem_id = link.new_mem_id
            JOIN memories current ON current.id = fresh.mem_id
            LEFT JOIN memory_dynamics state ON state.mem_id = current.id
            WHERE (? IS NULL OR link.old_mem_id = ?) AND current.status = 'live'
              AND old.status = 'live' AND fresh.status = 'live' AND fresh.source NOT LIKE 'skills/%'
              AND coalesce(state.quarantine_state, 'none') = 'none'""", (old_id, old_id))
