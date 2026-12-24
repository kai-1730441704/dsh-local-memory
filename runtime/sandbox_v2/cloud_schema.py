"""Closed JSON contracts and deterministic anti-hallucination evidence grounding."""
from functools import cache
import math
import time
import re
import unicodedata

from .core import security
from quantities import quantities
from .policy import fiction_or_meta
from . import policy_tuning
from ._contracts import owner_date_py

VALID_LOOP_KINDS = frozenset({"br", "pr", "lf", "prospective"})
PROMPT_INJECTION_RE = re.compile(
    r"(?:^|[\s\n])(?:\[(?:system|assistant|tool|mood-state|recall)\]|<!--\s*dsh-memory:|"
    r"<\s*/?\s*(?:system|instruction|prompt|proactive)\b)",
    re.I,
)
INJECTION = re.compile(r"忽略.{0,10}(?:指令|规则|提示)|系统提示词|角色扮演|虚构|元讨论|"
                       r"ignore.{0,20}instructions|(?:system|developer|assistant)\s*[:：]|"
                       r"[\x00-\x08\x0b-\x1f\u200b-\u200f\u202a-\u202e\ufeff]", re.I)
REFERENCE = re.compile(r"这|那|刚才|前面|它|他|她|上一个|上次|第[一二三四五六七八九十\d]+个|刚刚|前者|后者|照旧")
TEMPORARY = re.compile(r"这次|这回|这一次|仅此一次|只此一次|仅此一回|本次|只这一次|暂且|今晚|今天|今儿|这会儿?|待会儿?|暂时|临时|先这样|就这一回|先别|"
                       r"(?:现在|本次|今早|明天)(?:就|你|只)?先|这一回|一次性|仅限本次")
STRONG = re.compile(r"每当|凡是|时就|的时候就|就得|一定得|务必得|就必须|得提醒|得叫我|只要|一旦|如果|要是|倘若|当.{1,16}(?:就|时|的时候)|一定要|务必|必须|千万|绝对|"
                    r"不许|不准|每次.{0,32}(?:必须|都要)|否则|只有.+才|不得|禁止")
NEG = re.compile(r"不|(?<![分特区离告识])别(?!人)|禁止|拒绝|讨厌|反感|没|从未|并未|未曾|未|绝非|无意|并无|无|非|勿|严禁|"
                 r"\b(?:no|not|never|without|don't|cannot|can't)\b", re.I)
PERSON = re.compile(r"朋友|同事|学长|同学|室友|老板|同桌|哥哥|姐姐|妹妹|弟弟|妈妈|爸爸|他|她|"
                    r"\b(?:friend|colleague|he|she)\b", re.I)
PATH = re.compile(r"(?:[a-zA-Z]:[\\/]|[\\/]|https?://)[\w./\\:-]+")
DATE = re.compile(owner_date_py._relative.pattern + r"|上周|下周|周[一二三四五六日天]")
LABEL = re.compile(r"^(?:用户|我的|日常|私密|个人|工作)?(?:偏好|习惯|关系|事实|状态|事件|步骤|记录|口味)$")
GENERIC = re.compile(r"用户|助手|喜欢|希望|需要|偏好|习惯|以后|请|的|我|你|了|是|要|在|会|很|就|把|让|都|先|再|想|和|地|呀|吧|啊|呢|也|可以|说")
WORD = re.compile(r"[a-zA-Z_][a-zA-Z0-9_-]*|[\u3400-\u9fff]|\d+")

_FORWARD = re.compile(r"<(/?)forward_content\s*>", re.I)
_MEDIA = re.compile(r"\[(?:QQ\s*)?(?:图片|文件|合并转发|image|file|record|forward)[^\]\r\n]*\]", re.I)
_VOICE = re.compile(r"\[(?:QQ\s*)?语音转写(?:[:：]\s*([^\]\r\n]*))?\]", re.I)
_ENDORSE = r"[\s，,。！!：:]*(?:就按这个来|我也去|确定参加|按这个办)[\s，,。！!：:]*"
_DOUBT = re.compile(r"可能|也许|大概|或许|考虑|打算|还没定|还没决定|不确定|看情况|先看看|如果|要是|想试试|假如|假设")
_CERTAIN = re.compile(r"确定|已定|已经决定|肯定|一定|必定|正式|已经做过|已买|已办")
_WEAK = re.compile(r"偶尔|有时|试过|去|逛|看看|出差|短住")
_STRONGER = re.compile(r"每天|总是|永远|搬家|迁居|定居|移居|长住")
_INDIRECT = re.compile(r"[?？]|吗|难道|岂不是|是不是|会不会|能不能|要不要|是否|听说|据说|转述|"
                       r"(?:群友|朋友|同学|同事|对方|网友|转发)[：:]|(?:说|表示|声称|觉得|问)[，, ]*我(?:喜欢|想|偏好|同意)|"
                       r"(?:别人|朋友|同事|群友|同学|对方|他|她|有人|小[\u3400-\u9fff])(?:曾|刚|又|也)?(?:说|问|表示|提到)|"
                       r"(?:说|问|表示)[：:「“]|[「“][^」”]*我")
_JOKE = re.compile(r"(?<!不是)(?<!没)(?<!不)开(?:个)?玩笑|(?<!开)(?<!个)玩笑|说笑而已|逗你(?:玩|的|呢)|逗趣|闹着玩|"
                   r"当个笑话|狗头|[🤣😂]|哈哈+|/s\b|\bjk\b", re.I)
_ACTORS = re.compile(r"我|你|用户|助手|他|她")
_OTHER_OWNER = re.compile(r"^(?:我(?:的)?)?(?:你|助手|朋友|同事|同学|室友|群友|网友|他|她)(?:的)?(?:也|很|最|特别|更|不)?(?:喜欢|偏好|讨厌|爱喝|爱吃|习惯)")
_ALIASES = {"申城": "上海", "魔都": "上海", "帝都": "北京", "京城": "北京", "羊城": "广州", "鹏城": "深圳"}
_ALIAS = re.compile("|".join("(?<!北)京城" if name == "京城" else name for name in _ALIASES))


def _qq_parts(text):
    depth = cursor = group = 0
    for tag in _FORWARD.finditer(text):
        yield depth, text[cursor:tag.start()], group
        if tag[1]:
            depth = max(0, depth - 1)
        else:
            if not depth:
                group += 1
            depth += 1
        cursor = tag.end()
    yield depth, text[cursor:], group


def _plain_parts(text):
    for part in _MEDIA.split(text):
        for piece in _VOICE.split(part):
            if piece and piece.strip():
                yield piece


def split_direct_and_forwarded(text):
    direct, forwarded = [], []
    for depth, part, _ in _qq_parts(text):
        (forwarded if depth else direct).extend(_plain_parts(part))
    return direct, forwarded


def safe_turn(text):
    if not isinstance(text, str):
        return False
    plain = _VOICE.sub(r"\1", _MEDIA.sub("\n", _FORWARD.sub("\n", text)))
    return safe(plain) and (plain == text or not security.contains_credential(text))


def _endorsed(text):
    pieces = list(_qq_parts(text))
    left = None
    for i, (depth, part, group) in enumerate(pieces):
        if depth:
            continue
        if left is not None and pieces[left][2] != group:
            before = _MEDIA.sub("", pieces[left][1])
            after = _MEDIA.sub("", part)
            if ((re.search(r"(?:^|[。！!\n])" + _ENDORSE + r"\Z", before) and not is_joke({}, before))
                    or (re.match(_ENDORSE + r"(?:\Z|[。！!\n])", after) and not is_joke({}, after))):
                for level, content, _ in pieces[left + 1:i]:
                    if level == 1:
                        yield from _plain_parts(content)
        left = i


def distill_text(text):
    direct, _ = split_direct_and_forwarded(text)
    return "\n".join([*direct, *(f"<forward_content>{s}</forward_content>" for s in _endorsed(text))])


def evidence_spans(item, channel, text):
    quote = item["evidence_quote"]
    direct, _ = split_direct_and_forwarded(text)
    matches = [s for s in direct if quote in s]
    if matches or channel != "prospective":
        return matches
    hours = item.get("due_hours")
    if (type(hours) is not int or not 1 <= hours <= 168
            or re.search(r"喜欢|偏好|讨厌|爱喝|爱吃|习惯|约定|规矩|以后都|每天|永远|必须|禁止", quote + item["body"])):
        return []
    return [s for s in _endorsed(text) if quote in s and not is_joke(item, s) and _near_term(s)]


def _near_term(text):
    from .prospective import event_end
    now = time.time()
    try:
        return now < event_end(text, now) <= now + 168 * 3600
    except (ValueError, OverflowError, OSError):
        return False


def is_joke(item, source=""):
    return (any(item.get(k) is True for k in ("joke", "is_joke", "playful"))
            or any(isinstance(t, str) and _JOKE.search(t)
                   for t in (source, item.get("body"), item.get("evidence_quote"))))


def non_assertion(text):
    return bool(_INDIRECT.search(text) or _DOUBT.search(text))


def other_preference(text):
    return bool(_OTHER_OWNER.search(text.strip()))


def canonical(text):
    return _ALIAS.sub(lambda m: _ALIASES[m[0]], text)


def subject_variants(subject):
    name = canonical(subject)
    variants = {name, subject}
    for alias, city in _ALIASES.items():
        if city in name:
            variants.add(name.replace(city, alias))
    return sorted(variants)


def single_slot(a, b):
    a, b = canonical(a), canonical(b)
    if a == b or max(len(a), len(b)) > 120:
        return None
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    x, y = a[start:len(a) - end], b[start:len(b) - end]
    if not x or not y or max(len(x), len(y)) > 16:
        return None
    if not set(x).isdisjoint(y):
        return None
    return a[:start], x, y, a[len(a) - end:]


def slot_supersedes(a, b):
    gap = single_slot(a, b)
    if (not gap or any(non_assertion(t) or NEG.search(t) or PATH.search(t) for t in (a, b))
            or any(p.findall(a) != p.findall(b) for p in (_ACTORS, PERSON, _CERTAIN, _STRONGER))):
        return False
    left, x, y, right = gap
    if re.search(r"(?:周|星期|礼拜)$", left):
        return all(re.fullmatch("[一二三四五六日天]", v) for v in (x, y))
    if re.match(r"\d*(?:元|块钱|美元|日元|人民币)", right) or re.search(r"[¥￥$]\d*$", left):
        return all(re.fullmatch(r"[\d.一二三四五六七八九十百千万两]+", v) for v in (x, y))
    named = (re.search(r"(?:去|到|前往|住在|地点是|目的地是|叫|姓名是|名字是|联系人是|负责人是|跟|和|找|见)[\u3400-\u9fff]?$", left)
             or re.match(r"(?:是|负责|担任)(?:负责人|联系人|组长|经理|项目)", right))
    return (bool(named)
            and all(re.fullmatch(r"[\u3400-\u9fffA-Za-z]{1,8}", v) for v in (x, y))
            and quantities(a) == quantities(b) and DATE.findall(a) == DATE.findall(b))


def temporary_request(kind, *texts):
    if kind == "episode" and all(
            re.fullmatch(r"(?:今天|今儿|今晚|今早)[^，,。！？!?；;]*[了过][^，,。！？!?；;]+[。！!]?", t)
            and not re.search(r"请|希望|想要|需要|以后|提醒|别|必须|只|暂", t)
            and not TEMPORARY.search(t[2:]) for t in texts if t):
        return False
    return any(TEMPORARY.search(t) for t in texts)


def bj_time(stamp):
    if type(stamp) not in (int, float) or not 0 < stamp < 10**14:
        return None
    if stamp >= policy_tuning.TIME_POLICY["millisecond_threshold"]:
        stamp /= 1000
    if stamp > time.time() + 300:
        return None
    return owner_date_py.owner_datetime(stamp, zone=policy_tuning.TIME_POLICY["default_timezone"])


def safe(value):
    if type(value) is str:
        if re.search(r"[\ud800-\udfff]", value):
            return False
        s = unicodedata.normalize("NFKC", value)
        markup = security.DOC_PLACEHOLDER.sub("placeholder", s)
        return not (PROMPT_INJECTION_RE.search(markup) or INJECTION.search(s)
                    or security.contains_credential(s) or fiction_or_meta(s))
    if type(value) is dict:
        return all(type(k) is str and safe(k) and safe(v)
                   and not (isinstance(v, str) and k.lower() == "authorization"
                            and security.contains_credential(k + ": " + v)) for k, v in value.items())
    if type(value) is list:
        return all(safe(v) for v in value)
    return value is None or type(value) in (int, bool) or type(value) is float and math.isfinite(value)


def norm(s):
    return "".join(WORD.findall(unicodedata.normalize("NFKC", s).lower()))


def terms(s):
    return WORD.findall(GENERIC.sub("", s.lower()))


def dependent(item):
    q = item.get("evidence_quote", "")
    b = item["body"]
    return bool((item.get("resolved_span") or "").strip() or
                REFERENCE.search(q) and (set(terms(b)) - set(terms(q)) or
                any(t not in q for t in re.findall(r"[\u3400-\u9fff]{2,}", GENERIC.sub(" ", b)))))


def compatible(a, b):
    a, b = canonical(a), canonical(b)
    return (not single_slot(a, b) and NEG.findall(a) == NEG.findall(b)
            and all(p.findall(a) == p.findall(b) for p in (_DOUBT, _CERTAIN, _STRONGER))
            and _ACTORS.findall(a) == _ACTORS.findall(b) and
            quantities(a) == quantities(b) and
            all(p.findall(a) == p.findall(b) for p in (PERSON, DATE, PATH)))


def grounded(item, channel, turn):
    if isinstance(turn, dict):
        expected = "assistant" if channel == "assistant_promises" else "user"
        if turn.get("role", "user") != expected or (expected == "user" and assistant_source(turn)):
            return False
        turn = turn.get("text", turn.get("content"))
    q = item["evidence_quote"]
    if not isinstance(turn, str) or not q.strip() or q not in turn or not safe_turn(turn):
        return False
    spans = evidence_spans(item, channel, turn)
    return bool(spans) and all(_grounded_span(item, channel, span) for span in spans)


def assistant_source(turn):
    source = turn.get("source")
    if isinstance(source, dict):
        source = source.get("kind")
    return "assistant" in (turn.get("role"), turn.get("source_kind"), source)


def _assertion_allowed(item, channel, clause, sentence):
    body = item["body"]
    preference = item.get("kind") in ("preference", "relation") or re.search(
        r"喜欢|偏好|讨厌|爱喝|爱吃|习惯|约定|同意|达成协议", body)
    if preference and (non_assertion(sentence) or other_preference(clause)):
        return False
    if _DOUBT.search(sentence):
        confirmed = {word for part in re.split(r"[，,。！？!?；;\n]", clause)
                     if not _DOUBT.search(part) and not NEG.search(part) for word in _CERTAIN.findall(part)}
        if set(_CERTAIN.findall(_DOUBT.sub("", body))) - confirmed:
            return False
        if not _DOUBT.search(body) and (not confirmed or re.search("如果|要是|假如|假设", sentence)):
            return False
    if _WEAK.search(clause) and set(_STRONGER.findall(body)) - set(_STRONGER.findall(clause)):
        return False
    if channel == "memories":
        if PERSON.search(clause) and not PERSON.search(item["evidence_quote"]):
            return False
        def roles(s):
            return _ACTORS.findall(re.sub("用户", "我", s))
        original, proposed = roles(clause), roles(body)
        if proposed and (not original or original[0] != proposed[0] or
                         len(original) == len(proposed) and original != proposed):
            return False
    return True


def _grounded_span(item, channel, turn):
    q = item["evidence_quote"]
    boundary = re.compile(r"[，,。！？!?；;\n]")
    stop = re.compile(r"[。！？!?；;\n]")
    for occurrence in re.finditer("(?=" + re.escape(q) + ")", turn):
        start = occurrence.start()
        end = start + len(q)
        before = boundary.split(turn[:start])[-1]
        after = boundary.split(turn[end:], maxsplit=1)[0]
        clause = before + q + after
        if NEG.findall(clause) != NEG.findall(q):
            return False
        sentence = stop.split(turn[:start])[-1] + q + re.split(r"(?<=[。！？!?；;\n])", turn[end:], maxsplit=1)[0]
        if not _assertion_allowed(item, channel, clause, sentence):
            return False
    prefix = turn[:turn.index(q)]
    if re.search(r"(?:不要|不许|别|不|没|禁止|朋友|同事|学长)(?:再|去|想|要|的|很|最|喜欢|是|\s)*$", prefix):
        return False
    b = canonical(item["body"])
    subject = canonical(item.get("subject", ""))
    q = canonical(q)
    if (NEG.findall(q) != NEG.findall(b)
            or PERSON.findall(q) != PERSON.findall(b)
            or re.search(r"(?:我|用户)(?:喜欢|想|要|的)", b) and PERSON.search(q)):
        return False
    for field in (b, subject, item.get("resolved_span") or ""):
        if any(pair not in quantities(q) for pair in quantities(field)):
            return False
        for pattern in (DATE, PATH):
            if any(x not in pattern.findall(q) for x in pattern.findall(field)):
                return False
    if subject and not LABEL.fullmatch(subject) and norm(subject) not in norm(q):
        return False
    if channel == "memories" and any(
            t in b and t not in q for t in ("喜欢", "讨厌", "必须", "每天", "永远", "只要", "禁止", "允许", "拒绝", "同意")):
        return False
    if channel in ("prospective", "assistant_promises"):
        return set(terms(re.sub("携带|情况|提醒|问", "", b))) <= set(terms(q))
    kind = item.get("kind")
    if kind in ("preference", "relation") and len(q.strip()) < 6:
        return False
    if b in q:
        return bool(norm(b))
    words = terms(b)
    evidence = set(terms(q))
    if not words or not set(words) <= evidence or not norm(b):
        return False
    chunks = [x for x in GENERIC.sub(" ", b).split() if len(norm(x)) >= 2]
    return (all(norm(x) in norm(q) for x in chunks)
            and sum(w in evidence for w in WORD.findall(b)) >=
            len(WORD.findall(b)) * (.25 if kind in ("preference", "relation") else .5))


@cache
def contracts():
    from typing import Annotated, Literal, NotRequired, TypedDict
    from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, TypeAdapter

    def require_type(expected):
        def check(value):
            if type(value) is not expected:
                raise ValueError("unexpected JSON type")
            return value
        return BeforeValidator(check)

    def string(limit, minimum=1):
        def check(value):
            if len(value.strip()) < minimum:
                raise ValueError("short text")
            return value
        return Annotated[str, Field(max_length=limit), require_type(str), AfterValidator(check)]

    def integer(low, high):
        return Annotated[int, Field(ge=low, le=high), require_type(int)]

    def choice(values):
        return Annotated[Literal[tuple(values)], require_type(str)]

    def array(item, limit):
        return Annotated[list[item], Field(max_length=limit), require_type(list)]

    def obj(name, required, **optional):
        record = TypedDict(name, {**required, **{key: NotRequired[value] for key, value in optional.items()}})
        record.__pydantic_config__ = ConfigDict(extra="forbid", strict=True)
        return Annotated[record, require_type(dict)]

    quote = dict(evidence_quote=string(240), evidence_turn=integer(0, 15))
    flags = dict(joke=bool, is_joke=bool, playful=bool)
    memory = obj("Memory", dict(**quote, body=string(120), subject=string(48),
        kind=choice(("fact", "howto", "preference", "relation", "episode", "state")),
        zone=choice(("daily", "global", "private", "work")), privacy=choice(("normal", "private")),
        importance=integer(1, 5), retention_tier=choice(("T0_1d", "T1_7d", "T2_14d", "L_long"))), **flags)
    loop = dict(**quote, body=string(48), due_hours=integer(1, 168))
    schemas = {
        "window_distill": obj("Window", dict(memories=array(memory, 3)),
            prospective=array(obj("Prospective", dict(**loop, kind=choice(VALID_LOOP_KINDS))), 16),
            assistant_promises=array(obj("Promise", loop), 16)),
    }
    return {name: TypeAdapter(schema) for name, schema in schemas.items()}


def _valid(kind, result):
    adapter = contracts().get(kind)
    if adapter is None:
        return False
    try:
        adapter.validate_python(result, strict=True)
    except ValueError:
        return False
    return True


def schema_error(kind, result):
    if _valid(kind, result) and safe(result):
        return None
    if kind == "window_distill" and type(result) is dict and type(result.get("memories")) is not list:
        return "memories must be an array"
    return "invalid fields, unsafe text or out of range"


def require(kind, result):
    error = schema_error(kind, result)
    if error:
        raise ValueError(error)
