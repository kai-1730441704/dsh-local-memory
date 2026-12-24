"""Deterministic admission, privacy, and conversation context checks."""

import re

from ._contracts import markers_py
from .core import security

HISTORY = frozenset()
EXCLUDED = re.compile(r"(?:^|/)skills(?:/|$|[#?])", re.I)
PRIVATE_TAG = re.compile(r"\[private\]|#private\b|privacy\s*[:=]\s*private|<!--\s*private\s*-->", re.I)
TECHNICAL = re.compile(
    r"代码|数据库|日志|接口|模型|程序|电路|端口|部署|配置|开发|运维|参数|显存|编译|查找|"
    r"匹配|录入|查询|SQL|Python|SQLite|API|GPU|worker|schema|token|cache|pipeline", re.I)
FICTION = re.compile(r"第三人称|小说(?:文稿|创作|剧情|片段|中|里|写)|写(?:一段|个)?小说|剧本|虚构(?:角色|场景)|fiction", re.I)
THIRD_PERSON = re.compile(r"(?:^|[。！？])\s*[她他][^。！？]{0,32}(?:她|他|两人)|\b(?:he|she)\b.{0,45}\b(?:him|her)\b", re.I)
REPORTED_SPEECH = re.compile(
    r"(?:^|[。！？\n])\s*(?:(?:请)?记住\s*[:：，,]?\s*)?"
    r"(?:[她他]|角色|[男女]主|对方|别人)(?:曾|刚|也|又|曾经)?(?:说|问|写|喊|提醒|要求|表示)|"
    r"^\s*(?:remember[:,]?\s+)?(?:he|she|they|the character)\s+(?:said|says|wrote|asked|told|replied)\b", re.I)
FIRSTHAND = re.compile(r"(?:我|你)(?:们|的|俩|被|在|说|想|感|让)|\b(?:I|we|you|my|our|your)\b", re.I)
META = re.compile(r"^\s*(?:这是(?:个|一项)?)?(?:测试|示例|例句)\s*[:：]|"
                  r"正则|benchmark|unit test|system prompt|dsh-memory:", re.I)
BOUNDARY = re.compile(r"停下|不要|(?<!分)别(?=再|问|说|提|叫|喊|去|把|给|做|打|看|发|动|用)|不许|不准|不可以|不能接受|先别|不同意|不舒服|stop\b|do not", re.I)
FILLER = re.compile(r"^(?:好[啊的呀哦]?|嗯+|啊+|哈+|哦+|收到|在吗|谢谢)[\s\W]*$", re.I)
PLAYFUL_TEASE = re.compile(r"胡说|才没有|哪有|讨厌啦|瞎说|坏蛋")
SOFT_PARTICLE = re.compile(r"[啦嘛呀呢～哦][啦嘛呀呢～哦\s。！!？?~]*$")
SERIOUS = re.compile(
    r"不是我[，,。 ]*是(?:我[妹姐弟哥爸妈]|他|她|别人)|记错|记反|别乱记|(?:那条|这条|这段|那段).{0,8}(?:记忆|记录).{0,8}(?:不对|错误)|"
    r"(?:忘掉|删掉|删除|撤回|纠正|更正|撤销).{0,12}(?:这|那|关于|记忆|记录)|"
    r"(?:that memory|you remembered).{0,20}wrong|(?:forget|delete) (?:that|the memory)", re.I)
EXPLICIT_NEGATION = re.compile(r"(?:^|[，。,.\s])(?:我?(?:没[有说去做见买用]?|不(?:是|喜欢|用|会|吃|想|在|喝))).{2,}|\bI (?:never|did not|don't)\b", re.I)
MARKER = markers_py.MARKER
TOOL_DTO = re.compile(r"^\s*(?:dsh_memory_search\b|(?:\[?tool\]?\s*:)|以下是.*记忆搜索)", re.I)


def excluded(path):
    return str(path).casefold().startswith("skills/") or bool(EXCLUDED.search((path or "").replace("\\", "/")))


def private_text(text):
    return bool(PRIVATE_TAG.search(text or ""))


def turn_context(text, *, private_context=False):
    explicit = bool(private_text(text) and not fiction_or_meta(text))
    if explicit and (not TECHNICAL.search(text) or private_context):
        return "private", True
    if TECHNICAL.search(text):
        return "work", False
    return ("private", True) if private_context else ("daily", False)


def fiction_or_meta(text, source=""):
    return (excluded(source) or bool(FICTION.search(text) or META.search(text) or REPORTED_SPEECH.search(text))
            or bool(THIRD_PERSON.search(text) and not FIRSTHAND.search(text)))


def serious_denial(text, *, private_context=False):
    if fiction_or_meta(text):
        return False
    if SERIOUS.search(text):
        return True
    if private_context or PLAYFUL_TEASE.search(text) or SOFT_PARTICLE.search(text):
        return False
    return bool(EXPLICIT_NEGATION.search(text))


def names_subject(text, subject):
    text, subject = text.casefold(), subject.casefold().strip()
    if len(subject) >= 2 and subject in text:
        return True
    terms = re.findall(r"[\u3400-\u9fff]{3,}|[a-z][a-z0-9_.-]{3,}", subject)
    return any(term not in {"that", "this", "with", "will", "about"} and
               (term in text if not term.isascii() else re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text))
               for term in terms)


def proactive_source(source):
    if isinstance(source, dict):
        source = source.get("kind")
    return isinstance(source, str) and source.startswith("proactive")


def clean_turn(text, source=""):
    if (proactive_source(source) or source in {"runtime-context", "dsh_memory_search", "tool"}
            or excluded(source) or markers_py.has_internal_marker(text) or TOOL_DTO.search(text)
            or security.contains_credential(text, source)):
        return ""
    text = text.strip()
    return "" if FILLER.fullmatch(text) else text
