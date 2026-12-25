"""Remove internal prompt lines without joining words across removed envelopes."""
from functools import lru_cache
import json
import re
from pathlib import Path

_path = Path(__file__).resolve().with_name("markers.json")
if not _path.is_file():  # In tooling the data lives two levels above shared/domain.
    _path = _path.parents[2] / "contracts" / _path.name
_rules = json.loads(_path.read_text(encoding="utf-8"))
_label = r"\[(?:" + "|".join([*_rules["lineLabels"], _rules["lineFamily"]]) + r")\]"
_line = "(?:" + _label + "|" + _rules["proactive"] + r"|<proactive(?=[\s/>]))[^\r\n]*"
MARKER = re.compile("|".join((_rules["memory"], _rules["think"], _line, _rules["noOp"])), re.I)
_no_op = re.compile("^" + _rules["noOp"], re.I)
_quote = re.compile(_rules["qqQuote"])
_forward = re.compile(_rules["qqForward"], re.I)
_label_qq = re.compile(_rules["qqLabel"], re.I)
_voice = re.compile(_rules["qqVoice"], re.I)
_placeholder = re.compile(_rules["qqPlaceholder"], re.I)
TURN_SRC_TAIL = re.compile(_rules["turnSrcTail"])
TURN_TAG = re.compile(_rules["turnTag"])
CAPTION_TAG = re.compile(_rules["captionTag"])
PHOTO_TAG_PREFIX = re.compile(_rules["photoTagPrefix"])
SPEAKER_PREFIX_GENERIC = re.compile(_rules["speakerPrefixGeneric"])
_speaker_prefix_template = _rules["speakerPrefixTemplate"]


@lru_cache(maxsize=256)
def speaker_prefix_re(actor):
    return re.compile(_speaker_prefix_template.replace("{ACTOR}", re.escape(str(actor or "").strip())), re.I)


def strip_turn_tail(source):
    text = str(source or "").strip()
    return TURN_SRC_TAIL.sub("", text) if text else ""


def has_internal_marker(value):
    text = str(value or "")
    return bool(MARKER.search(text) or _rules["asset"] in text.lower())


def strip_internal_markers(value):
    text = str(value or "").strip()
    if not has_internal_marker(text):
        return text
    if _no_op.match(text):
        return ""
    rows = re.split(r"\r\n?|\n", MARKER.sub(" ", text))
    return "\n".join(row.rstrip() for row in rows
                     if row.strip() and _rules["asset"] not in row.lower()).strip()


contains_internal_marker = has_internal_marker
strip_continuity_markers = strip_internal_markers


def _excluded_ranges(text):
    """Mirror human-turn.js, including nested quotes and voice transcript content."""
    ends, stack = {}, []
    if "[引用" in text:
        for i, ch in enumerate(text):
            if ch == "[":
                stack.append(i)
            elif ch == "]" and stack:
                ends[stack.pop()] = i + 1
    cursor = 0
    while match := _quote.search(text, cursor):
        end = ends.get(match.start())
        if end is None:
            limit = _rules["malformedQuoteMaxUnits"]
            end = match.end()
            while end < len(text) and text[end] not in "\r\n" and limit > 0:
                limit -= 2 if ord(text[end]) > 0xFFFF else 1
                end += 1
            if text[end:end + 1] == "]":
                end += 1
        yield match.start(), end
        cursor = end
    depth = start = 0
    for tag in _forward.finditer(text):
        if not tag[1]:
            if depth == 0:
                start = tag.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                yield start, tag.end()
    if depth:
        yield start, len(text)
    for label in _label_qq.finditer(text):
        voice = _voice.match(label[0])
        if voice:
            yield label.start(), label.start() + voice.end()
            yield label.end() - 1, label.end()
        else:
            yield label.span()


def strip_qq_placeholders(value):
    text = str(value or "")
    chunks, cursor = [], 0
    for start, end in sorted(_excluded_ranges(text)):
        if start > cursor:
            chunks.append(text[cursor:start])
        cursor = max(cursor, end)
    chunks.append(text[cursor:])
    direct = strip_internal_markers(" ".join(chunks))
    return " ".join(_placeholder.sub(" ", direct).split())
