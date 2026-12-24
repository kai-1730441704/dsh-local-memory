"""Shared credential and private-keyword checks for recall and memory filtering."""
import json
import re
import unicodedata
from pathlib import Path

_path = Path(__file__).resolve().with_name("credentials.json")
if not _path.is_file():  # In tooling the data lives two levels above shared/domain.
    _path = _path.parents[2] / "contracts" / _path.name
_rules = json.loads(_path.read_text(encoding="utf-8"))
_flags = re.I | re.ASCII
_prefix = _rules["prefix"]
_bearer = _rules["bearer"]
_tag = _rules["placeholder"] + r"(?![a-z0-9_+/-])"
DOC_PLACEHOLDER = re.compile(_tag, _flags)
_docs = "(?:" + _rules["placeholder"] + "|" + _rules["example"] + ")"
_quote = r'["\x27]?'
_complete = _quote + _docs + _quote + _rules["end"]
_count = _quote + "[0-9]{1,5}" + _quote + _rules["end"]
_examples = re.compile("|".join((
    "(?:" + _prefix + "|" + _rules["tokenLabel"] + "|" + _bearer + ")" + _complete,
    "(?!" + _rules["sensitivePrefix"] + ")(?:" + _prefix + "|" + _rules["tokenLabel"] + ")" + _count,
    "(?:" + _bearer + ")?" + _tag,
)), _flags)
_credential = re.compile("|".join((
    *_rules["patterns"].values(),
    _prefix + _quote + r'[^\s"\x27]',
    _bearer + r"(?:<[^>\r\n]+>|[a-z0-9._~+/-]+={0,2})",
)), _flags)
_private = re.compile("|".join(_rules["privatePatterns"]), _flags)


def _normalize(value):
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    text = unicodedata.normalize("NFKC", str(value or "")).replace(r'\"', '"')
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf"
                   and (ord(ch) >= 32 or ch in "\t\r\n"))


def documentation_text(value):
    return _examples.sub(" ", _normalize(value))


def contains_credential(*values):
    return any(_credential.search(documentation_text(value)) for value in values)


def matches_private_keyword(value, keywords=()):
    text = documentation_text(value)
    return bool(_credential.search(text) or _private.search(text)
                or any(word and word.lower() in _normalize(value).lower() for word in keywords))
