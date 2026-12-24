"""Shared sandbox checks for credentials, optional custom char filters, and tombstones."""
import hashlib
import os
import re

from .._contracts import credentials_py

DOC_PLACEHOLDER = credentials_py.DOC_PLACEHOLDER
_DOC_HEADER = re.compile(
    r'(?<![a-z0-9_])authorization(?:[ \t]*:[ \t]*bearer[ \t]+<http_token>(?=[(（])'
    r'|"[ \t]*:[ \t]*f"bearer \{KEY\}"(?=[ \t]*[,}]))',
    re.I | re.ASCII,
)


def _credential_input(value):
    if isinstance(value, str) and ("<" in value or "{" in value):
        return _DOC_HEADER.sub(" ", value)
    return value


def contains_credential(*values):
    return credentials_py.contains_credential(*map(_credential_input, values))


def _configured_forbidden_chars():
    return os.environ.get("DSH_MEM_FORBIDDEN_CHARS", "")


def contains_forbidden_char(*values):
    chars = _configured_forbidden_chars()
    if not chars:
        return False
    for value in values:
        if isinstance(value, str):
            if any(ch in value for ch in chars):
                return True
        elif isinstance(value, dict):
            if any(contains_forbidden_char(k, v) for k, v in value.items()):
                return True
        elif isinstance(value, (list, tuple)) and contains_forbidden_char(*value):
            return True
    return False


def sanitize_forbidden_char(value, replacement=""):
    chars = _configured_forbidden_chars()
    if not isinstance(value, str) or not chars:
        return value
    for ch in chars:
        value = value.replace(ch, replacement)
    return value


def digest(key, value):
    return hashlib.sha256(f"{key}:{value}".encode()).hexdigest()


def permanently_forgotten(conn, **refs):
    ids = [digest(key, value) for key, value in refs.items() if value not in ("", None)]
    if not ids or not conn.execute("SELECT 1 FROM sqlite_master WHERE name='forget_tombstones'").fetchone():
        return False
    marks = ",".join("?" for _ in ids)
    return bool(conn.execute(f"SELECT 1 FROM forget_tombstones WHERE digest IN ({marks})", ids).fetchone())
