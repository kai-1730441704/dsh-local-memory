"""Shared sandbox checks for credentials, optional custom char filters, and tombstones."""
import hashlib
import os
import re

from .._contracts import credentials_py

DOC_PLACEHOLDER = credentials_py.DOC_PLACEHOLDER
_DOC_HEADER = re.compile(
    r'(?<![a-z0-9_])authorization(?:[ \t]*:[ \t]*bearer[ \t]+<(?:http_token|your[-_ ]?token)>(?=[(（])'
    r'|["\'][ \t]*:[ \t]*f["\']bearer \{[^}\r\n]+\}["\'](?=[ \t]*[,}]))',
    re.I | re.ASCII,
)


def _credential_input(value):
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str) and ("<" in value or "{" in value):
        return _DOC_HEADER.sub(" ", value)
    return value


def contains_credential(*values):
    return credentials_py.contains_credential(*map(_credential_input, values))


def contains_secret_token(*values) -> bool:
    return credentials_py.contains_secret_token(*values)


def redact_credential(text: str, replacement: str = "[REDACTED]") -> str:
    return credentials_py.redact_credential(text, replacement)


def contains_forbidden_char(*values):
    chars = os.environ.get("DSH_MEM_FORBIDDEN_CHARS", "")
    if not chars:
        return False
    seen, stack = set(), list(values)
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            if any(ch in v for ch in chars):
                return True
        elif isinstance(v, (dict, list, tuple, set, frozenset)) and id(v) not in seen:
            seen.add(id(v))
            stack.extend(x for kv in v.items() for x in kv) if isinstance(v, dict) else stack.extend(v)
    return False


def sanitize_forbidden_char(value, replacement=""):
    chars = os.environ.get("DSH_MEM_FORBIDDEN_CHARS", "")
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
