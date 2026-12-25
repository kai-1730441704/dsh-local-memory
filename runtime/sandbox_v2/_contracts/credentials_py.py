"""Shared credential, private-keyword, and linear secret redaction helpers."""
import base64, json, re, unicodedata
from pathlib import Path

_p = Path(__file__).resolve().with_name("credentials.json")
_rules = json.loads((_p if _p.is_file() else _p.parents[2] / "contracts" / _p.name).read_text(encoding="utf-8"))
_F, _q = re.I | re.ASCII, r'["\x27]?'
_pre, _br, _tag = _rules["prefix"], _rules["bearer"], _rules["placeholder"] + r"(?![a-z0-9_+/-])"
DOC_PLACEHOLDER = re.compile(_tag, _F)
_examples = re.compile("|".join((f"(?:{_pre}|{_rules['tokenLabel']}|{_br}){_q}(?:{_rules['placeholder']}|{_rules['example']}){_q}{_rules['end']}", f"(?!{_rules['sensitivePrefix']})(?:{_pre}|{_rules['tokenLabel']}){_q}[0-9]{{1,5}}{_q}{_rules['end']}", f"(?:{_br})?{_tag}")), _F)
_credential = re.compile("|".join((*_rules["patterns"].values(), _pre + _q + r'[^\s"\x27]', _br + r"(?:<[^>\r\n]+>|[a-z0-9._~+/-]+={0,2})")), _F)
_private = re.compile("|".join(_rules["privatePatterns"]), _F)
_PEM_RE = re.compile(r"-----BEGIN [A-Za-z0-9 ]{0,32}PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END [A-Za-z0-9 ]{0,32}PRIVATE KEY(?: BLOCK)?-----|\Z)")
_URL_RE = re.compile(r"(?P<p>[a-z][a-z0-9+.-]{0,15}://)(?P<u_p>[^\x00-\x20\x7f-\uffff/@?#,\"'{}<>()\[\]:]*:[^\x00-\x20\x7f-\uffff/@?#,\"'{}<>()\[\]]+)@", _F)
_PROV_RE = re.compile(r"(?<![A-Za-z0-9_])(?:" + _rules["patterns"]["aws"] + r"(?![A-Za-z0-9_])|" + _rules["patterns"]["google"] + r"|sk-(?!(?:x{4,}|example|placeholder)(?![A-Za-z0-9_-]))[A-Za-z0-9_-]{12,}|sk_(?:live|test)_[A-Za-z0-9_-]{8,}|(?:gh[pousr]|github_pat)[-_][A-Za-z0-9_-]{8,}|xox[baprs]-[A-Za-z0-9_-]{8,})|(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){0,2}")
_BRK = r"(?:\[REDACTED\]|\$?\{[A-Za-z_][A-Za-z0-9_]{0,40}\})"
_TOK = r"(?:" + _BRK + r"[^\s\"',;)}\]（），。；]*|[^\s\"',;)}\]（），。；]+)"
_HDR_RE = re.compile(r"(?P<h>(?<![A-Za-z0-9_-])(?:(?:proxy[_-])?authorization|(?:set-)?cookie)[ \t]*:[ \t]*)(?P<v>(?:aws4-hmac-sha256|digest|oauth|hawk)[ \t]+[^\r\n\"']+|(?:bearer|basic|token|apikey|bot|aws|ntlm|negotiate)[ \t]+" + _TOK + r"|[A-Za-z0-9_.-]{1,64}=[^\r\n\"']+)", _F)
_BARE_RE = re.compile(r"(?<![A-Za-z0-9_-])(?P<s>bearer|basic)[ \t]+(?P<t>" + _TOK + ")", _F)
_SKEY = r"(?:(?:[a-z]{1,12}[_-]?)?(?:passwords?|passwd|passphrases?)|(?:x[_-])?api[_-]?(?:keys?|tokens?)|(?:(?:oauth[_-]?|telegram[_-]?)?(?:access|auth|refresh|id|session|bot|github)|aws[_-]?session)[_-]?tokens?|x[_-]amz[_-]security[_-]token|(?:[a-z]{1,12}[_-]?)?secrets?|aws[_-]?secret[_-]?access[_-]?key|private[_-]?keys?|(?:proxy[_-])?authorization|(?:set[_-])?cookie|credentials?|token)"
_SKEY_RE = re.compile(_SKEY, _F)
_VAL = r'f?"[^"\r\n]*"|f?\'[^\'\r\n]*\'|' + _BRK + r'[^\s,;|)}\]&（），。；"\']*|[^\s,;|)}\]&（），。；"\']+|["\'][^\s,;|)}\]&（），。；"\']+'
_CLI_RE = re.compile(r'(?P<k>(?<![A-Za-z0-9_-])--(?:db[-_]?password|client[-_]?secret|aws[-_]?secret[-_]?access[-_]?key|session[-_]?token|password|passphrase|api[-_]?key|token))(?P<sep>[ \t]*=[ \t]*|[ \t]+)(?P<v>' + _VAL + ")", _F)
_KV_RE = re.compile(r'(?P<k>(?<![A-Za-z0-9_-])' + _SKEY + r')(?P<sep>["\']?[ \t]*[:=][ \t]*)(?P<v>' + _VAL + ")", _F)
_PH_RE = re.compile(r"(?:<[^<>\r\n]{1,40}>(?:（[^）=:\r\n]{1,12}）)?|(?-i:\$\{?[A-Z][A-Z0-9_]{1,40}\}?|\{[A-Z][A-Z0-9_]{1,40}\})|sk[-_](?:x{4,}|example|placeholder)(?:\([^)\r\n]{0,30}\))?|your[-_ ]?(?:api[-_ ]?key|token|secret|password)|example|placeholder|x{4,}|\.{3}|null|none|true|false|undefined|redacted)", _F)
_NUM_RE, _FSTR_RE = re.compile(r"\d+(?:\.\d+)?(?:ms|s|us|ns|kb|mb|gb|%)?", _F), re.compile(r"(?:(?:bearer|basic|token|apikey)\s+)?\{[A-Za-z0-9_.\[\]'\"]+\}", _F)
_SKIP_AUTH_RE = re.compile(r"\d{4}[./-]\d{2}[./-]\d{2}|[A-Za-z]{2,12}\d{1,2}\.\d{1,2}|HTTP/\d\.\d")
_CK_KEYS, _CONT = frozenset(("cookie", "set-cookie", "set_cookie")), (dict, list, tuple, set, frozenset)
_HDR_KEYS = _CK_KEYS | frozenset(("authorization", "proxy-authorization", "proxy_authorization"))
_dec = lambda v: v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else str(v)

def _key_ctx(k, u_sec: bool, is_ck: bool):
    ks = _dec(k) if isinstance(k, (bytes, bytearray)) else (k if isinstance(k, str) else None)
    kl = ks.strip().lower() if ks is not None else ""
    return ks, u_sec or bool(kl and _SKEY_RE.fullmatch(kl)), is_ck or kl in _CK_KEYS
def _redact_leaf(s: str, u_sec: bool, is_ck: bool, repl: str, depth: int = 0) -> tuple[str, bool]:
    return (repl, True) if (u_sec and (not is_ck or "=" in s) and not _is_benign(s, repl)) else _redact_str(s, repl, depth)

def _flatten(value, repl: str | None = None) -> str:
    parts, seen, stack = [], set(), [(value, False, False)]
    while stack:
        cur, u_sec, is_ck = stack.pop()
        if u_sec is None: parts.append(cur)
        elif isinstance(cur, (str, bytes, bytearray)):
            s = _dec(cur)
            parts.append(s if repl is None else f'"{_redact_leaf(s, u_sec, is_ck, repl)[0]}"')
        elif isinstance(cur, _CONT) and (id(cur), u_sec, is_ck) not in seen:
            seen.add((id(cur), u_sec, is_ck))
            if isinstance(cur, dict):
                for k, v in reversed(list(cur.items())):
                    ks, nu, nc = _key_ctx(k, u_sec, is_ck)
                    if ks is not None and isinstance(v, (str, bytes, bytearray, int, float)) and not isinstance(v, bool):
                        rk, sv = (ks if repl is None else _redact_str(ks, repl)[0]), _dec(v)
                        rv = sv if repl is None else (_redact_leaf(sv, nu, nc, repl)[0] if isinstance(v, (str, bytes, bytearray)) else _redact_str(sv, repl)[0])
                        stack.append((f'"{rk}": "{rv}"' if isinstance(v, (str, bytes, bytearray)) or repl is None else f'"{rk}": {rv}', None, False))
                    else:
                        stack.append((v, nu, nc))
                        stack.append((f'"{ks if repl is None else _redact_str(ks, repl)[0]}"' + (":" if repl is None else ""), None, False) if ks is not None else (k, False, False))
            else:
                stack.extend((it, u_sec, is_ck) for it in reversed(list(cur)))
        elif cur is not None and not isinstance(cur, _CONT):
            parts.append(str(cur) if repl is None else _redact_str(str(cur), repl)[0])
    return " ".join(parts)

def _normalize(value):
    text = _flatten(value) if isinstance(value, _CONT) else (_dec(value) if isinstance(value, (bytes, bytearray)) else str(value or ""))
    text = unicodedata.normalize("NFKC", text).replace(r'\"', '"')
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf" and (ord(ch) >= 32 or ch in "\t\r\n"))

def documentation_text(value): return _examples.sub(" ", _normalize(value))
def contains_credential(*values): return any(_credential.search(documentation_text(v)) for v in values)
def matches_private_keyword(value, keywords=()):
    text = documentation_text(value)
    return bool(_credential.search(text) or _private.search(text) or any(w and w.lower() in _normalize(value).lower() for w in keywords))

def _is_benign(val: str, repl: str) -> bool:
    raw = val.strip()
    is_f = len(raw) >= 3 and raw[0] in "fF" and raw[1] in "\"'" and raw[-1] == raw[1]
    inner = (raw[2:-1] if is_f else raw.strip("\"'")).strip()
    if not inner or inner == repl or (is_f and _FSTR_RE.fullmatch(inner)): return True
    sub = re.sub(r"^(?:bearer|basic|token|apikey)[ \t]+", "", inner, count=1, flags=_F)
    return sub == repl or bool(_PH_RE.fullmatch(sub)) or not any(c.isalnum() for c in sub)

def _is_bare_auth(scheme: str, tok: str, repl: str) -> bool:
    if scheme == "basic":
        try:
            dec = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=True).decode("utf-8") if len(tok) >= 4 and re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", tok) else ""
        except Exception: return False
        return ":" in dec and all(0x20 <= ord(c) < 0x7F for c in dec)
    if len(tok) < 8 or _is_benign(tok, repl) or not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", tok) or _SKIP_AUTH_RE.fullmatch(tok): return False
    return (len(tok) >= 16 and not tok.islower() and not tok.istitle()) if tok.isalpha() else (any(c.isdigit() for c in tok) or (any(c in "._~+/=-" for c in tok) and not tok.islower()))

def _walk_obj(root, repl: str, *, check_only: bool, depth: int = 0):
    changed, seen, stack = False, set(), [(root, None, None, False, False)]
    while stack:
        node, parent, slot, u_sec, is_ck = stack.pop()
        node = _dec(node) if isinstance(node, (bytes, bytearray)) else node
        if isinstance(node, str):
            new_v, c = _redact_leaf(node, u_sec, is_ck, repl, depth)
            if c:
                if check_only: return None, True
                changed = True
                if parent is not None: parent[slot] = new_v
        elif isinstance(node, _CONT) and (id(node), u_sec, is_ck) not in seen:
            seen.add((id(node), u_sec, is_ck))
            if isinstance(node, dict):
                for k in list(node):
                    v, (ks, nu, nc) = node[k], _key_ctx(k, u_sec, is_ck)
                    if ks is not None:
                        nk, kc = _redact_str(ks, repl, depth)
                        if kc:
                            if check_only: return None, True
                            changed, node[nk], k = True, node.pop(k), nk
                    else: stack.append((k, None, None, False, False))
                    stack.append((v, node, k, nu, nc))
            else:
                stack.extend((it, node if isinstance(node, list) else None, i, u_sec, is_ck) for i, it in enumerate(node))
    return root, changed

def _redact_str(s: str, repl: str, depth: int = 0) -> tuple[str, bool]:
    if not s: return s, False
    if depth < 2 and s.lstrip()[:1] in "{[":
        try:
            parsed = json.loads(s)
            if isinstance(parsed, (dict, list)):
                obj, ch = _walk_obj(parsed, repl, check_only=False, depth=depth + 1)
                return (json.dumps(obj, ensure_ascii=False), True) if ch else (s, False)
        except (ValueError, RecursionError): pass
    out = _PEM_RE.sub(repl, s)
    out = _URL_RE.sub(lambda m: m.group(0) if _is_benign(m.group("u_p").split(":", 1)[1], repl) else f"{m.group('p')}{repl}@", out)
    out = _HDR_RE.sub(lambda m: m.group(0) if (_is_benign(m.group("v"), repl) or ("cookie" in m.group("h").lower() and "=" not in m.group("v"))) else f"{m.group('h')}{repl}", out)
    out = _BARE_RE.sub(lambda m: f"{repl}{'.' * (len(m.group('t')) - len(m.group('t').rstrip('.')))}" if _is_bare_auth(m.group("s").lower(), m.group("t").rstrip("."), repl) else m.group(0), out)
    def _sub_kv(m, cli=False):
        k, sep, v = m.group("k"), m.group("sep"), m.group("v")
        kl, q = k.lower(), (v[0] if len(v) >= 2 and v[0] in "\"'" and v[-1] == v[0] else "")
        inner = v[1:-1] if q else v.lstrip("\"'")
        if _is_benign(v, repl) or (not cli and not q and ":" in sep and kl in _HDR_KEYS): return m.group(0)
        if cli and "=" not in sep and (v.startswith(("(", "-")) or (len(inner) < 6 and inner.isalpha())): return m.group(0)
        if not cli and ((kl == "token" and not q and _NUM_RE.fullmatch(inner)) or (kl == "secret" and ":" in sep and not q and len(inner) < 8 and inner.isalpha()) or (kl in _CK_KEYS and "=" not in inner)): return m.group(0)
        return f"{k}{sep}{q}{repl}{q}"
    out = _PROV_RE.sub(repl, _KV_RE.sub(_sub_kv, _CLI_RE.sub(lambda m: _sub_kv(m, True), out)))
    return out, out != s

def redact_credential(text, replacement: str = "[REDACTED]") -> str:
    return "" if text is None else (_flatten(text, replacement) if isinstance(text, _CONT) else _redact_str(_dec(text), replacement)[0])
def contains_secret_token(*values) -> bool:
    return any(_walk_obj(v, "[REDACTED]", check_only=True)[1] for v in values if v is not None)
