"""Display boundaries for automatic and active recall."""

import re
import unicodedata


# Match documentation values only at a value boundary. A suffix is still a credential.
DOC_VALUE = r'<(?:your[-_ ]?(?:api[-_ ]?key|token|secret)[^<>\r\n]*|api[-_ ]?key|http_token|placeholder)>'
DOC_PLACEHOLDER = re.compile(DOC_VALUE + r'(?![a-z0-9_+/-])', re.I | re.ASCII)
_END = r'(?=$|[\s,;|)}，。；）\x60"\x27\]])'
_DOC = r'["\x27]?(?:' + DOC_VALUE + r'|your[_-]api[_-]key|xxx|\.{3})["\x27]?' + _END
_COUNT = r'["\x27]?\d{1,5}["\x27]?' + _END
_VALUE = r'(?!(?:' + _DOC + '|' + _COUNT + '))'
_ASSIGN = r'["\x27]?[ \t]*[:=][ \t]*'
_TOKEN_LABEL = (r"(?:access|auth|refresh|id|session|bot)[ _-]?token(?![a-z0-9_])"
                r"(?!(?:" + _ASSIGN + r"|[ \t]+)(?:" + _DOC + "|" + _COUNT + "))")
CREDENTIAL = re.compile(
    r'(?<![a-z0-9_])(?:authorization["\x27]?\s*[:=]\s*["\x27]?basic\s+[a-z0-9+/]{4,}|basic[ \t]+[a-z0-9+/]{8,})={0,2}|'
    r'AKIA[0-9A-Z]{16}|'
    r'(?<![a-z0-9_])(?:(?:--(?:access[-_]?|auth[-_]?|refresh[-_]?|api[-_]?)?(?:token|secret|key|password)|-t)(?:[ \t]*=[ \t]*|[ \t]+)|'
    r'[a-z0-9_]*(?:secret(?:_[a-z0-9_]+)?|token|passwd|password|api_key|access_key)' + _ASSIGN + r')' + _VALUE + r'["\x27]?[^\s"\x27]{6,}|'
    r"密码|口令|密钥|私钥|身份证|银行卡|凭据|机密|"
    r"(?<![-_a-z0-9])secret" + _ASSIGN + r"(?!" + _DOC + r")\S+|"
    r"(?:api[ _-]?key|secret|token)" + _ASSIGN + _VALUE + r"\S+|"
    + _TOKEN_LABEL + r"|"
    r"(?<![A-Za-z0-9_])(?:"
    r"(?:password|passphrase|private[ _-]?key|ssh-rsa)(?![A-Za-z0-9_])|"
    r"bearer[ \t]+(?!<http_token>(?=[ \t]*(?:[(.,;。\u3400-\u9fff]|$)))(?:<http_token>|[A-Za-z0-9._~+/-]+={0,2})(?![A-Za-z0-9_])|"
    r"bearer[ \t]*\r?\n[ \t]*eyJ[A-Za-z0-9._-]{10,}(?![A-Za-z0-9_])|"
    r"(?:sk|ghp|gho|github_pat|xox[baprs])[-_][A-Za-z0-9_-]{10,}(?![A-Za-z0-9_]))|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.ASCII | re.I | re.M,
)
ASCII_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[._:/-][A-Za-z0-9]+)*")
ASCII_TERM = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*\Z")
UNIT = re.compile(r"[^\r\n]+?(?:[。！？；]+|[.!?;](?=\s|$)|\Z)")
ROW = re.compile(r"\s*(?:\||[-*]\s|\d+[.)]\s|```)")
TABLE_GAP = re.compile(r"(?<=\|)[ \t]+(?=\|)")
TABLE_DIVIDER = re.compile(r"\s*\|(?:\s*:?-+:?\s*\|)+\s*\Z")


def normalize(text):
    return unicodedata.normalize("NFKC", str(text or "")).casefold()


def contains_credential(*values):
    return any(CREDENTIAL.search(normalize(value).replace(r'\"', '"')) for value in values if value)


def _table_excerpt(text, units, hits, patterns, best, limit):
    def is_row(i):
        a, b = units[i]
        return text[a:b].lstrip().startswith("|")

    if not is_row(best):
        return None
    lo = hi = best
    while lo and is_row(lo - 1) and text[units[lo - 1][1]:units[lo][0]].count("\n") <= 1:
        lo -= 1
    while hi + 1 < len(units) and is_row(hi + 1) and text[units[hi][1]:units[hi + 1][0]].count("\n") <= 1:
        hi += 1
    divider = next((i for i in range(lo + 1, hi + 1) if TABLE_DIVIDER.fullmatch(text[slice(*units[i])])), None)
    selected = {divider - 1, divider} if divider is not None else set()
    header_cost = sum(units[i][1] - units[i][0] + 1 for i in selected)
    if sum(units[i][1] - units[i][0] + 1 for i in selected | {best}) > limit + 1:
        if not selected or best in selected or limit - header_cost < 16:
            return None
        row_start, row_end = units[best]
        row, meta = focus_window(text[row_start:row_end], patterns, limit=limit - header_cost)
        if not row:
            return None
        return [*[list(units[i]) for i in sorted(selected)],
                [row_start + meta["start"], row_start + meta["end"]]]
    remaining = limit + 1 - header_cost
    covered = set().union(*(hits[i] for i in selected))
    while True:
        choices = [i for i in range(lo, hi + 1) if i not in selected
                   and units[i][1] - units[i][0] + 1 <= remaining and (hits[i] - covered or i == best)]
        if not choices:
            break
        i = max(choices, key=lambda i: (sum(patterns[j][1] for j in hits[i] - covered),
                                        len(hits[i] - covered), -abs(i - best)))
        selected.add(i)
        covered.update(hits[i])
        remaining -= units[i][1] - units[i][0] + 1
    for i in sorted(range(lo, hi + 1), key=lambda i: abs(i - best)):
        cost = units[i][1] - units[i][0] + 1
        if i not in selected and cost <= remaining:
            selected.add(i)
            remaining -= cost
    return [list(units[i]) for i in sorted(selected)]


def literal_pattern(term):
    term = normalize(term)
    escaped = re.escape(term)
    if ASCII_TERM.fullmatch(term):
        suffix = r"(?:(?![a-z0-9_.-])|(?=\.[a-z_][a-z0-9_]*\[\]))" if term.endswith(".json") else r"(?![a-z0-9_.-])"
        return re.compile(rf"(?<![a-z0-9_.-]){escaped}{suffix}")
    return re.compile(escaped)


def window_patterns(anchors=(), current_terms=(), query_terms=()):
    weights = {term: 2 for term in query_terms if term}
    weights.update({term: 6 for term in current_terms if term})
    weights.update({term: 9 for term in anchors if term})
    return [(literal_pattern(term), weight) for term, weight in weights.items()]


def focus_window(text, patterns, limit=900):
    """Return an original-text slice and code-point offsets, preserving identifier boundaries."""
    start = len(text) - len(text.lstrip())
    stop = len(text.rstrip())
    if stop <= start:
        return "", {"start": 0, "end": 0, "excerpt": False, "offset_unit": "codepoint"}
    if stop - start > limit:
        units = []
        for line in re.finditer(r"[^\r\n]+", text):
            if line[0].lstrip().startswith("|"):
                start_row = line.start()
                for gap in TABLE_GAP.finditer(line[0]):
                    units.append((start_row, line.start() + gap.start()))
                    start_row = line.start() + gap.end()
                units.append((start_row, line.end()))
            elif ROW.match(line[0]):
                units.append(line.span())
            else:
                units.extend((line.start() + match.start(), line.start() + match.end())
                             for match in UNIT.finditer(line[0]))
        normalized = [normalize(text[a:b]) for a, b in units]
        hits = [{j for j, (pattern, _) in enumerate(patterns) if pattern.search(unit)} for unit in normalized]
        scores = [sum(patterns[j][1] for j in found) for found in hits]
        best = max(range(len(units)), key=scores.__getitem__)
        table = _table_excerpt(text, units, hits, patterns, best, limit)
        if table:
            return "\n".join(text[a:b] for a, b in table), {
                "start": table[0][0], "end": table[-1][1], "segments": table,
                "excerpt": True, "offset_unit": "codepoint",
            }
        start, stop = units[best]
        if stop - start > limit:
            body = text[start:stop]
            matches = [(weight, hit.start()) for pattern, weight in patterns
                       if (hit := pattern.search(normalize(body)))]
            focus = max(matches, key=lambda hit: hit[0])[1] if matches else 0
            a = max(0, min(focus - limit // 3, len(body) - limit))
            for token in ASCII_TOKEN.finditer(body):
                if token.start() < a < token.end():
                    a = token.start() if token.end() - token.start() <= limit else token.end()
                    break
            b = min(len(body), a + limit)
            for token in ASCII_TOKEN.finditer(body):
                if token.start() < b < token.end():
                    b = token.start()
                    break
            start, stop = start + a, start + b
        else:
            covered = set(hits[best])
            left, right = best - 1, best + 1
            def strength(i):
                return sum(patterns[j][1] for j in hits[i] - covered), scores[i], -abs(i - best)

            while left >= 0 or right < len(units):
                if left >= 0 and (right == len(units) or strength(left) >= strength(right)):
                    if stop - units[left][0] <= limit:
                        covered.update(hits[left])
                        start, left = units[left][0], left - 1
                    else:
                        left = -1
                elif units[right][1] - start <= limit:
                    covered.update(hits[right])
                    stop, right = units[right][1], right + 1
                else:
                    right = len(units)
    return text[start:stop], {
        "start": start, "end": stop, "excerpt": bool(text[:start].strip() or text[stop:].strip()),
        "offset_unit": "codepoint",
    }
