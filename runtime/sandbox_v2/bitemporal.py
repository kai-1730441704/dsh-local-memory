"""Bitemporal relative-date anchoring and calendar overlap (zero DDL)."""
from __future__ import annotations
import calendar, math, re
from datetime import date, datetime, timedelta, timezone, tzinfo
from ._contracts.owner_date_py import EXISTING_ANCHOR as _ANCHORED_RE, RELATIVE_DAYS_EN, RELATIVE_DAYS_ZH
from .policy import FICTION
from .policy_tuning import _zone, owner_datetime
from .prospective import _number
_MONTHS = {k: i for i, ks in enumerate(("jan january", "feb february", "mar march", "apr april", "may", "jun june", "jul july", "aug august", "sep sept september", "oct october", "nov november", "dec december"), 1) for k in ks.split()}
_WD_EN = {k: i for i, ks in enumerate(("mon monday", "tue tuesday", "wed wednesday", "thu thursday", "fri friday", "sat saturday", "sun sunday")) for k in ks.split()}
_WD_ZH = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
_EN_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "couple": 2, "three": 3, "few": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "half": 0.5}
_DAY_MAP = {**RELATIVE_DAYS_EN, **RELATIVE_DAYS_ZH}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?\b", re.I)
_ISO_RE = re.compile(r"\b(19\d{2}|20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?(Z|[+-]\d{2}:?\d{2})?)?\b", re.I)
_DMY_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON}),?\s+(19\d{{2}}|20\d{{2}})\b", re.I)
_MDY_RE = re.compile(rf"\b({_MON})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(19\d{{2}}|20\d{{2}})\b", re.I)
_MY_RE = re.compile(rf"\b({_MON}),?\s+(19\d{{2}}|20\d{{2}})\b", re.I)
_ZH_YMD_RE = re.compile(r"(19\d{2}|20\d{2})年(\d{1,2})月(?:(\d{1,2})[日号])?")
_YEAR_RE = re.compile(r"\bin\s+(19\d{2}|20\d{2})\b|(19\d{2}|20\d{2})年(?!\d)", re.I)
_REL_DAY_RE = re.compile(rf"\b(?:the\s+)?({'|'.join(re.escape(k).replace(r'\ ', r'\s+') for k in sorted(RELATIVE_DAYS_EN, key=len, reverse=True))})\b|({'|'.join(re.escape(k) for k in sorted(RELATIVE_DAYS_ZH, key=len, reverse=True))})", re.I)
_EN_OFF_RE = re.compile(r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|half(?:\s+a)?|couple(?:\s+of)?|few)\s+(days?|weeks?|months?|years?)\s+(ago|later|from\s+now|earlier|before|after)\b", re.I)
_EN_SH_RE = re.compile(r"\b(last|this|next|previous|following)\s+(monday|mon|tuesday|tue|wednesday|wed|thursday|thu|friday|fri|saturday|sat|sunday|sun|weekend|week|month|year)\b", re.I)
_ZH_OFF_RE = re.compile(r"([零〇一二两三四五六七八九十\d]{1,3}|半)(?:个)?(天|日|周|星期|礼拜|月|年)(?:以|之)?(前|后)")
_ZH_SH_RE = re.compile(r"(上上|上|这|本|下下|下)(?:个)?(?:(周|星期|礼拜)([一二三四五六日天])?|(月))|(前年|去年|今年|明年|后年)")
_QUOTED_RE = re.compile(r'["“「『][^"”」』\r\n]{1,200}["”」』]')
_FICTION_WRITE_RE = re.compile(r"\b(?:write|writing|wrote|draft(?:ing)?)\b.{0,24}\bfiction\b|\bfiction\s*[:：]", re.I)
_PROMPT_META_RE = re.compile(r"^\s*(?:这是(?:个|一项)?)?(?:测试|示例|例句)\s*[:：]|\b(?:system\s+prompt|ignore\s+(?:all\s+)?previous(?:\s+instructions?)?|role\s*play|roleplay)\b|系统提示词|提示词|扮演角色|角色扮演|dsh-memory:", re.I)
def _add_months(d: date, delta: int) -> date:
    y, m0 = divmod(d.year * 12 + d.month - 1 + delta, 12); return date(y, m0 + 1, min(d.day, calendar.monthrange(y, m0 + 1)[1]))
def _mspan(y: int, m: int) -> tuple[str, str]: return f"{y:04d}-{m:02d}-01", f"{y:04d}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"
def _safe_date(y: int, m: int, d: int) -> date | None:
    try: return date(y, m, d)
    except ValueError: return None
def _period_span(ref: date, kind: str, sh: int) -> tuple[str, str, str, bool]:
    mon = ref - timedelta(days=ref.weekday())
    if kind in ("week", "weekend"):
        s = mon + timedelta(days=7 * sh + (5 if kind == "weekend" else 0))
        return s.isoformat(), (s + timedelta(days=1 if kind == "weekend" else 6)).isoformat(), s.isoformat(), False
    if kind == "month": d = _add_months(ref.replace(day=1), sh); return (*_mspan(d.year, d.month), d.isoformat(), False)
    y = ref.year + sh; return f"{y:04d}-01-01", f"{y:04d}-12-31", f"{y:04d}-01-01", False
def _shift_span(ref: date, unit: str, amt: float, sign: int) -> tuple[str, str, str, bool]:
    if unit in ("day", "days", "天", "日"): d = (ref + timedelta(days=round(sign * amt))).isoformat(); return d, d, d, float(amt).is_integer()
    if unit in ("week", "weeks", "周", "星期", "礼拜"): d = ref + timedelta(days=round(sign * 7 * amt)); return (d - timedelta(days=3)).isoformat(), (d + timedelta(days=3)).isoformat(), d.isoformat(), False
    if unit in ("month", "months", "月"):
        if amt == 0.5: d = ref + timedelta(days=sign * 15); return (d - timedelta(days=4)).isoformat(), (d + timedelta(days=4)).isoformat(), d.isoformat(), False
        d = _add_months(ref, int(sign * amt)); return (*_mspan(d.year, d.month), d.isoformat(), False)
    if amt == 0.5: d = _add_months(ref, sign * 6); return (*_mspan(d.year, d.month), d.isoformat(), False)
    y = ref.year + int(sign * amt); return f"{y:04d}-01-01", f"{y:04d}-12-31", _add_months(ref, int(sign * amt) * 12).isoformat(), False

def parse_session_date(raw) -> datetime | None:
    if raw is None or isinstance(raw, bool): return None
    if isinstance(raw, datetime): return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, date): return datetime(raw.year, raw.month, raw.day, tzinfo=timezone.utc)
    if isinstance(raw, (int, float)): return owner_datetime(raw).astimezone(timezone.utc) if math.isfinite(raw) else None
    s = str(raw).strip()
    if not s: return None
    if (m := _ISO_RE.search(s)) and (d := _safe_date(int(m[1]), int(m[2]), int(m[3]))):
        hh, mm, ss = int(m[4] or 0), int(m[5] or 0), int(m[6] or 0)
        tz = timezone.utc if not m[7] or m[7].upper() == "Z" else (_zone(m[7]) or timezone.utc)
        return datetime(d.year, d.month, d.day, hh, mm, ss, tzinfo=tz) if hh < 24 and mm < 60 and ss < 60 else None
    d = ((_safe_date(int(m[3]), _MONTHS[m[2].lower()], int(m[1])) if (m := _DMY_RE.search(s)) else None)
         or (_safe_date(int(m[3]), _MONTHS[m[1].lower()], int(m[2])) if (m := _MDY_RE.search(s)) else None)
         or (_safe_date(int(m[1]), int(m[2]), int(m[3])) if (m := _ZH_YMD_RE.search(s)) and m[3] else None))
    if not d: return None
    hh = mm = ss = 0
    if (tm := _TIME_RE.search(s)):
        hh, mm, ss, ap = int(tm[1]), int(tm[2]), int(tm[3] or 0), (tm[4] or "").lower()
        hh = hh + 12 if ap == "pm" and hh < 12 else (0 if ap == "am" and hh == 12 else hh)
    return datetime(d.year, d.month, d.day, hh, mm, ss, tzinfo=timezone.utc) if hh < 24 and mm < 60 and ss < 60 else None
def normalize_date_str(raw) -> str | None: return dt.date().isoformat() if (dt := parse_session_date(raw)) else None
def _ref_date(ref, tz=None) -> date | None:
    if ref is None or isinstance(ref, bool): return None
    z = tz if isinstance(tz, tzinfo) else (_zone(str(tz).strip()) if isinstance(tz, str) else None)
    if isinstance(ref, datetime): return ref.astimezone(z).date() if (z and ref.tzinfo) else ref.date()
    if isinstance(ref, date): return ref
    if isinstance(ref, (int, float)): return (owner_datetime(ref).astimezone(z) if z else owner_datetime(ref)).date() if math.isfinite(ref) else None
    dt = parse_session_date(ref)
    return (dt.astimezone(z) if (z and isinstance(ref, str) and ("T" in ref or "Z" in ref.upper())) else dt).date() if dt else None

def resolve_date_spans(text: str, ref_ts_or_iso, tz=None) -> list[dict]:
    if not isinstance(text, str) or not text: return []
    ref, raw_hits = _ref_date(ref_ts_or_iso, tz), []
    add = lambda sp, lo, hi, a, ex, rel: raw_hits.append({"start": lo, "end": hi, "anchor": a, "exact": ex, "relative": rel, "span": sp, "raw": text[sp[0]:sp[1]]})
    for rx, fn in ((_ISO_RE, lambda m: _safe_date(int(m[1]), int(m[2]), int(m[3]))), (_DMY_RE, lambda m: _safe_date(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))), (_MDY_RE, lambda m: _safe_date(int(m[3]), _MONTHS[m[1].lower()], int(m[2])))):
        for m in rx.finditer(text):
            if (d := fn(m)): s = d.isoformat(); add(m.span(), s, s, s, True, False)
    for m in _MY_RE.finditer(text): lo, hi = _mspan(int(m[2]), _MONTHS[m[1].lower()]); add(m.span(), lo, hi, lo, False, False)
    for m in _ZH_YMD_RE.finditer(text):
        y, mo = int(m[1]), int(m[2])
        if m[3] and (d := _safe_date(y, mo, int(m[3]))): s = d.isoformat(); add(m.span(), s, s, s, True, False)
        elif not m[3] and 1 <= mo <= 12: lo, hi = _mspan(y, mo); add(m.span(), lo, hi, lo, False, False)
    for m in _YEAR_RE.finditer(text): y = int(m[1] or m[2]); add(m.span(), f"{y:04d}-01-01", f"{y:04d}-12-31", f"{y:04d}-01-01", False, False)
    if ref is not None:
        mon = ref - timedelta(days=ref.weekday())
        for m in _REL_DAY_RE.finditer(text): d = (ref + timedelta(days=_DAY_MAP[re.sub(r"\s+", " ", (m[1] or m[2]).lower())])).isoformat(); add(m.span(), d, d, d, True, True)
        for m in _EN_OFF_RE.finditer(text):
            tok = m[1].lower().split()[0]; amt = float(tok) if tok.isdigit() else _EN_NUM.get(tok, 0)
            if 0 < amt <= 100: add(m.span(), *_shift_span(ref, m[2].lower(), amt, -1 if m[3].lower() in ("ago", "earlier", "before") else 1), True)
        for m in _EN_SH_RE.finditer(text):
            mod, u = m[1].lower(), m[2].lower(); sh = -1 if mod in ("last", "previous") else (1 if mod in ("next", "following") else 0)
            if u in _WD_EN: wd = _WD_EN[u]; d = (ref - timedelta(days=(ref.weekday() - wd) % 7 or 7) if sh < 0 else (ref + timedelta(days=(wd - ref.weekday()) % 7 or 7) if sh > 0 else mon + timedelta(days=wd))).isoformat(); add(m.span(), d, d, d, True, True)
            else: add(m.span(), *_period_span(ref, u, sh), True)
        for m in _ZH_OFF_RE.finditer(text):
            amt = 0.5 if m[1] == "半" else _number(m[1])
            if 0 < amt <= 100: add(m.span(), *_shift_span(ref, m[2], amt, -1 if m[3] == "前" else 1), True)
        for m in _ZH_SH_RE.finditer(text):
            if m[5]: add(m.span(), *_period_span(ref, "year", {"前年": -2, "去年": -1, "今年": 0, "明年": 1, "后年": 2}[m[5]]), True)
            else:
                sh = {"上上": -2, "上": -1, "这": 0, "本": 0, "下": 1, "下下": 2}[m[1]]
                if m[3]: d = (mon + timedelta(days=7 * sh + _WD_ZH[m[3]])).isoformat(); add(m.span(), d, d, d, True, True)
                else: add(m.span(), *_period_span(ref, "month" if m[4] else "week", sh), True)
    kept = []
    for h in sorted(raw_hits, key=lambda x: (-(x["span"][1] - x["span"][0]), x["span"][0])):
        if not any(h["span"][0] < k["span"][1] and h["span"][1] > k["span"][0] for k in kept): kept.append(h)
    return sorted(kept, key=lambda x: x["span"][0])
def anchor_view(text: str, ref_ts_or_iso, tz=None) -> str:
    if not isinstance(text, str) or not text or _PROMPT_META_RE.search(text) or any(m[0].lower() != "fiction" or _FICTION_WRITE_RE.search(text) for m in FICTION.finditer(text)): return text
    spans = [s for s in resolve_date_spans(text, ref_ts_or_iso, tz) if s["relative"]]
    if not spans: return text
    quoted, out, pos = [m.span() for m in _QUOTED_RE.finditer(text)], [], 0
    for s in spans:
        lo, hi, sl, sh = *s["span"], s["start"], s["end"]
        if any(ql <= lo and hi <= qh for ql, qh in quoted) or _ANCHORED_RE.match(text[hi:]): continue
        a = s["anchor"] if s["exact"] else (sl[:4] if sl[4:] == "-01-01" and sh == sl[:4] + "-12-31" else (sl[:7] if sl[7:] == "-01" and sh == _mspan(int(sl[:4]), int(sl[5:7]))[1] else s["anchor"]))
        out.append(text[pos:hi] + (" (=" if s["exact"] else " (~") + a + ")"); pos = hi
    return "".join(out) + text[pos:] if out else text
def temporal_overlap(q_spans, item_spans) -> float:
    if not q_spans or not item_spans: return 0.0
    bounds = lambda sp: (date.fromisoformat(sp["start"]), date.fromisoformat(sp["end"])) if isinstance(sp, dict) else (date.fromisoformat(sp[0]), date.fromisoformat(sp[1]))
    q_b, i_b, total = [bounds(s) for s in q_spans], [bounds(s) for s in item_spans], 0.0
    for ql, qh in q_b:
        best, qd = 0.0, max(1, (qh - ql).days + 1)
        for il, ih in i_b:
            lo, hi = max(ql, il), min(qh, ih)
            if lo <= hi:
                ov = (hi - lo).days + 1; best = max(best, 0.6 * (ov / min(qd, max(1, (ih - il).days + 1))) + 0.4 * (ov / max(1, (max(qh, ih) - min(ql, il)).days + 1)))
        total += best
    return min(1.0, total / len(q_b))
