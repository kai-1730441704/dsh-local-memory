"""Literal matching, passage windows and model-facing rerank documents."""
import json
import math
import re
from pathlib import Path

from . import bitemporal
from . import retrieval_index as shadow
from ._contracts import markers_py
from .c1_query import STOP, TOKEN
from .core import text as core_text
from .policy_tuning import owner_datetime

EN_STOP = shadow.EN_STOP
FILLER = shadow.FILLER
QUOTED = re.compile(r'''[“「『‘"'\x60]([^”」』’"'\x60\r\n]{1,80})[”」』’"'\x60]''')
_PAREN_HEADER_RE = re.compile(r"[（(]([^)）]{4,48})[)）]")
_CAPTION_RE = markers_py.CAPTION_TAG
_EN_ABBREV_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|No|Fig|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    r"|\b[A-Za-z]|[ap]\.m|e\.g|i\.e)\.$",
    re.I,
)
_INSTRUCT_TEXTS = json.loads(
    (Path(__file__).resolve().with_name("_contracts") / "rerank-instructs.json").read_text(encoding="utf-8")
)


def _extract_day(item):
    for field in (item.get("heading_full"), item.get("subject"), (item.get("text") or "")[:96]):
        if not field:
            continue
        for span in bitemporal.resolve_date_spans(str(field), None):
            if span.get("exact") and span.get("anchor"):
                return span["anchor"]
    obs = item.get("observed_at")
    if isinstance(obs, (int, float)) and math.isfinite(obs):
        try:
            return owner_datetime(float(obs)).strftime("%Y-%m-%d")
        except (OSError, OverflowError, ValueError):
            pass
    mtime = item.get("mtime")
    if isinstance(mtime, str):
        norm = bitemporal.normalize_date_str(mtime)
        if norm:
            return norm
    return ""


def _ref_for_anchor(item):
    for field in (item.get("heading_full"), item.get("subject"), (item.get("text") or "")[:110]):
        if not field:
            continue
        for m in _PAREN_HEADER_RE.finditer(field):
            norm = bitemporal.normalize_date_str(m.group(1))
            if norm:
                return norm
    obs = item.get("observed_at")
    if isinstance(obs, (int, float)) and math.isfinite(obs):
        return float(obs)
    mtime = item.get("mtime")
    if isinstance(mtime, str):
        norm = bitemporal.normalize_date_str(mtime)
        if norm:
            return norm
    return _extract_day(item) or None


def literals(query):
    quotes=list(QUOTED.finditer(query))
    for match in quotes:
        if len(match[1].strip()) >= 2:
            yield match[1].strip()
    query=QUOTED.sub(" ",query)
    for token in TOKEN.findall(query):
        if len(token) >= 2 and any(c.isalnum() for c in token) and token.lower() not in STOP and re.search(
                r"[\d_./:\\-]|[a-z][A-Z]|[A-Z]{2}", token):
            yield token


def literal_hit(query, text):
    body = core_text.normalize(re.sub(r"[①-⑳]", " ", text)).replace("\\", "/")
    for term in literals(query):
        s = core_text.normalize(term).replace("\\", "/")
        if s.isascii():
            if re.search(r"(?<![a-z0-9_.-])"+re.escape(s)+r"(?![a-z0-9_-]|\.[a-z0-9])", body):
                return True
        elif re.search((r"(?<![a-z0-9_])" if re.match("[a-z0-9_]", s) else "")
                       + re.escape(s) + (r"(?![a-z0-9_])" if re.search("[a-z0-9_]$", s) else ""), body):
            return True
    return False


def shell(text):
    return len(text.strip()) <= 40 and text.rstrip().endswith(("：", ":"))


def fragment_pair(left, right):
    """Only join a broken line, a continued enumeration, or a dependent clause."""
    end = left.rstrip()
    if shell(end) or end.endswith((",", "，", "、", "-", ":")):
        return True
    if end.endswith((";", "；")) and re.search(r"[①-⑳]",end) and re.search(r"[①-⑳]",right):
        return True
    if end.endswith(";") and end.count("```") % 2:
        # Continuation of a fenced listing broken at a statement boundary.
        return right.endswith(";") and bool(set(TOKEN.findall(right)) & set(TOKEN.findall(end)))
    return not end.endswith(("。","！","？",".","!","?")) and bool(
        re.search(r"(?:^|[ \n])[*_]*(?:但|而且|却|所以|否则|不过|因此)",right[:40]))


def dense_span(raw, cue, limit, corpus=None):
    """Sweep the legal start intervals of each hit. Count each term once."""
    text = re.sub(r"[①-⑳]", " ", raw).lower().replace("\\", "/")
    terms = {w[i:i+2]:1 for w in re.findall(r"[\u3400-\u9fff]{2,}",cue)
             for i in range(len(w)-1) if w[i:i+2] not in FILLER}
    terms.update({w.lower():1 for w in TOKEN.findall(cue) if len(w)>1 and w.lower() not in EN_STOP})
    terms.update({core_text.normalize(w).replace("\\","/"):4 for w in literals(cue)})
    if corpus:
        # Repeated query concepts and rare matches are more discriminative
        # than header boilerplate repeated throughout a document.
        for term in terms:
            df = sum(term in doc for doc in corpus)
            terms[term] *= (1 + int(cue.lower().count(term)>1)) / (1 + df)
        for m in QUOTED.finditer(cue):
            terms[m[1].lower()] = 4
    # A repeated generic word must not displace a quoted entity or identifier.
    anchors = {s.lower().replace("\\","/") for s in literals(cue)}
    terms.update({term:sum(terms.values())+1 for term in anchors if len(term)<=limit})
    events = {}
    last = len(raw)-limit
    for term, weight_ in terms.items():
        pattern = re.escape(term)
        if term.isascii():
            pattern = r"(?<![a-z0-9_.-])"+pattern+r"(?![a-z0-9_-]|\.[a-z0-9])"
        for match in re.finditer(pattern,text):
            lo, hi = max(0,match.end()-limit), min(last,match.start())
            if lo<=hi:
                for pos, delta in ((lo,1),(hi+1,-1)):
                    events.setdefault(pos,[]).append((term,delta,weight_,match.start()+match.end()))
    if not events:
        return None
    counts = {}
    score = mass = moment = 0
    best = None
    points = sorted(events)
    for i, start in enumerate(points[:-1]):
        for key, delta, value, center in events[start]:
            old = counts.get(key,0)
            counts[key] = old+delta
            score += value*(bool(old+delta)-bool(old))
            mass += delta*value
            moment += delta*value*center
        if mass:
            target = (moment/mass-limit)/2
            pos = min(points[i+1]-1,max(start,round(target)))
            best = max(best or (), (score,mass,-abs(pos-target),-pos))
    return -best[-1] if best else None


def _split_clauses(raw):
    out = []
    for chunk in re.split(r"(?:[\r\n]+|(?<=[。；！？])\s*|(?<=[!?])\s+(?=\S))", raw):
        chunk = chunk.strip()
        if not chunk:
            continue
        start = 0
        for m in re.finditer(r"(?<=\.)\s+(?=\S)", chunk):
            head = chunk[start:m.start()].rstrip()
            if _EN_ABBREV_RE.search(head):
                continue
            seg = chunk[start:m.start()].strip()
            if seg:
                out.append(seg)
            start = m.end()
        tail = chunk[start:].strip()
        if tail:
            out.append(tail)
    return out


def _last_caption(raw):
    match = None
    for m in _CAPTION_RE.finditer(raw):
        match = m
    return match


def _trim_caption(text, cap_budget):
    t = text.strip()
    if len(t) <= cap_budget:
        return t
    return t[:max(1, cap_budget - 2)].rstrip() + "…]"


def passage(raw, cue, corpus, limit):
    """Extract verbatim clauses, with independent weight for rare query terms.

    Keep original order and mark gaps. Only the reranker sees this shorter
    view. The delivery window and all exposure checks use the source text.
    """
    if limit <= 0:
        return ""
    if len(raw) <= limit:
        return raw
    orig_limit = limit
    pin = ""
    work_raw = raw
    cap_match = _last_caption(raw)
    if cap_match is not None:
        cap_budget = min(int(0.40 * orig_limit), 160)
        if cap_budget >= 16:
            pin = _trim_caption(cap_match.group(0), cap_budget)
            work_raw = (raw[:cap_match.start()] + " " + raw[cap_match.end():]).strip()
    body_limit = orig_limit - len(pin) - 1 if pin else orig_limit
    if body_limit <= 0:
        return pin[:orig_limit]
    limit = body_limit
    terms = {w[i:i+2] for w in re.findall(r"[\u3400-\u9fff]{2,}", cue)
             for i in range(len(w)-1) if w[i:i+2] not in FILLER}
    terms.update(w.lower() for w in TOKEN.findall(cue) if len(w) > 1 and w.lower() not in EN_STOP)
    weights = {t: (1 + int(cue.lower().count(t) > 1)) / (1 + sum(t in doc for doc in corpus)) for t in sorted(terms)}
    weights.update({w.lower(): 4 for w in literals(cue)})
    weights.update({m[1].lower(): 4 for m in QUOTED.finditer(cue)})
    quantitative = re.search(r"多少|几|数值|比例|大小|[0-9%]", cue)
    parts = _split_clauses(work_raw)
    scored = []
    for idx, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        lower = part.lower()
        score = sum(w * min(3, lower.count(t)) for t, w in weights.items() if t in lower)
        if not score:
            continue
        if quantitative and re.search(r"\d", part):
            score *= 2
        if len(part) > limit:
            start = dense_span(part, cue, limit, corpus) or 0
            part = part[start:start+limit]
        scored.append((score, idx, part))
    selected = {}
    for score, idx, part in sorted(scored, key=lambda a: (-a[0], a[1])):
        if len(part) <= limit:
            selected[idx] = part
            limit -= len(part) + 3
            # A matching clause may introduce a formula on its own line.
            # Prefer the actual value to unrelated surrounding prose.
            if quantitative and idx + 1 < len(parts) and idx + 1 not in selected:
                value = parts[idx + 1].strip()
                if len(value) <= limit and re.search(r"\b\w+\s*=\s*[-+]?\d", value):
                    selected[idx + 1] = value
                    limit -= len(value) + 3
    centers = [idx for _, idx, _ in scored if idx in selected]
    step = 1
    while limit >= 36 and centers:
        before = limit
        for idx in centers:
            for near in (idx + step, idx - step):
                if limit >= 36 and 0 <= near < len(parts) and near not in selected and len(parts[near]) <= limit:
                    selected[near] = parts[near]
                    limit -= len(parts[near]) + 3
        if limit == before:
            break
        step += 1
    if selected:
        body_out = " … ".join(selected[i] for i in sorted(selected))
    elif len(work_raw) <= body_limit:
        body_out = work_raw
    elif body_limit <= 6:
        body_out = work_raw[:body_limit]
    else:
        avail = body_limit - 3
        head_n = int(avail * 0.45)
        tail_n = avail - head_n
        body_out = work_raw[:head_n].rstrip() + " … " + work_raw[-tail_n:].lstrip()
    out = (body_out + " " + pin).strip() if pin else body_out
    anchors = list(dict.fromkeys(t.lower() for t in literals(cue)
                                 if len(t) <= orig_limit and t.lower() in raw.lower()))
    if not anchors or all(t in out.lower() for t in anchors):
        return out

    pos = dense_span(raw, cue, orig_limit, corpus)
    best = raw[pos:pos+orig_limit] if pos is not None else out
    if all(t in best.lower() for t in anchors):
        return best
    # Distant entities can share a reranker input as verbatim spans.
    room = orig_limit - 3 * (len(anchors) - 1)
    if room < sum(map(len, anchors)):
        return best
    extra = (room - sum(map(len, anchors))) // len(anchors)
    spans = []
    for term in anchors:
        offset = raw.lower().index(term)
        start = max(0, min(offset - extra // 3, len(raw) - len(term) - extra))
        spans.append((start, start + len(term) + extra))
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return " … ".join(raw[lo:hi] for lo, hi in merged)


def focus(item, cue, patterns, limit, corpus=None):
    raw = item["text"]
    start = dense_span(raw, cue, limit, corpus) if len(raw) > limit else None
    if start is not None:
        text = raw[start:start+limit]
        window = dict(start=start, end=start+limit, offset_unit="codepoint", excerpt=True)
    else:
        text, window = core_text.focus_window(raw, patterns, limit=limit)
    if len(raw) > limit:
        cap_match = _last_caption(raw)
        if cap_match is not None and cap_match.group(0) not in text:
            cap_budget = min(int(0.40 * limit), 160)
            if cap_budget >= 16 and limit - cap_budget - 1 >= 32:
                pin = _trim_caption(cap_match.group(0), cap_budget)
                body_limit = limit - len(pin) - 1
                work_raw = (raw[:cap_match.start()] + " " + raw[cap_match.end():]).strip()
                b_start = dense_span(work_raw, cue, body_limit, corpus) if len(work_raw) > body_limit else None
                if b_start is not None:
                    b_text = work_raw[b_start:b_start+body_limit]
                    window = dict(start=b_start, end=b_start+body_limit, offset_unit="codepoint", excerpt=True)
                else:
                    b_text, window = core_text.focus_window(work_raw, patterns, limit=body_limit)
                    window["excerpt"] = True
                text = (b_text.rstrip() + " " + pin).strip()
    if item.get("window", {}).get("excerpt"):
        window["excerpt"] = True
    for label in dict.fromkeys(re.findall(r"\[(?:假设|引用)\]", raw, re.I)):
        if label not in text:
            text = label + " " + text
    item.update(text=text, window=window, tokens=core_text.est_tokens(len(text)))


def build_rerank_docs(pool, *, cue, purpose, width, instruct_mode, passage):
    docs, views, centers = [], [], []
    def cost(t):
        return .32 * len(t) + .52 * len(re.findall(r"[^\x00-\x7f]", t))
    inst_text = _INSTRUCT_TEXTS.get(instruct_mode, _INSTRUCT_TEXTS["clue"])
    inst_delta = max(0.0, cost(inst_text) - cost(_INSTRUCT_TEXTS["clue"]))
    template = 75 + cost(cue) + inst_delta
    anchored_map = {}
    for x in pool:
        ref_d = _ref_for_anchor(x)
        anchored_map[x["chunk_id"]] = bitemporal.anchor_view(x["text"], ref_d) if ref_d is not None else x["text"]
    corpus = [anchored_map[x["chunk_id"]].lower() for x in pool]
    for x in pool:
        view = dict(x)
        src_text = anchored_map[x["chunk_id"]]
        heading = x["heading_full"] or x["subject"] or ""
        leaf = heading.rsplit(" > ", 1)[-1].strip()
        if leaf and (x["text"].startswith((leaf + " ", leaf + "\n")) or
                     re.sub(r"[\s*_\x60]", "", leaf) in re.sub(r"[\s*_\x60]", "", x["text"])):
            heading = heading.rpartition(" > ")[0]
        title = core_text.demark_heading(heading)
        title = title[:24] + " … " + title[-21:] if len(title) > 48 else title
        # Reserve template, cue and heading tokens. The tokenizer in
        # the service supplies the final limit for atypical scripts.
        free = width - template - cost(title)
        if purpose == "auto":
            # A single verbose passage sets the padded length of the
            # whole batch. Score the densest local evidence separately
            # from the larger window delivered to the caller.
            free = min(free, (144 if x["base"] >= .64 else 72) - cost(title))
        ratio = cost(src_text) / max(1, len(src_text))
        room = max(0, min(int(free / max(.4, ratio)), int(1.85 * width)))
        view["text"] = passage(src_text, cue, corpus, room)
        if leaf and leaf not in view["text"] and leaf not in title and leaf in x["text"]:
            title = (title + " " + leaf[:32]).strip()
        # Preserve CJK topic labels from the retrieved section. Skip prepending
        # synthetic keyword headers on pure-ASCII queries, where lexical-overlap
        # bait biases Qwen3-Reranker toward distractors (+3.4pp R@1 / +0.022 MRR).
        cue_has_han = bool(re.search(r"[\u3400-\u9fff]", cue))
        keywords = []
        if cue_has_han:
            doc = (title + "\n" + view["text"]).lower()
            matched = set()
            for phrase in re.findall(r"[\u3400-\u9fff]{2,}|[a-z0-9_./:\\-]+(?: [a-z0-9_./:\\-]+)*", cue.lower()):
                if phrase.isascii():
                    if phrase in doc and phrase not in EN_STOP and len(phrase) > 1:
                        matched.add(phrase)
                    continue
                for off in range(len(phrase) - 1):
                    term = phrase[off:off + 2]
                    if term not in doc or term in FILLER:
                        continue
                    while off + len(term) < len(phrase) and phrase[off:off + len(term) + 1] in doc:
                        term = phrase[off:off + len(term) + 1]
                    matched.add(term)
            for t in sorted(matched, key=lambda t: (-len(t), cue.lower().find(t), t)):
                if len(keywords) < 4 and not any(t.lower() in other.lower() for other in keywords):
                    keywords.append(t)
        base_title = title
        if x["source"].endswith(".md"):
            source = x["source"].rsplit("/", 1)[-1][:-3]
            if source and source not in base_title + view["text"]:
                base_title = ("[" + source[:32] + "] " + base_title).strip()
        def _join_title(kws):
            if not kws:
                return base_title
            return ("关键词：" + "、".join(kws) + "\n" + base_title).strip()
        while room > 0 and cost(view["text"]) > free:
            room = max(0, min(room - 1, int(room * free / cost(view["text"]))))
            view["text"] = passage(src_text, cue, corpus, room)
        kw_keep = list(keywords)
        title = _join_title(kw_keep)
        while kw_keep and cost(title + "\n" + view["text"]) > width - template:
            kw_keep.pop()
            title = _join_title(kw_keep)
        while title and cost(title + "\n" + view["text"]) > width - template:
            title = title[:-1]
        views.append(view)
        docs.append((title + "\n" if title else "") + view["text"])
        radius = min(50, len(view["text"]) // 2)
        point = dense_span(view["text"], cue, 2 * radius) if radius and len(view["text"]) > 2 * radius else None
        centers.append(0 if point is None else max(0, len(docs[-1]) - len(view["text"])) + point + radius)
    return docs, views, centers
