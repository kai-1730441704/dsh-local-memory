"""C1 two-route ranking. Inputs have already passed row visibility checks."""
import re
import time
from contextvars import ContextVar
from .core import text as core_text
from .retrieval_index import search_clean_fts, FILLER, EN_STOP

PROFILES = ("v2_safe", "c1_shadow", "c1_live")
# Only local test code can attach an observer, never via RPC.
audit = ContextVar("c1_audit", default=None)
weight = ContextVar("c1_weight", default=.80)
TOKEN = re.compile(r"[a-z0-9_]+(?:[.:/\\-][a-z0-9_]+)*", re.I)
QUOTED = re.compile(r'''[“「『‘"'\x60]([^”」』’"'\x60\r\n]{1,80})[”」』’"'\x60]''')
STOP = set("the and for from which what you that this with when where how was not are why can any his her have".split())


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


def lexical_scores(conn, query, aliases):
    direct = search_clean_fts(conn, query, precise=True)
    if aliases:
        extra = search_clean_fts(conn, " ".join(aliases), 40, precise=True)
        for cid, score in extra.items():
            direct[cid] = direct.get(cid, 0) + .12 * score
    return dict(sorted(direct.items(), key=lambda p: (-p[1], p[0]))[:90])


def successors(conn, ids, query):
    """Only outgoing edges of original seeds. Match obsolete identifiers even after retirement."""
    marks = ",".join("?" for _ in ids) or "NULL"
    pairs = conn.execute(f"""SELECT src_id,dst_id FROM edges WHERE type='supersedes'
        AND src_id IN ({marks})
        UNION SELECT a.id,b.id FROM supersession_links s
        JOIN chunks a ON a.mem_id=s.old_mem_id JOIN chunks b ON b.mem_id=s.new_mem_id
        WHERE a.id IN ({marks}) LIMIT 128""", (*ids, *ids)).fetchall()
    found = {}
    for old, new in pairs:
        found.setdefault(new, set()).add(old)
    for key, cid in conn.execute("""SELECT old_identifier,c.id FROM supersession_links s
            JOIN chunks c ON c.mem_id=s.new_mem_id WHERE length(old_identifier) BETWEEN 2 AND 128
            AND instr(lower(?),lower(old_identifier))>0 AND c.status='live' LIMIT 32""", (query,)):
        if core_text.literal_pattern(core_text.normalize(key)).search(core_text.normalize(query)):
            found.setdefault(cid, set())
    return found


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


def passage(raw, cue, corpus, limit):
    """Extract verbatim clauses, with independent weight for rare query terms.

    Keep original order and mark gaps. Only the reranker sees this shorter
    view. The delivery window and all exposure checks use the source text.
    """
    if limit <= 0:
        return ""
    if len(raw)<=limit:
        return raw
    orig_limit = limit
    terms = {w[i:i+2] for w in re.findall(r"[\u3400-\u9fff]{2,}",cue)
             for i in range(len(w)-1) if w[i:i+2] not in FILLER}
    terms.update(w.lower() for w in TOKEN.findall(cue) if len(w)>1 and w.lower() not in EN_STOP)
    weights = {t:(1+int(cue.lower().count(t)>1))/(1+sum(t in doc for doc in corpus)) for t in sorted(terms)}
    weights.update({w.lower():4 for w in literals(cue)})
    weights.update({m[1].lower():4 for m in QUOTED.finditer(cue)})
    quantitative = re.search(r"多少|几|数值|比例|大小|[0-9%]",cue)
    parts = re.split(r"(?:[\r\n]+|(?<=[。；！？])\s*)",raw)
    scored = []
    for idx,part in enumerate(parts):
        part=part.strip()
        if not part:continue
        lower = part.lower()
        score = sum(w*min(3,lower.count(t)) for t,w in weights.items() if t in lower)
        if not score:continue
        if quantitative and re.search(r"\d",part):
            score *= 2
        if len(part)>limit:
            start=dense_span(part,cue,limit,corpus) or 0
            part=part[start:start+limit]
        scored.append((score,idx,part))
    selected = {}
    for score,idx,part in sorted(scored,key=lambda a:(-a[0],a[1])):
        if len(part)<=limit:
            selected[idx]=part
            limit-=len(part)+3
            # A matching clause may introduce a formula on its own line.
            # Prefer the actual value to unrelated surrounding prose.
            if quantitative and idx+1<len(parts) and idx+1 not in selected:
                value=parts[idx+1].strip()
                if len(value)<=limit and re.search(r"\b\w+\s*=\s*[-+]?\d",value):
                    selected[idx+1]=value
                    limit-=len(value)+3
    centers = [idx for _,idx,_ in scored if idx in selected]
    step = 1
    while limit >= 36 and centers:
        before = limit
        for idx in centers:
            for near in (idx+step,idx-step):
                if limit >= 36 and 0<=near<len(parts) and near not in selected and len(parts[near])<=limit:
                    selected[near]=parts[near]
                    limit-=len(parts[near])+3
        if limit == before:
            break
        step += 1
    out = " … ".join(selected[i] for i in sorted(selected)) if selected else raw[:orig_limit]
    anchors = list(dict.fromkeys(t.lower() for t in literals(cue)
                                 if len(t)<=orig_limit and t.lower() in raw.lower()))
    if not anchors or all(t in out.lower() for t in anchors):
        return out

    pos = dense_span(raw,cue,orig_limit,corpus)
    best = raw[pos:pos+orig_limit] if pos is not None else out
    if all(t in best.lower() for t in anchors):
        return best
    # Distant entities can share a reranker input as verbatim spans.
    room = orig_limit - 3*(len(anchors)-1)
    if room < sum(map(len,anchors)):
        return best
    extra = (room-sum(map(len,anchors)))//len(anchors)
    spans = []
    for term in anchors:
        offset = raw.lower().index(term)
        start = max(0,min(offset-extra//3,len(raw)-len(term)-extra))
        spans.append((start,start+len(term)+extra))
    merged = []
    for lo,hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0],max(hi,merged[-1][1]))
        else:
            merged.append((lo,hi))
    return " … ".join(raw[lo:hi] for lo,hi in merged)


def focus(item, cue, patterns, limit, corpus=None):
    raw = item["text"]
    start = dense_span(raw,cue,limit,corpus) if len(raw)>limit else None
    if start is not None:
        text = raw[start:start+limit]
        window = dict(start=start, end=start+limit, offset_unit="codepoint", excerpt=True)
    else:
        text, window = core_text.focus_window(raw, patterns, limit=limit)
    if item.get("window",{}).get("excerpt"):
        window["excerpt"] = True
    for label in dict.fromkeys(re.findall(r"\[(?:假设|引用)\]", raw, re.I)):
        if label not in text:
            text = label+" "+text
    item.update(text=text, window=window, tokens=core_text.est_tokens(len(text)))


def conflicts(a, b, links):
    if a is b or a.get("kind") == b.get("kind"):
        return False
    if a["chunk_id"] in links.get(b["chunk_id"], ()) or b["chunk_id"] in links.get(a["chunk_id"], ()):
        return True
    subject = (a.get("subject") or "").strip().casefold()
    return bool(subject and subject == (b.get("subject") or "").strip().casefold()
                and a.get("zone") == b.get("zone"))


def conflict_order(ordered, links):
    """Reassign only the positions of competing answers, retaining other priorities."""
    rows = list(ordered)
    for correction in ordered:
        if correction.get("kind") != "correction":
            continue
        indices = [i for i, x in enumerate(rows) if x is correction or conflicts(correction, x, links)]
        ranked = sorted((rows[i] for i in indices), key=lambda x: (-x["final"], x is not correction))
        for i, x in zip(indices, ranked):
            rows[i] = x
    return rows


def fuse(item, w=.80):
    rr = item["rr"]
    bonus = .05 if item.get("conflicting_correction") and rr >= .35 else 0
    raw = (w*rr + (1-w)*item["base"] + bonus) * (.88 + .12*item["strength"])
    item["raw_final"] = raw * (.75 if item.get("superseded") else 1.)
    item["final"] = item["raw_final"]


def choose(candidates, successors, limit, preferred):
    rows = {x["chunk_id"]:x for x in candidates if not shell(x["text"])}
    for key in ("vec_rank", "fts_rank"):
        route = sorted((x for x in rows.values() if x.get(key)), key=lambda x:x[key])
        for i,x in enumerate(route,1):
            x[key] = i
    replaced = {old for new, prior in successors.items() if new in rows for old in prior}
    for cid, x in rows.items():
        x["base"] = 13*sum(w/(12+x[k]) for w,k in ((.65,"vec_rank"),(.35,"fts_rank")) if x.get(k))
        x["superseded"] = cid in replaced
        x["final"] = x["base"]
    ranked = sorted(rows.values(), key=lambda x:(-x["base"],x["chunk_id"]))
    reserved = [x for x in ranked if min(x.get("vec_rank") or 99,x.get("fts_rank") or 99)<=3]
    linked = [rows[k] for k in successors if k in rows]
    special = [rows[preferred]] if preferred in rows else []
    selected = list({x["chunk_id"]:x for x in reserved+special+linked+ranked}.values())[:limit]
    return sorted(selected, key=lambda x:(-x["base"],x["chunk_id"]))


def rerank(candidates, *, query, cue, purpose, patterns, level, reranker, model,
           deadline, gate, successors, preferred, terms, top_k, budget, stitch, count_gray,
           cache_key=None, prewarm=None):
    from .retrieval import degraded_admit
    size, width = (16,448) if purpose == "active" else ((8,320) if level=="L1" else (10,384))
    pool = choose(candidates, successors, size, preferred)
    observe = audit.get()
    if observe:
        observe("full", pool)
    for x in pool:
        stitch(x)
        # Preserve the entire short block for rendering. Token budget is applied after grading.
        focus(x, cue, patterns, 900)
    if observe:
        observe("focus", pool)
    meta = dict(rerank_model_used=None, rerank_fallback=None, rerank_ms=0., rerank_prep_ms=0., level=level)
    if reranker and model and pool and deadline-time.monotonic() > .08:
        prep_start = time.monotonic()
        try:
            docs,views,centers = [],[],[]
            def cost(t):
                return .32*len(t) + .52*len(re.findall(r"[^\x00-\x7f]",t))
            template = 75 + cost(cue)
            corpus = [x["text"].lower() for x in pool]
            for x in pool:
                view = dict(x)
                heading = x["heading_full"] or x["subject"] or ""
                leaf = heading.rsplit(" > ",1)[-1].strip()
                if leaf and (x["text"].startswith((leaf+" ",leaf+"\n")) or
                             re.sub(r"[\s*_\x60]", "", leaf) in re.sub(r"[\s*_\x60]", "", x["text"])):
                    heading = heading.rpartition(" > ")[0]
                title = core_text.demark_heading(re.sub(r"[（(]\d{4}-\d\d-\d\d[^)）]*[)）]", "", heading))
                title = title[:24]+" … "+title[-21:] if len(title)>48 else title
                # Reserve template, cue and heading tokens. The tokenizer in
                # the service supplies the final limit for atypical scripts.
                free = width - template - cost(title)
                if purpose == "auto":
                    # A single verbose passage sets the padded length of the
                    # whole batch. Score the densest local evidence separately
                    # from the larger window delivered to the caller.
                    free = min(free, (144 if x["base"] >= .64 else 72) - cost(title))
                ratio = cost(x["text"]) / max(1,len(x["text"]))
                room = max(0, min(int(free/max(.4,ratio)), int(1.85*width)))
                view["text"] = passage(x["text"],cue,corpus,room)
                if leaf and leaf not in view["text"] and leaf not in title and leaf in x["text"]:
                    title = (title+" "+leaf[:32]).strip()
                # Preserve topic labels from the retrieved section. Only use
                # terms actually present in the section or its own title.
                doc = (title+"\n"+view["text"]).lower()
                matched = set()
                for phrase in re.findall(r"[\u3400-\u9fff]{2,}|[a-z0-9_./:\\-]+(?: [a-z0-9_./:\\-]+)*",cue.lower()):
                    if phrase.isascii():
                        if phrase in doc and phrase not in EN_STOP and len(phrase)>1:matched.add(phrase)
                        continue
                    for off in range(len(phrase)-1):
                        term=phrase[off:off+2]
                        if term not in doc or term in FILLER:continue
                        while off+len(term)<len(phrase) and phrase[off:off+len(term)+1] in doc:
                            term=phrase[off:off+len(term)+1]
                        matched.add(term)
                keywords = []
                for t in sorted(matched,key=lambda t:(-len(t),cue.lower().find(t),t)):
                    if len(keywords)<4 and not any(t.lower() in other.lower() for other in keywords):
                        keywords.append(t)
                if keywords:
                    title = ("关键词："+"、".join(keywords)+"\n"+title).strip()
                if x["source"].endswith(".md"):
                    source = x["source"].rsplit("/",1)[-1][:-3]
                    if source and source not in title+view["text"]:
                        title = ("["+source[:32]+"] "+title).strip()
                while room > 0 and cost(view["text"]) > free:
                    room = max(0, min(room-1, int(room*free/cost(view["text"]))))
                    view["text"] = passage(x["text"],cue,corpus,room)
                while title and cost(title+"\n"+view["text"]) > width-template:
                    title = title[:-1]
                views.append(view)
                docs.append((title+"\n" if title else "")+view["text"])
                radius = min(50,len(view["text"])//2)
                point = dense_span(view["text"],cue,2*radius) if radius and len(view["text"])>2*radius else None
                centers.append(0 if point is None else max(0,len(docs[-1])-len(view["text"]))+point+radius)
            from .retrieval import SupervisedReranker, score_documents
            opts = {"centers":centers} if isinstance(reranker,SupervisedReranker) else {}
            score_start = time.monotonic()
            meta["rerank_prep_ms"] = round((score_start - prep_start) * 1000, 2)
            try:
                result = score_documents(reranker, cue, docs, cache_key=cache_key, prewarm=prewarm,
                                         metadata=meta, model=model, max_length=width, deadline=deadline-.02, **opts)
            finally:
                meta["rerank_ms"] = round((time.monotonic() - score_start) * 1000, 2)
            if observe:
                for view,doc,(lo,hi) in zip(views,docs,result.get("document_spans",[])):
                    body_start = len(doc)-len(view["text"])
                    view["text"] = doc[max(body_start,lo):hi]
                observe("rr_window",views)
            if len(result["scores"]) != len(pool) or not all(0<=s<=1 for s in result["scores"]):
                raise core_text.BackendUnavailable("invalid_scores")
            for x, rr in zip(pool, result["scores"]):
                x["rr"] = rr
                x["conflicting_correction"] = x["kind"] == "correction" and any(conflicts(x, y, successors) for y in pool)
                fuse(x, weight.get())
            meta["rerank_model_used"] = result["model_used"]
        except TimeoutError:
            meta["rerank_fallback"] = "rerank_timeout"
        except core_text.BackendUnavailable as exc:
            meta["rerank_fallback"] = str(exc) or "rerank_unavailable"
    eligible = [x for x in pool if x["text"] and gate(x)]
    if meta["rerank_model_used"]:
        best = max((x["rr"] for x in eligible),default=0)
        for x in eligible:
            x["rr_evidence"] = dict(best=best, pool_size=len(eligible),
                best_other_source=max((o["rr"] for o in eligible if o["source"]!=x["source"]), default=0),
                has_pending_correction=any(o["kind"]=="correction" and o["rr"]>=.50 and conflicts(x, o, successors) for o in eligible))
        if observe:
            observe("ranked",sorted(eligible,key=lambda x:-x["final"]))
        if count_gray:
            meta["gray_count"] = sum(.18<=x["rr"]<.25 for x in eligible)
        ordinary = best >= (.20 if purpose=="active" else .25)
        keep = [x for x in eligible if ordinary and x["rr"]>=.20]
        verified = [x for x in eligible if x["rr"]>=.13 and (x.get("fts_rank") or 99)<=3
                    and literal_hit(query,x["text"])]
        if verified:
            x = max(verified,key=lambda x:x["final"])
            x["literal_track"] = True
            if x not in keep:
                keep.append(x)
    else:
        level = meta["level"] = "L3" if level=="L3" else "L2"
        for x in eligible:
            x["rr"] = None
        top = {x["chunk_id"] for x in eligible if (x.get("vec_rank") or 99)<=10}
        keep = [x for x in eligible if literal_hit(query,x["text"]) or
                level=="L2" and degraded_admit(x,query,level,top,terms,strict=True)]
        top_k = min(top_k,2)
    # Avoid letting a recent, similarly worded record displace an exact identifier.
    # Only break close ties within already authorized, reranked survivors.
    identifiers = {t.lower() for t in literals(query) if len(t)>=4 and re.search("[a-z]",t,re.I)
                   and re.search("[0-9]",t)}
    def exact_subject(x):
        return (identifiers and x.get("fts_rank")==1 and not x.get("superseded")
                and x.get("retention_tier")=="L_long" and x.get("rr") is not None
                and x["rr"]>=max(.35,best-.12)
                and identifiers <= set(TOKEN.findall(x["subject"].lower()))
                and identifiers <= set(TOKEN.findall(x["text"].lower())))
    picked, used = [], 0
    ordered = sorted(keep, key=lambda x: (x["chunk_id"] != preferred, not exact_subject(x),
                                          -x["final"], x["chunk_id"]))
    for x in conflict_order(ordered, successors):
        if len(picked) >= min(3,top_k):
            break
        if budget and used+x["tokens"]>budget:
            room = int((budget-used)/.67)
            if room<64:
                continue
            focus(x,cue,patterns,room)
            if not x["text"] or ((x.get("literal_track") or level=="L3") and not literal_hit(query,x["text"])):
                continue
        used += x["tokens"]
        picked.append(x)
    return picked, meta

