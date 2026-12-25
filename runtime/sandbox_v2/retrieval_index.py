"""Shadow routes. The triggers only enqueue keys and never call a UDF."""
import hashlib
import json
import os
import re
import sqlite3
import threading
import unicodedata
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .core import db as core_db, security, text as core_text
from .database_core import install_retrieval_triggers, install_shadow_schema, transaction
from .sandbox_guard import check_connection
from .migrations.statements import BACKENDS, CHUNK_UPDATE, CTX, RAW, SHADOW


EMBED_MODEL_SIG_KEY = "embed_model_sig"


def read_embed_model_sig(conn):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone():
        return None
    row = conn.execute("SELECT v FROM meta WHERE k=?", (EMBED_MODEL_SIG_KEY,)).fetchone()
    val = str(row[0]).strip() if row and row[0] is not None else ""
    return val or None


def record_embed_model_sig(conn, sig, *, overwrite=False):
    val = str(sig).strip() if sig else ""
    if not val:
        return
    if overwrite or not read_embed_model_sig(conn):
        conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (EMBED_MODEL_SIG_KEY, val))


def expected_embed_model_sig(model_asset_root=None, *, allow_default=False):
    if model_asset_root is None and not allow_default:
        return None
    from .model_supervisor import GGUF, MANIFEST, inspect_model_assets
    report = inspect_model_assets(model_asset_root)
    if not report.get("ok"):
        return None
    try:
        files = json.loads((Path(report["root"]) / MANIFEST).read_bytes()).get("files") or {}
        digest = files.get(GGUF)
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return digest.lower() if isinstance(digest, str) and len(digest) == 64 else None


def _embedder_model_sig(embedder, explicit=None):
    if explicit:
        return str(explicit).strip() or None
    sig = getattr(embedder, "model_sig", None)
    if isinstance(sig, str) and sig.strip():
        return sig.strip()
    sup = getattr(embedder, "supervisor", None)
    root = getattr(embedder, "model_asset_root", None) or getattr(sup, "model_asset_root", None)
    if root is not None:
        return expected_embed_model_sig(root)
    if sup is not None:
        env_root = (os.getenv("DSH_MEM_MODEL_ROOT") or "").strip() or None
        return expected_embed_model_sig(env_root, allow_default=True)
    return None


def inspect_index_health(conn, *, expected_model_sig=None):
    """Inspect one read snapshot, including the change feed used to populate ram_block."""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    live = (conn.execute("SELECT count(*) FROM chunks WHERE status='live'").fetchone()[0]
            if "chunks" in tables else 0)
    source_tables = {"chunks", "memories", "memory_dynamics"}
    required = source_tables | {"meta", "clean_fts", "vector_exclusions", "vector_dirty", "cfts_dirty",
                                "vector_changes", "vectors", "retrieval_features", "vector_inputs"}
    missing = sorted(required - tables)

    def ids(table, column):
        return {r[0] for r in conn.execute(f"SELECT {column} FROM {table}")} if table in tables else set()
    fts = ids("clean_fts", "rowid")
    eligible = ({r[0] for r in conn.execute("SELECT c.id " + _LIVE_SOURCE)}
                if source_tables <= tables else set())
    excluded = ids("vector_exclusions", "chunk_id")
    expected = eligible - excluded
    dirty = len(ids("cfts_dirty", "chunk_id"))
    lexical = bool(eligible and fts == eligible == ids("retrieval_features", "chunk_id")
                   and excluded <= eligible and not dirty)
    report = dict(liveChunks=live, eligibleChunks=len(eligible), clean_fts=len(fts),
                  excluded=len(excluded), expectedVectors=len(expected), missingTables=missing,
                  cleanFtsReady=lexical, dirtyFts=dirty)
    features = {}
    if not missing:
        cursor = conn.cursor()
        cursor.row_factory = sqlite3.Row
        features = {r["chunk_id"]: r for r in cursor.execute("SELECT * FROM retrieval_features")}
    for profile, backend in (("c1_live", CTX), ("v2_safe", RAW)):
        present, usable = set(), set()
        if missing and "vectors" in tables:
            present = {r[0] for r in conn.execute("SELECT chunk_id FROM vectors WHERE backend=?", (backend,))}
        elif not missing:
            for cid, dim, blob, seq, digest, stale in conn.execute("""
                SELECT v.chunk_id,v.dim,v.vec,x.seq,i.input_hash,d.chunk_id FROM vectors v
                LEFT JOIN vector_changes x USING(chunk_id,backend)
                LEFT JOIN vector_inputs i USING(chunk_id,backend)
                LEFT JOIN vector_dirty d USING(chunk_id,backend) WHERE v.backend=?""", (backend,)):
                present.add(cid)
                if (stale is None and seq and cid in expected and cid in features
                        and digest == _hash(vector_text(features[cid], backend, conn)) and dim == 1024
                        and isinstance(blob, bytes) and len(blob) == dim * 4):
                    vec = np.frombuffer(blob, dtype="<f4")
                    norm = np.linalg.norm(vec)
                    if np.isfinite(norm) and norm > 0:
                        usable.add(cid)
        ready = bool(lexical and expected and expected == present == usable and
                     conn.execute("SELECT 1 FROM meta WHERE k='shadow_id' AND v<>''").fetchone())
        report[profile] = dict(backend=backend, rows=len(present), usable=len(expected & usable),
                               missing=len(expected - present), extra=len(present - expected),
                               invalid=len(present - usable), ready=ready)
    stored_sig = read_embed_model_sig(conn) if "meta" in tables else None
    mismatch = bool(expected_model_sig and stored_sig and stored_sig != expected_model_sig)
    report["storedModelSig"] = stored_sig
    report["modelSigMismatch"] = mismatch
    report["ready"] = report["c1_live"]["ready"] and report["v2_safe"]["ready"] and not mismatch
    return report


_TABLES = "\n".join(SHADOW)


def depend(conn, kind, ident, target, target_id):
    if ident not in (None, "") and target_id not in (None, ""):
        conn.execute("INSERT OR IGNORE INTO retrieval_dependencies(source_kind,source_id,target_kind,target_id)"
                     " VALUES(?,?,?,?)", (kind,str(ident),target,str(target_id)))


def _hash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def _clean(value):
    text = unicodedata.normalize("NFKC", value or "")
    text = re.sub(r"(?m)^\s*(?:\[\d+\]|#{1,6}\s+)", "", text)
    return core_text.norm_ws(text.replace("**","").replace(chr(96),""))


ASCII = re.compile(r"[a-z0-9]+(?:[._:/\\-][a-z0-9]+)*", re.I | re.ASCII)
FILLER = frozenset("""之前 怎么 什么 如何 为什么 为什 是什 哪个 哪些 现在 记得 那个 你的 我们 时候
一下 多少 可以 还是 那些 这次 那次 上次 一个 一下 哪种 之前 么样 是不 不是 这个 没有 还有
到底 哪儿 我的 咱们 当时 说的 的是 哪一 用的 怎么 应该 哪天 里的 过的 里面 你说 我说 说过
问题 那个 那么 这是 那是 这样 那样 好的 觉得 就是 有点 要不 能不 不能""".split())
EN_STOP = frozenset("""a an of in it if as do or to i be is am are have has any that was can for you what
the and which when how where from did does with not this his her why there should my our your about""".split())


def _terms(text):
    text = text.casefold().replace("\\", "/")
    for token in ASCII.findall(text):
        yield token
        if not token.isalnum():
            yield from re.findall("[a-z0-9]+", token)
    for word in re.findall(r"[\u3400-\u9fff]+", text):
        yield from word
        for i in range(len(word)-1):
            yield word[i:i+2]


def _tokens(text):
    return [t.encode().hex() for t in _terms(text)]


def search_clean_fts(conn, query, limit=90, *, precise=False):
    query = _clean(query)[:2048].replace("\\", "/").casefold()
    words = list(dict.fromkeys(_terms(query)))
    exact = []
    if precise:
        words = [t for t in words if t not in FILLER and t not in EN_STOP and
                 (len(t)>1 or t.isascii() and t.isdigit())]
        for term in dict.fromkeys(ASCII.findall(query)):
            if len(term)>=2 and term not in EN_STOP:
                exact.append((re.compile(r"(?<![a-z0-9_.-])"+re.escape(term)+r"(?![a-z0-9_-]|\.[a-z0-9])"), 4.))
        for phrase in re.findall(r"""[“「『‘"']([^”」』’"'\r\n]{2,80})[”」』’"']""",query):
            exact.append((re.compile(re.escape(phrase)), 8.))
    if not words:
        return {}
    n = max(0,min(int(limit),200))
    rows = conn.execute("""SELECT rowid,bm25(clean_fts,1.0,2.0,0.5) AS score FROM clean_fts
                        WHERE clean_fts MATCH ? AND NOT EXISTS (SELECT 1 FROM vector_exclusions e
                        WHERE e.chunk_id=clean_fts.rowid) ORDER BY score,rowid LIMIT ?""",
                        (" OR ".join(t.encode().hex() for t in words[:256]), 200 if exact else n))
    scores = {cid:-score for cid,score in rows}
    if exact and scores:
        marks = ",".join("?" for _ in scores)
        for cid,title,body in conn.execute(f"""SELECT chunk_id,title_clean,body_clean FROM retrieval_features
                                             WHERE chunk_id IN ({marks})""", tuple(scores)):
            hay = (title+"\n"+body).casefold().replace("\\", "/")
            scores[cid] += sum(bonus for pattern,bonus in exact[:24] if pattern.search(hay))
        scores = dict(sorted(scores.items(),key=lambda x:(-x[1],x[0]))[:n])
    return scores


_LIVE_SOURCE = """FROM chunks c
 LEFT JOIN memories m ON c.mem_id=m.id LEFT JOIN memory_dynamics d ON m.id=d.mem_id
 WHERE c.status='live' AND c.source NOT LIKE 'skills/%'
 AND (c.mem_id IS NULL OR m.status='live') AND coalesce(d.quarantine_state,'none')='none'"""


_SOURCE = """SELECT c.*,m.kind AS mem_kind,m.zone AS mem_zone,m.privacy AS mem_privacy,
 m.subject AS subject,m.meta AS extra,m.updated_at AS edited """ + _LIVE_SOURCE + " AND c.id=?"


def _features(row):
    from .retrieval import effective_zone
    body = _clean(re.sub(r"([①-⑳])(?=[0-9])",r"\1 ",row["text"]))
    title = _clean(row["heading_full"] or row["heading"] or row["subject"])
    title = core_text.demark_heading(re.sub(r"\[\d+\]", "", title))
    stem = row["source"].replace("\\","/").rsplit("/",1)[-1].rsplit(".",1)[0]
    stem = _clean(re.sub(r"\[\d+\]", "", stem))
    if stem and not stem.isdecimal() and not security.contains_credential(row["source"], stem):
        title = f"[{stem}] {title}".rstrip()
    try:
        meta = json.loads(row["extra"] or "{}")
        keywords = meta.get("keywords", []) if isinstance(meta,dict) else []
    except ValueError:
        keywords = []
    keywords = " ".join(map(str, keywords)) if isinstance(keywords,list) else str(keywords)
    keywords = _clean(" ".join((keywords, row["index_heading"] or "", row["subject"] or "")))
    zone = {"work":"工作","private":"私密","daily":"日常","global":"通用"}[effective_zone(row)]
    kind = row["mem_kind"] or core_text.source_kind_of(row["source"])
    label = zone + " · " + {"fact":"事实","correction":"纠正","boundary":"边界","ref":"参考文档",
             "howto":"操作指南","preference":"偏好","episode":"经历","relation":"关系","state":"状态",
             "hot":"热层"}.get(kind, kind or "文档")
    stamp = row["edited"] or row["mtime"] or row["created_at"] or ""
    return (row["id"],row["mem_id"],title,body,keywords,label,
            _hash(json.dumps([title,body,keywords,label])),stamp)


def _drop_vectors(conn, cid):
    for table in ("vectors","vector_inputs","vector_dirty"):
        conn.execute(f"DELETE FROM {table} WHERE chunk_id=? AND backend IN (?,?)", (cid,*BACKENDS))


def sync_clean_fts_incremental(conn):
    from .privacy_guard import permanently_forgotten
    from . import retrieval
    with transaction(conn):
        ids = [r[0] for r in conn.execute("SELECT chunk_id FROM cfts_dirty ORDER BY chunk_id")]
        if ids:
            retrieval.clear_prewarm_cache()
        for cid in ids:
            row = conn.execute(_SOURCE,(cid,)).fetchone()
            conn.execute("DELETE FROM clean_fts WHERE rowid=?", (cid,))
            conn.execute("DELETE FROM vector_exclusions WHERE chunk_id=?", (cid,))
            if row and permanently_forgotten(conn,mem_id=row["mem_id"],source=row["source"],chunk_id=cid,body=core_text.norm_ws(row["text"])):
                row = None
            feature = _features(row) if row else None
            guarded = row and security.contains_credential(row["source"],row["heading"],row["heading_full"],
                                                    row["text"],row["subject"], *feature[2:5])
            if not row or guarded or not feature[3]:
                conn.execute("DELETE FROM retrieval_features WHERE chunk_id=?", (cid,))
                if row:
                    # Keep one lexical row per live chunk. Only independently
                    # safe titles survive, never the guarded body or keywords.
                    title = "" if security.contains_credential(feature[2]) else feature[2]
                    conn.execute("INSERT INTO retrieval_features VALUES(?,?,?,?,?,?,?,?)",
                                 (cid,row["mem_id"],title,"","",feature[5],feature[6],feature[7]))
                    conn.execute("INSERT INTO clean_fts(rowid,body,title,keywords) VALUES(?,'',?,'')",
                                 (cid," ".join(_tokens(title))))
                    conn.execute("INSERT INTO vector_exclusions VALUES(?,?,?)",
                                 (cid,"credential" if guarded else "empty",feature[-1]))
                _drop_vectors(conn,cid)
            else:
                conn.execute("INSERT OR REPLACE INTO retrieval_features VALUES(?,?,?,?,?,?,?,?)",feature)
                conn.execute("INSERT INTO clean_fts(rowid,body,title,keywords) VALUES(?,?,?,?)",
                             (cid,*(" ".join(_tokens(t)) for t in (feature[3],feature[2],feature[4]))))
            core_db.mark_turn_next_dirty(conn, (cid,), ctx_backend=CTX, include_dependencies=True)
            conn.execute("DELETE FROM cfts_dirty WHERE chunk_id=?", (cid,))
    return len(ids)


def _lead(conn, cid):
    from .privacy_guard import forgotten
    from .retrieval import CHUNK_SELECT, same_exposure, same_turn_exposure
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    here = cursor.execute(CHUNK_SELECT.format(ph="?"),(cid,)).fetchone()
    if not here:
        return ""
    if here["chunk_index"] and here["chunk_index"] > 0:
        sql = CHUNK_SELECT.format(ph="""SELECT c.id FROM chunks c
            JOIN retrieval_features f ON f.chunk_id=c.id
            WHERE c.source=? AND c.mem_id IS ? AND c.chunk_index=? AND c.heading_full IS ?
            AND c.chunk_total=? AND f.body_clean<>'' AND NOT EXISTS (
                SELECT 1 FROM vector_exclusions e WHERE e.chunk_id=c.id)""")
        rows = cursor.execute(sql,(here["source"],here["mem_id"],here["chunk_index"]-1,
                                 here["heading_full"],here["chunk_total"])).fetchall()
        if len(rows)==1 and same_exposure(here,rows[0],{"allow_private":True}):
            prev = rows[0]
            if (not (here["parent_id"] or prev["parent_id"])
                    or (here["parent_id"] or here["id"]) == (prev["parent_id"] or prev["id"])):
                if not security.contains_credential(prev["text"],prev["heading_full"],prev["mem_subject"]) and not forgotten(
                        conn,mem_id=prev["mem_id"],source=prev["source"],chunk_id=prev["id"],body=core_text.norm_ws(prev["text"])):
                    return _clean(prev["text"])[-80:]
    feat = cursor.execute("SELECT body_clean FROM retrieval_features WHERE chunk_id=?", (cid,)).fetchone()
    body_len = len(feat["body_clean"]) if feat else len(_clean(here["text"]))
    # Cross-turn _lead applies only to genuinely short elliptical replies (<90 chars)
    # so normal self-contained turns never absorb the prior speaker's unrelated topic.
    if body_len >= 90:
        return ""
    turn_sql = CHUNK_SELECT.format(ph="""SELECT e.src_id FROM edges e
        JOIN retrieval_features f ON f.chunk_id=e.src_id
        WHERE e.dst_id=? AND e.type='turn_next' AND e.src_id<>? AND f.body_clean<>''
        AND NOT EXISTS (SELECT 1 FROM vector_exclusions x WHERE x.chunk_id=e.src_id)""")
    prev_rows = cursor.execute(turn_sql, (cid, cid)).fetchall()
    if len(prev_rows) != 1:
        return ""
    prev = prev_rows[0]
    if not same_turn_exposure(here, prev, {"allow_private": True}):
        return ""
    if security.contains_credential(prev["text"], prev["heading"], prev["heading_full"], prev["mem_subject"], prev["source"]) or forgotten(
            conn, mem_id=prev["mem_id"], source=prev["source"], chunk_id=prev["id"], body=core_text.norm_ws(prev["text"])):
        return ""
    return _clean(prev["text"])[-100:]


def vector_text(row, backend, conn=None):
    if backend == RAW:
        return row["body_clean"]
    if backend != CTX:
        raise ValueError("unknown shadow backend")
    lead = _lead(conn,row["chunk_id"]) if conn is not None and len(row["body_clean"])<220 else ""
    return "\n".join(filter(None,(row["ctx_label"],row["title_clean"],lead,row["body_clean"])))


def _embed_many(embedder, texts):
    fn = (
        getattr(embedder, "embed_batch", None)
        or getattr(embedder, "embed_texts", None)
        or getattr(embedder, "embed", None)
    )
    if not callable(fn):
        raise ValueError("embedder missing embed method")
    vecs = fn(texts)
    if len(vecs) != len(texts):
        raise ValueError("bad shadow embedding batch")
    return vecs


def sync_vectors_incremental(conn, embedder, limit=None, *, allowed=lambda: True, lock=None, batch_size=1, model_sig=None):
    from . import retrieval
    if getattr(embedder,"name",CTX) in ("local-0.6b","local-4b"):
        raise ValueError("legacy embeddings are incompatible")
    if conn.in_transaction:
        raise ValueError("commit before inference")
    eff_batch = max(1, int(batch_size or 1))
    resolved_sig = _embedder_model_sig(embedder, model_sig)
    guard = lock or nullcontext()
    with guard:
        sync_clean_fts_incremental(conn)
        jobs = conn.execute("""SELECT d.backend,f.*,i.input_hash,v.dim FROM vector_dirty d
            JOIN retrieval_features f USING(chunk_id) JOIN chunks c ON c.id=d.chunk_id
            LEFT JOIN vector_inputs i ON i.chunk_id=d.chunk_id AND i.backend=d.backend
            LEFT JOIN vectors v ON v.chunk_id=d.chunk_id AND v.backend=d.backend
            WHERE d.backend IN (?,?) AND c.source NOT LIKE 'skills/%'
            AND NOT EXISTS(SELECT 1 FROM vector_exclusions e WHERE e.chunk_id=d.chunk_id)
            ORDER BY d.chunk_id DESC,d.backend LIMIT ?""", (*BACKENDS, -1 if limit is None else limit)).fetchall()
    written = []

    def _validate_vec(raw_vec):
        vec = np.asarray(raw_vec, dtype="<f4")
        if vec.ndim != 1 or not np.isfinite(vec).all() or not np.linalg.norm(vec):
            raise ValueError("bad shadow embedding")
        return vec

    def _embed_single(text):
        embed_fn = getattr(embedder, "embed", None)
        if callable(embed_fn):
            raw_vecs = embed_fn([text])
            if len(raw_vecs) != 1:
                raise ValueError("bad shadow embedding batch")
            return _validate_vec(raw_vecs[0])
        return _validate_vec(_embed_many(embedder, [text])[0])

    def _flush_items(items):
        if not items:
            return True
        need_items = [item for item in items if item["need_embed"]]
        keep_items = items
        vectors = []
        stopped = False
        if need_items:
            if not allowed():
                return False
            texts = [item["text"] for item in need_items]
            # Single-document batches make incremental and full inference identical when batch_size == 1.
            if eff_batch == 1:
                vectors = [_embed_single(texts[0])]
            else:
                try:
                    raw_vecs = _embed_many(embedder, texts)
                    vectors = [_validate_vec(raw_vec) for raw_vec in raw_vecs]
                except core_text.BackendUnavailable:
                    if len(need_items) <= 1:
                        raise
                    keep_items = []
                    vectors = []
                    for item in items:
                        if not item["need_embed"]:
                            keep_items.append(item)
                            continue
                        if not allowed():
                            stopped = True
                            break
                        vectors.append(_embed_single(item["text"]))
                        keep_items.append(item)
        if not keep_items:
            return not stopped
        vec_iter = iter(vectors)
        with guard, transaction(conn):
            cleared = False
            for item in keep_items:
                job = item["job"]
                cid, be = job["chunk_id"], job["backend"]
                vector = next(vec_iter) if item["need_embed"] else None
                if not conn.execute("""SELECT 1 FROM retrieval_features f JOIN vector_dirty d USING(chunk_id)
                        WHERE f.chunk_id=? AND d.backend=? AND f.content_hash=?
                        AND NOT EXISTS(SELECT 1 FROM cfts_dirty WHERE chunk_id=f.chunk_id)""",
                        (cid, be, job["content_hash"])).fetchone():
                    continue
                if be == CTX and len(job["body_clean"]) < 220 and item["text"] != vector_text(job, be, conn):
                    continue
                if vector is not None:
                    if not cleared:
                        retrieval.clear_prewarm_cache()
                        cleared = True
                    core_db.put_vector(conn, cid, be, vector)
                    written.append((cid, be, job["mem_id"]))
                conn.execute("INSERT OR REPLACE INTO vector_inputs VALUES(?,?,?,?,?)",
                             (cid, be, item["digest"], item["digest"] if be == CTX else "", job["updated_at"]))
                conn.execute("DELETE FROM vector_dirty WHERE chunk_id=? AND backend=?", (cid, be))
            if resolved_sig and cleared:
                record_embed_model_sig(conn, resolved_sig, overwrite=False)
        return not stopped

    pending = []
    for job in jobs:
        cid, be = job["chunk_id"], job["backend"]
        with guard:
            text = vector_text(job, be, conn)
        digest = _hash(text)
        need = digest != job["input_hash"] or not job["dim"]
        entry = {"job": job, "text": text, "digest": digest, "need_embed": need}
        if not need:
            _flush_items([entry])
            continue
        pending.append(entry)
        if len(pending) >= eff_batch:
            if not _flush_items(pending):
                pending.clear()
                break
            pending.clear()
    if pending:
        _flush_items(pending)
    return written


def migrate_paired_indexes(conn, prepared):
    """Offline migration. Reuse only corresponding backend and exact embedding input, never donor IDs."""
    if not inspect_index_health(prepared)["ready"]:
        raise ValueError("prepared indexes incomplete")
    cache = {(be, digest): blob for be, digest, blob in prepared.execute(
        "SELECT backend,input_hash,vec FROM vector_inputs JOIN vectors USING(chunk_id,backend) "
        "WHERE backend IN (?,?)", BACKENDS)}
    with transaction(conn):
        install_shadow_schema(conn)
        sync_clean_fts_incremental(conn)
        for row in conn.execute("SELECT * FROM retrieval_features WHERE chunk_id NOT IN "
                                "(SELECT chunk_id FROM vector_exclusions)").fetchall():
            cid = row["chunk_id"]
            for backend in BACKENDS:
                digest = _hash(vector_text(row, backend, conn))
                blob = cache.get((backend, digest))
                if blob is None:
                    raise ValueError("paired index needs fresh embeddings")
                core_db.put_vector(conn, cid, backend, core_db.unpack_vec(blob))
                conn.execute("INSERT OR REPLACE INTO vector_inputs VALUES(?,?,?,?,?)",
                             (cid, backend, digest, digest if backend == CTX else "", row["updated_at"]))
                conn.execute("DELETE FROM vector_dirty WHERE chunk_id=? AND backend=?", (cid, backend))
        report = inspect_index_health(conn)
        if not report["ready"]:
            raise ValueError("paired index migration incomplete")
    return report


def rebuild_all_shadow_indexes(conn, embedder, *, model_sig=None):
    install_shadow_schema(conn)
    resolved_sig = _embedder_model_sig(embedder, model_sig)
    with transaction(conn):
        for table in ("retrieval_features","clean_fts","cfts_dirty","vector_dirty","vector_inputs","vector_exclusions"):
            conn.execute(f"DELETE FROM {table}")
        conn.execute("DELETE FROM vectors WHERE backend IN (?,?)", BACKENDS)
        conn.execute("DELETE FROM meta WHERE k=?", (EMBED_MODEL_SIG_KEY,))
        if resolved_sig:
            record_embed_model_sig(conn, resolved_sig, overwrite=True)
        conn.execute("INSERT INTO cfts_dirty SELECT id,'rebuild',unixepoch() FROM chunks")
    return sync_vectors_incremental(conn, embedder, model_sig=resolved_sig)


_ram = OrderedDict()
_lock = threading.RLock()


def clear_ram(path):
    with _lock:
        for key in list(_ram):
            if key[0] == path:
                del _ram[key]


def ram_block(conn, backend):
    """Read changed BLOBs only. Older WAL snapshots never replace a newer block."""
    if backend not in BACKENDS:
        raise ValueError("invalid backend")
    path = check_connection(conn)
    with _lock:
        own = not conn.in_transaction
        if own:
            conn.execute("BEGIN")
        try:
            uid = conn.execute("SELECT v FROM meta WHERE k='shadow_id'").fetchone()
            if not uid:
                return np.array([],dtype=int), np.empty((0,0))
            key = path,uid[0],backend
            seq = conn.execute("SELECT coalesce(max(seq),0) FROM vector_changes WHERE backend=?",(backend,)).fetchone()[0]
            last,values,block = _ram.get(key,(-1,{},None))
            if seq != last:
                values = {} if seq < last else values.copy()
                for cid,blob in conn.execute("""SELECT x.chunk_id,v.vec FROM vector_changes x
                        LEFT JOIN vectors v USING(chunk_id,backend) WHERE x.backend=? AND x.seq>?""",
                        (backend,last if seq>=last else -1)):
                    if blob is None:
                        values.pop(cid,None)
                    else:
                        vec = core_db.unpack_vec(blob)
                        values[cid] = vec / np.linalg.norm(vec)
                ids = np.array(sorted(values),dtype=int)
                matrix = np.stack([values[i] for i in ids]) if ids.size else np.empty((0,0))
                ids.flags.writeable = matrix.flags.writeable = False
                block = ids,matrix
                if seq >= last and (own or conn.execute("PRAGMA query_only").fetchone()[0]):
                    _ram[key] = seq,values,block
                    _ram.move_to_end(key)
                    while len(_ram)>6:
                        _ram.popitem(last=False)
            if block[0].size == 0:
                return block
            dirty = [r[0] for r in conn.execute("SELECT chunk_id FROM vector_dirty WHERE backend=?",(backend,))]
            if dirty:
                mask = ~np.isin(block[0],dirty)
                return block[0][mask],block[1][mask]
            return block
        finally:
            if own:
                conn.rollback()
