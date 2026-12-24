"""Retention, asynchronous window writes, cold recall, and quarantine."""

import json
import math
import re
from .privacy_guard import archive_access, forgotten
import sqlite3
import time
from datetime import date
from collections import Counter
from .cloud_schema import (compatible, bj_time, safe, TEMPORARY as ONE_OFF, temporary_request,
                           canonical, subject_variants, is_joke, non_assertion, other_preference,
                           split_direct_and_forwarded, safe_turn)
from .policy_tuning import MEMORY_POLICY, TIME_POLICY, owner_datetime

from .core import db as core_db, governance as core_gov, ingest, security, text as core_text
from .policy import (BOUNDARY, SERIOUS, clean_turn, excluded, fiction_or_meta, names_subject, private_text, serious_denial,
                     turn_context)
from .sandbox_guard import allowed_path, check_connection
from .schema import KINDS, PROTECTED, RETENTION, ZONES, encode, iso_time, transaction, snapshot_merge

DAY = TIME_POLICY["day_seconds"]
TEMPORARY = ("T0_1d", "T1_7d", "T2_14d")
PROMOTIONS = dict(zip(TEMPORARY, ("T1_7d", "T2_14d", "L_long")))
HALF_LIFE_MAX = 365.0
MERGE_FIELDS = ("tier", "kind", "zone", "importance", "retention_tier", "privacy")
RULE_REQUEST = re.compile(r"记住|改规矩|以后(?:都|必须|不要|别|不许)|永远(?:别|不要|必须|不许)|(?:^|[.!?]\s+)(?:please\s+)?(?:remember|new rule)\b", re.I)
BARE = re.compile(r"^(?:(?:请|记住|以后|改规矩|就|必须|不要|别|不许|你|一直|都|给我)[，,：:\s]*)*(?:这|那)(?:样|么|个|种|件事|个称呼)(?:称呼|叫|喊|做|说|办|处理|记|安排|保持)?(?:我|吧|了|就好|下去)*[。！!，,\s]*$")


def bare_reference(body):
    return bool(BARE.fullmatch(str(body).strip()))


def day_of(stamp):
    return owner_datetime(stamp).date().isoformat()


def retention_strength(tier, half_life_days, last_reinforced_at, now):
    if tier == "L_pinned":
        return 1.0
    strength = 1 / (1 + max(0.0, now - last_reinforced_at) / (DAY * half_life_days))
    return max(0.35, strength) if tier == "L_long" else strength


def tier_space(conn, tier):
    cap = RETENTION[tier][2]
    return cap is None or conn.execute(
        "SELECT COUNT(*) FROM memories WHERE retention_tier=? AND status='live'", (tier,)
    ).fetchone()[0] < cap


def expiry(tier, now):
    days = RETENTION[tier][1]
    return now + DAY * days if days else None


def set_retention(conn, mid, tier):
    conn.execute("UPDATE memories SET retention_tier=? WHERE id=?", (tier, mid))
    conn.execute("UPDATE chunks SET retention_tier=? WHERE mem_id=?", (tier, mid))


def observe_day(conn, mid, said_at):
    stamp = bj_time(said_at)
    if not stamp:
        return False, 0
    day = stamp.date().isoformat()
    row = conn.execute("SELECT observed_days_json,cross_day_hits,recall_day_key FROM memories "
                       "WHERE id=? AND bare_anaphora_capped=0", (mid,)).fetchone()
    if not row:
        return False, 0
    days = set(json.loads(row[0]))
    if row[2]:
        days.add(row[2])
    if day in days:
        return False, row[1]
    days.add(day)
    conn.execute("UPDATE memories SET recall_day_key=?,cross_day_hits=cross_day_hits+1,"
                 "observed_days_json=? WHERE id=?", (max(days), encode(sorted(days)), mid))
    return True, row[1]+1


def record_delivery(conn, mid, session_id, now, *, explicit=False, engaged=False, said_at=None):
    """Count confirmed owner days once, even in a single long-lived session."""
    with transaction(conn):
        row = conn.execute(
            "SELECT m.kind,m.retention_tier,m.bare_anaphora_capped FROM memories m "
            "JOIN memory_dynamics d ON m.id=d.mem_id WHERE m.id=? AND m.status='live' "
            "AND d.quarantine_state='none'", (mid,),
        ).fetchone()
        if not row or row["bare_anaphora_capped"]:
            return
        new_day, hits = observe_day(conn, mid, said_at)
        active = explicit or (row["retention_tier"] in TEMPORARY and new_day and hits >= MEMORY_POLICY["promotion_days"])
        reinforce(conn, mid, session_id=session_id, active=active, now=now, delivered=True)


def reinforce(conn, mid, *, session_id, active, now=None, delivered=False):
    now = time.time() if now is None else now
    with transaction(conn):
        row = conn.execute("SELECT d.*,m.kind,m.body,m.source_kind,m.bare_anaphora_capped FROM memory_dynamics d JOIN memories m ON m.id=d.mem_id "
                           "WHERE d.mem_id=? AND m.status='live' AND d.quarantine_state='none'", (mid,)).fetchone()
        if row is None:
            return None
        if row["bare_anaphora_capped"] or bare_reference(row["body"]) or forgotten(conn, mem_id=mid):
            return None
        tier = row["retention_tier"]
        if row["source_kind"] == "auto_joke":
            return tier
        previous = row["last_reinforced_at"]
        if tier == "L_pinned" or now < previous:
            return tier
        half = row["half_life_days"]
        today = day_of(now)
        if not active:
            if delivered is not True:
                return tier
            current = bj_time(now).date()
            previous_day = row["passive_hit_day"]
            if not previous_day or (current - date.fromisoformat(previous_day)).days >= 7:
                conn.execute("UPDATE memory_dynamics SET half_life_days=?,passive_hit_count=1,"
                             "passive_hit_day=? WHERE mem_id=?", (min(HALF_LIFE_MAX, half * MEMORY_POLICY["passive_factor"]), current.isoformat(), mid))
            return tier
        spacing = 12 * 3600 if tier == "T0_1d" else DAY
        if delivered and row["stability"] > 1 and today <= day_of(previous):
            return tier
        if not delivered and (not session_id or session_id == row["last_reinforced_session"]
                                           or now - previous < spacing or today == day_of(previous)):
            return tier
        strength = retention_strength(tier, half, previous, now)
        half = min(HALF_LIFE_MAX, half * (1 + 0.65 * (1 - strength) + 0.25))
        target = PROMOTIONS.get(tier, tier)
        if target == "L_long" and tier == "T2_14d" and temporary_request(row["kind"], row["body"]):
            # Further confirmations must not reset the final expiry either.
            return tier
        if target != tier and (target != "T2_14d" or row["kind"] != "state") and tier_space(conn, target):
            tier = target
            set_retention(conn, mid, tier)
        conn.execute("UPDATE memory_dynamics SET retention_tier=?,half_life_days=?,stability=stability+1,"
                     "last_reinforced_at=?,last_reinforced_session=?,expires_at=? WHERE mem_id=?",
                     (tier, half, now, session_id, expiry(tier, now), mid))
        return tier


def get_kind(conn, mid):
    return conn.execute("SELECT kind FROM memories WHERE id=?", (mid,)).fetchone()[0]


def merge_allowed(old, new, cosine):
    return (old["status"] == "live" and old["kind"] not in PROTECTED
            and old["retention_tier"] != "L_pinned" and cosine >= 0.88
            and all(old[field] == new[field] for field in MERGE_FIELDS))


def lexical_cosine(a, b):
    if core_text.norm_ws(a) == core_text.norm_ws(b):
        return 1.0
    av, bv = Counter(core_text.fts_segment(a).split()), Counter(core_text.fts_segment(b).split())
    norm = math.sqrt(sum(n*n for n in av.values()) * sum(n*n for n in bv.values()))
    return sum(n * bv[term] for term, n in av.items()) / norm if norm else 0.0


def deterministic_rules(turns):
    rules = []
    for text in (part for turn in turns if safe_turn(turn) for part in split_direct_and_forwarded(turn)[0]):
        if not safe(text) or ONE_OFF.search(text) or non_assertion(text) or is_joke({}, text):
            continue
        match = RULE_REQUEST.search(text)
        if not match:
            continue
        body = re.sub(r"^(?:请)?(?:记住|改规矩|(?:please\s+)?(?:remember|new rule)\b)\s*[：:,，]?\s*", "", text.strip(), flags=re.I)
        if not body or len(body) > 120 or bare_reference(body):
            continue
        kind = "boundary" if BOUNDARY.search(text) else "correction" if "改规矩" in text else "preference"
        if kind == "preference" and (re.search(r"暗号|约定",text) or other_preference(body)):
            continue
        zone, _ = turn_context(body)
        if zone == "daily":
            zone = "global"
        rules.append({"body": body, "subject": body[:32], "kind": kind, "zone": zone,
                      "retention_tier": "L_pinned" if kind in PROTECTED else "L_long"})
    return rules[:3]


def normalize_candidate(item):
    if not isinstance(item, dict) or item.get("role", "user") != "user" or item.get("source_kind") == "assistant":
        return None
    body, subject = item.get("body"), item.get("subject", "")
    kind, zone = item.get("kind", "fact"), item.get("zone", "daily")
    source = item.get("source", "")
    if not all(isinstance(v, str) for v in (body, subject, kind, zone, source)) or source == "assistant":
        return None
    if (not safe(body) or not safe(subject) or not clean_turn(body, source) or not clean_turn(subject or body, source) or len(body.strip()) > 120
            or fiction_or_meta(body, source) or fiction_or_meta(subject, source)):
        return None
    if kind not in KINDS or zone not in ZONES:
        return None
    body = body.strip()
    subject = subject.strip()[:48] or body[:32]
    is_priv = private_text(f"{subject}\n{body}")
    zone = "private" if is_priv or zone == "private" else zone
    privacy = "private" if zone == "private" or item.get("privacy") == "private" else "normal"
    tier = item.get("retention_tier", "T0_1d")
    if not isinstance(tier, str) or tier not in RETENTION:
        return None
    if bare_reference(body) or item.get("bare_anaphora_capped"):
        return None
    joking = is_joke(item)
    if joking:
        kind, tier = "episode", "T0_1d"
    elif kind in PROTECTED:
        tier = "L_pinned"
    if (kind == "state" or kind not in PROTECTED and temporary_request(kind, body)) and tier not in ("T0_1d", "T1_7d"):
        tier = "T1_7d"
    importance = item.get("importance", 3)
    if type(importance) is not int or not 1 <= importance <= 5:
        return None
    raw_sub_zones = item.get("sub_zones", [])
    sub_zones = []
    if zone != "global" and isinstance(raw_sub_zones, list):
        sub_zones = list(dict.fromkeys(z for z in raw_sub_zones if z in ("work", "daily") and z != zone))[:2]
    observed = bj_time(item.get("said_at", item.get("observed_at")))
    return dict(subject=subject, body=body, kind=kind, tier="L1_active", zone=zone, is_joke=joking,
                observed_at=iso_time(observed.timestamp()) if observed else None,
                privacy=privacy, retention_tier=tier, importance=importance, sub_zones=encode(sub_zones))


def store_memory(conn, candidate, *, session_id, now, source_path, cosine=lexical_cosine):
    if not conn.in_transaction:
        raise RuntimeError("store_memory requires a transaction")
    check_connection(conn)
    if source_path == "auto/window" and not safe(candidate.get("body")):
        return None
    if bare_reference(candidate.get("body")) or candidate.get("bare_anaphora_capped"):
        return None
    tier = candidate["retention_tier"]
    values = [candidate[key] for key in MERGE_FIELDS]
    digest = core_text.sha1_text(encode([values, candidate["subject"], core_text.norm_ws(candidate["body"])]))
    from .privacy_guard import permanently_forgotten
    if permanently_forgotten(conn,body=core_text.norm_ws(candidate["body"]),source=source_path,session_id=session_id):
        return None
    if excluded(source_path):
        return None
    if conn.execute(
        "SELECT 1 FROM retire_ledger WHERE target_type='memory' AND active=1 AND "
        "(content_hash=? OR (json_extract(meta_json,'$.subject')=? AND "
        "json_extract(meta_json,'$.body')=? AND json_extract(meta_json,'$.kind')=?))",
        (digest, candidate["subject"], candidate["body"], candidate["kind"]),
    ).fetchone():
        return None
    args = subject_variants(candidate["subject"])
    predicate = "m.subject IN (" + ",".join("?" for _ in args) + ")"
    if tier == "L_long" and source_path == "auto/window":
        # Exact duplicates need not wait for the asynchronous local vector index.
        predicate += " OR (m.source_path='auto/window' AND m.retention_tier='L_long' AND m.body=? " \
                     "AND m.kind=? AND m.zone=? AND m.privacy=?)"
        args.extend(candidate[key] for key in ("body", "kind", "zone", "privacy"))
    rows = conn.execute("SELECT m.*,d.quarantine_state FROM memories m "
                        "JOIN memory_dynamics d ON d.mem_id=m.id "
                        f"WHERE ({predicate}) AND m.status='live' "
                        "AND m.write_actor='agent_auto'", args).fetchall()
    for old in rows:
        if (old["source_kind"] == "auto_joke") != bool(candidate.get("is_joke")):
            continue
        if old["bare_anaphora_capped"] or bare_reference(old["body"]) or forgotten(conn, mem_id=old["id"]):
            continue
        if old["quarantine_state"] != "none":
            if core_text.norm_ws(old["body"]) == core_text.norm_ws(candidate["body"]):
                return None
            continue
        a, b = canonical(old["body"]), canonical(candidate["body"])
        if (old["content_hash"] == digest and old["kind"] in PROTECTED) or (
            merge_allowed(old, candidate, cosine(a, b))
            and compatible(a, b)
            and (tier != "L_long" or core_text.norm_ws(a) == core_text.norm_ws(b))
            and not ingest.detect_conflict(a, b)
            and not core_gov.memory_has_protected_content(conn, old)
        ):
            snapshot_merge(conn, old["id"])
            return old["id"]
    if tier == "T0_1d":
        count = conn.execute(
            "SELECT COUNT(*) FROM oplog WHERE op='v2_t0_insert' AND json_extract(payload,'$.day')=?",
            (day_of(now),),
        ).fetchone()[0]
        if count >= MEMORY_POLICY["t0_daily_limit"]:
            return None
    if not tier_space(conn, tier) and not evict_lowest(conn, tier, now):
        return None
    ts = iso_time(now)
    mid = conn.execute(
        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
        "created_at,updated_at,status,content_hash,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,'live',?,?,?,?,'agent_auto',?,?)",
        (core_db.next_row_id(conn,"memories"),candidate["kind"], candidate["subject"], candidate["body"], candidate["body"],
         candidate["importance"], source_path, "auto_joke" if candidate.get("is_joke") else "auto",
         candidate["privacy"], ts, ts, digest, candidate["tier"],
         candidate["zone"], candidate["sub_zones"], tier, candidate.get("observed_at") or ts),
    ).lastrowid
    cid = ingest.insert_chunk(conn, source=f"{source_path}/{mid}", heading=candidate["subject"],
                         text=candidate["body"], mtime=ts, privacy=candidate["privacy"], mem_id=mid)
    conn.execute("UPDATE chunks SET tier=?,kind=?,zone=?,sub_zones=?,write_actor='agent_auto',retention_tier=? "
                 "WHERE id=?", (candidate["tier"], candidate["kind"], candidate["zone"], candidate["sub_zones"], tier, cid))
    # Preserve the useful lifetime of highest-importance long facts under sustained turnover.
    half = 120.0 if tier == "L_long" and candidate["importance"] == 5 else RETENTION[tier][0]
    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,"
                 "expires_at,write_actor,last_reinforced_session) VALUES(?,?,?,?,?,'agent_auto',?)",
                 (mid, tier, half, now, expiry(tier, now), session_id))
    if tier == "T0_1d":
        core_db.oplog(conn, "v2_t0_insert", str(mid), {"day": day_of(now)})
    return mid


def write_window(conn, candidates, *, session_id, now=None, on_write=None):
    now = time.time() if now is None else now
    ids = []
    with transaction(conn):
        for item in candidates[:3]:
            candidate = normalize_candidate(item)
            if candidate:
                mid = store_memory(conn, candidate, session_id=session_id, now=now, source_path="auto/window")
                if mid is not None and on_write:
                    on_write(mid, item)
                if mid is not None and mid not in ids:
                    observe_day(conn, mid, item.get("said_at"))
                    ids.append(mid)
    return ids


def archive_row(conn, *, source_ref, subject, body, privacy, zone, now,
                mem_id=None, half_life=None, record=None):
    if excluded(source_ref) or security.contains_credential(subject, body) or (zone == "private" and privacy != "private"):
        raise ValueError("invalid archive entry")
    with transaction(conn):
        aid = conn.execute(
            "INSERT INTO cold_archive(id,mem_id,source_ref,subject,body,privacy,zone,half_life_days,archived_at,record_json) "
            "VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(source_ref) DO NOTHING",
            (core_db.next_row_id(conn,"cold_archive"),mem_id, source_ref, subject, body, privacy, zone, half_life, now, encode(record or {})),
        )
        if aid.rowcount:
            conn.execute("INSERT INTO cold_fts(rowid,terms) VALUES(?,?)",
                         (aid.lastrowid, core_text.fts_segment(f"{subject}\n{body}")))
            return aid.lastrowid
    return None


def evict_lowest(conn, tier, now):
    if tier not in (*TEMPORARY, "L_long") or not conn.in_transaction:
        return False
    rows = conn.execute("""SELECT m.*,d.half_life_days,d.last_reinforced_at FROM memories m
        JOIN memory_dynamics d ON m.id=d.mem_id WHERE m.status='live'
        AND m.retention_tier=? AND d.retention_tier=? AND d.quarantine_state='none'
        AND m.write_actor='agent_auto' AND d.write_actor='agent_auto' AND m.tier<>'L0_hot'
        AND m.kind NOT IN ('boundary','correction') AND m.bare_anaphora_capped=0
        AND m.source_kind IS NOT 'auto_joke'
        AND m.source_path NOT LIKE 'skills/%'""", (tier,tier))

    def value(r):
        return (retention_strength(tier, r["half_life_days"], r["last_reinforced_at"], now)
                * r["importance"], r["id"])

    for r in sorted(rows, key=value):
        mid = r["id"]
        if core_gov.memory_has_protected_content(conn,r) or forgotten(conn,mem_id=mid):
            continue
        aid = archive_row(conn, source_ref=f"capacity:{mid}:{r['last_reinforced_at']}:{now}",
                          subject=r["subject"], body=r["body"], privacy=r["privacy"], zone=r["zone"],
                          now=now, mem_id=mid, half_life=r["half_life_days"], record=dict(r))
        if aid is None:
            continue
        core_gov.cascade_retire_chunk_ids(conn, [c[0] for c in conn.execute(
            "SELECT id FROM chunks WHERE mem_id=? AND status='live'", (mid,))], reason="capacity")
        conn.execute("UPDATE memories SET status='archived',updated_at=? WHERE id=?", (iso_time(now),mid))
        core_db.oplog(conn, "v2_capacity_evict", f"memory:{mid}", dict(archive_id=aid, tier=tier, value=value(r)[0]))
        return True
    return False


def cold_sweep(conn, *, now=None, forgetSleepBudget=None):
    now = time.time() if now is None else now
    budget = MEMORY_POLICY["forgetSleepBudget"] if forgetSleepBudget is None else forgetSleepBudget
    if type(budget) is int:
        budget = {"daily": budget, "batch": budget}
    if any(type(budget[k]) is not int or budget[k] < 0 for k in ("daily", "batch")):
        raise ValueError("invalid forgetSleepBudget")
    result = []
    with transaction(conn):
        key = "forgetSleepBudget:" + day_of(now)
        used = conn.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        used = int(used[0]) if used else 0
        remaining = min(budget["batch"], budget["daily"] - used)
        rows = conn.execute(
            "SELECT m.*,d.last_reinforced_at,d.half_life_days FROM memory_dynamics d "
            "JOIN memories m ON m.id=d.mem_id WHERE d.expires_at<=? AND d.quarantine_state='none' "
            "AND m.status='live' AND m.write_actor='agent_auto' AND d.retention_tier IN ('T0_1d','T1_7d','T2_14d') "
            "ORDER BY d.expires_at,m.id",
            (now,),
        ).fetchall()
        for row in rows:
            if row["source_kind"] == "auto_joke":
                core_gov.retire_memory_automatically(conn, row["id"], "joke_expired")
                continue
            if len(result) >= remaining:
                continue
            life = row["retention_tier"], row["half_life_days"], row["last_reinforced_at"]
            if retention_strength(*life, now) >= 0.30 or core_gov.memory_has_protected_content(conn, row):
                continue
            aid = archive_row(conn, source_ref=f"memory:{row['id']}:{row['content_hash']}:{row['last_reinforced_at']}",
                              subject=row["subject"], body=row["body"], privacy=row["privacy"], zone=row["zone"],
                              now=now, mem_id=row["id"], half_life=row["half_life_days"], record=dict(row))
            if aid is not None:
                core_gov.retire_memory_automatically(conn, row["id"], "cold_archive")
                result.append(aid)
        if result:
            conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (key, str(used + len(result))))
    return result


def cold_search(conn, query, *, allow_private=False, limit=5, timeout_ms=3, access=None):
    deadline = time.perf_counter() + timeout_ms / 1000
    if not query or security.contains_credential(query):
        return []
    precise, singles = core_text.query_terms(query[:300])
    terms = precise[:12] or singles[:12]
    expression = core_db._fts_query(terms, "or")
    if not expression or time.perf_counter() >= deadline:
        return []
    busy_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    conn.execute("PRAGMA busy_timeout=0")
    conn.set_progress_handler(lambda: time.perf_counter() >= deadline, 32)
    try:
        rows = conn.execute(
            "SELECT a.* FROM cold_fts f JOIN cold_archive a ON a.id=f.rowid "
            "WHERE cold_fts MATCH ? AND a.source_ref NOT LIKE 'skills/%' AND a.reactivated_at IS NULL "
            "AND (? OR a.privacy='normal') ORDER BY bm25(cold_fts) LIMIT ?",
            (expression, allow_private, limit),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode in (sqlite3.SQLITE_INTERRUPT, sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            return []
        raise
    finally:
        conn.set_progress_handler(None, 0)
        conn.execute(f"PRAGMA busy_timeout={busy_ms}")
    if time.perf_counter() >= deadline:
        return []
    items = []
    for r in rows:
        meta = archive_access(conn, r, {**(access or {}), "allow_private":allow_private})
        if meta is not None:
            items.append({"archive_id": r["id"], "subject": r["subject"], "text": r["body"][:MEMORY_POLICY["cold_summary_chars"]],
                          "privacy": r["privacy"], "zone": r["zone"], "kind": "cold_archive", **meta,
                          "label": f"[冷归档唤醒 · {day_of(r['archived_at'])}]", "can_reactivate": r["mem_id"] is not None})
    return items


def request_reactivation(conn, archive_id, now=None, *, allow_private=False, access=None):
    with transaction(conn):
        row = conn.execute("SELECT * FROM cold_archive WHERE id=?", (archive_id,)).fetchone()
        auth = {**(access or {}), "allow_private":allow_private}
        if not row or any(auth.get(k) for k in ("privateMode","noTraceMode","shadow","shielded","autonomous")) or not archive_access(conn, row, auth):
            return False
        cur = conn.execute(
            "INSERT OR IGNORE INTO cold_reactivation_queue SELECT id,? FROM cold_archive "
            "WHERE id=? AND mem_id IS NOT NULL AND reactivated_at IS NULL "
            "AND (? OR privacy='normal')",
            (time.time() if now is None else now, archive_id, allow_private),
        )
        return bool(cur.rowcount)


def drain_reactivations(conn, *, now=None):
    now = time.time() if now is None else now
    restored = []
    if not tier_space(conn, "T1_7d"):
        return restored
    with transaction(conn):
        for row in conn.execute("SELECT a.* FROM cold_reactivation_queue q JOIN cold_archive a "
                                "ON a.id=q.archive_id ORDER BY q.requested_at LIMIT 25").fetchall():
            if not tier_space(conn, "T1_7d"):
                break
            mid = row["mem_id"]
            if conn.execute("SELECT 1 FROM memories WHERE id=? AND (bare_anaphora_capped=1 OR source_path LIKE 'skills/%')", (mid,)).fetchone() or forgotten(conn, mem_id=mid,archive_id=row["id"]):
                conn.execute("DELETE FROM cold_reactivation_queue WHERE archive_id=?", (row["id"],))
                continue
            if conn.execute("SELECT status FROM memories WHERE id=?", (mid,)).fetchone()[0] in ("retired","archived"):
                conn.execute("UPDATE memories SET status='live',updated_at=? WHERE id=?", (iso_time(now), mid))
                conn.execute("UPDATE chunks SET status='live' WHERE mem_id=?", (mid,))
                set_retention(conn, mid, "T1_7d")
                conn.execute("UPDATE memory_dynamics SET retention_tier='T1_7d',half_life_days=?,"
                             "last_reinforced_at=?,expires_at=? WHERE mem_id=?",
                             (min(HALF_LIFE_MAX, (row["half_life_days"] or RETENTION["T1_7d"][0]) * 2), now, expiry("T1_7d", now), mid))
                core_gov.apply_retire_ledger_on_ingest(conn)
                if conn.execute("SELECT status FROM memories WHERE id=?", (mid,)).fetchone()[0] == "live":
                    for chunk in conn.execute("SELECT * FROM chunks WHERE mem_id=? AND status='live'", (mid,)):
                        core_gov.index_chunk(conn, chunk)
                    core_gov.backfill_parents(conn)
                    restored.append(mid)
            conn.execute("UPDATE cold_archive SET reactivated_at=? WHERE id=?", (now, row["id"]))
            conn.execute("DELETE FROM cold_fts WHERE rowid=?", (row["id"],))
            conn.execute("DELETE FROM cold_reactivation_queue WHERE archive_id=?", (row["id"],))
    return restored


CONTESTED_TARGET = (
    "m.id=d.mem_id AND m.status='live' AND m.write_actor='agent_auto' AND d.write_actor='agent_auto' "
    "AND m.kind NOT IN ('correction','boundary') AND m.retention_tier!='L_pinned' "
    "AND d.retention_tier!='L_pinned'"
)


def contested_scope_is_safe(conn, mid):
    # The v1 deny fingerprint also matches equivalent subject/body/kind.
    # Quarantine must not create a ledger cause that can retire an authority's
    # existing duplicate.
    target = core_gov._target(conn, "memory", str(mid))
    mids, _ = core_gov._members(conn, target)
    for sibling_id in mids - {mid}:
        sibling = conn.execute("SELECT * FROM memories WHERE id=?", (sibling_id,)).fetchone()
        if (sibling["write_actor"] != "agent_auto" or sibling["retention_tier"] == "L_pinned"
                or core_gov.memory_has_protected_content(conn, sibling)):
            return False
    return True


def contest(conn, mid, text, *, private_context=False, now=None):
    path = check_connection(conn)
    if not clean_turn(text) or not serious_denial(text, private_context=private_context):
        return False
    now = time.time() if now is None else now
    with core_db.database_guard(path, deadline=time.monotonic() + 0.1), transaction(conn):
        target = conn.execute(f"SELECT m.* FROM memories m,memory_dynamics d WHERE {CONTESTED_TARGET} "
                              "AND m.id=?", (mid,)).fetchone()
        if (not target or (not SERIOUS.search(text) and not names_subject(text, target["subject"]))
                or core_gov.memory_has_protected_content(conn, target) or not contested_scope_is_safe(conn, mid)):
            return False
        return bool(conn.execute("UPDATE memory_dynamics SET quarantine_state='contested',quarantine_at=? "
                                 "WHERE mem_id=? AND quarantine_state='none'", (now, mid)).rowcount)


def contested_list(conn, *, allow_private=False, limit=100, now=None):
    now = time.time() if now is None else now
    return [{**dict(row), "expires_at": row["quarantine_at"] + DAY,
             "can_restore": now - row["quarantine_at"] < DAY} for row in conn.execute(
        f"SELECT m.id,m.subject,m.body,m.privacy,m.source_path AS source,d.quarantine_at FROM memories m,memory_dynamics d "
        f"WHERE {CONTESTED_TARGET} AND d.quarantine_state='contested' "
        "AND (? OR m.privacy='normal') ORDER BY d.quarantine_at DESC LIMIT ?", (allow_private, limit)
    )]


def resolve_contested(conn, mid, action, *, actor="user", now=None, allow_private=True):
    path = check_connection(conn)
    now = time.time() if now is None else now
    if action not in {"restore", "confirm_retire"}:
        raise ValueError("unknown contested action")
    with core_db.database_guard(path, deadline=time.monotonic() + 0.1):
        if action == "restore":
            with transaction(conn):
                restored = conn.execute(
                    "UPDATE memory_dynamics SET quarantine_state='none',quarantine_at=NULL WHERE mem_id IN ("
                    f"SELECT m.id FROM memories m,memory_dynamics d WHERE {CONTESTED_TARGET} "
                    "AND m.id=? AND d.quarantine_state='contested' AND d.quarantine_at>? "
                    "AND (? OR m.privacy='normal'))", (mid, now - DAY, allow_private))
                if restored.rowcount:
                    return "restored"
        row = conn.execute(f"SELECT m.*,d.quarantine_at FROM memories m,memory_dynamics d "
                           f"WHERE {CONTESTED_TARGET} AND d.quarantine_state='contested' AND m.id=? "
                           "AND (? OR m.privacy='normal')", (mid, allow_private)).fetchone()
        if not row:
            raise LookupError("contested memory unavailable")
        if action == "restore":
            raise LookupError("restore window expired")
        if core_gov.memory_has_protected_content(conn, row):
            raise PermissionError("protected memory")
        if actor == "agent_auto" and now - row["quarantine_at"] < DAY:
            raise LookupError("restore window still open")
        if not contested_scope_is_safe(conn, mid):
            raise PermissionError("retirement fingerprint overlaps protected content")
        ledger = allowed_path(path.parent / "retire_ledger.jsonl")
        core_gov.retire_target(conn, target_type="memory", target_key=str(mid), reason="confirmed_conversation_denial",
                        actor=actor)
        with transaction(conn):
            conn.execute("UPDATE memory_dynamics SET quarantine_state='none',quarantine_at=NULL WHERE mem_id=?", (mid,))
        core_gov.flush_retire_ledger(conn, path=ledger)
        return "retired"


def sweep_contested(conn, *, now=None):
    now = time.time() if now is None else now
    retired = []
    for row in contested_list(conn, allow_private=True, limit=1000, now=now):
        if not row["can_restore"]:
            try:
                resolve_contested(conn, row["id"], "confirm_retire", actor="agent_auto", now=now)
            except (LookupError, PermissionError):
                continue
            retired.append(row["id"])
    return retired
