"""Single cloud consumer. The file lock owns recovery, the dispatch lock owns handoff."""
import hashlib
import inspect
import json
import random
import re
import sqlite3
import threading
import time
from contextlib import ExitStack, nullcontext
from datetime import timedelta

from . import privacy_guard as privacy
from .cloud_schema import schema_error
from .core import io as core_io, security
from .policy_tuning import owner_datetime, owner_timestamp
from .sandbox_guard import allowed_path, check_connection
from .schema import encode, transaction

BACKOFF = (15, 60, 300, 900)
TRANSIENT = {"network_error", "aborted", "rate_limit"}
ROUTE_HOLD = {"route_unconfigured", "route_not_ready", "route_unavailable", "cloud_disabled"}


def cloud_disabled():
    return {"ok": True, "skipped": "cloud_disabled"}


MAX_ATTEMPTS = 5
TASK_KINDS = {"window_distill"}

CLOUD_REFUSAL_RE = re.compile(
    r"(?:抱歉|对不起|很遗憾|无法(?:协助|提供|处理|满足|完成|生成|回答)|不能(?:提供|生成|协助|处理|满足)|"
    r"不支持此类|违反.{0,8}(?:政策|规范|准则)|as an ai|i cannot|i'm sorry|i am sorry|"
    r"i can't assist|cannot fulfill|against my (?:guidelines|policy))",
    re.I,
)


def _reject_constant(_):
    raise ValueError("non-finite JSON number")


def parse_json_object(raw):
    if not isinstance(raw, str):
        raise ValueError("expected JSON text")

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate JSON field")
        return dict(pairs)

    obj = json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=unique)
    encode(obj).encode("utf8")
    if type(obj) is not dict:
        raise ValueError("expected JSON object")
    return obj


def repair_single_turn(obj, payload):
    """Old normalized confidence is not an importance rating. Use the lowest tier."""
    turns = payload.get("turns", [])
    if len(turns) != 1 or type(turns[0]) is not str or type(obj.get("memories")) is not list:
        return obj

    def repair(x):
        if (type(x) is dict and "evidence_turn" not in x and type(x.get("importance")) is float
                and 0 < x["importance"] < 1 and type(x.get("evidence_quote")) is str
                and x["evidence_quote"] in turns[0]):
            return dict(x, evidence_turn=0, importance=1, retention_tier="T1_7d")
        return x

    return dict(obj, memories=[repair(x) for x in obj["memories"]])


def is_soft_refusal_empty(kind, payload, result):
    return bool(schema_error(kind, result))


def isolate_schedules(result):
    """Separate malformed owner due hours without relaxing the rest of the contract."""
    rows = result.get("prospective") if type(result) is dict else None
    if type(rows) is not list or len(rows) > 16:
        return result, []
    invalid = [
        i for i, row in enumerate(rows)
        if type(row) is dict and (type(row.get("due_hours")) is not int or not 1 <= row["due_hours"] <= 168)
    ]
    if not invalid:
        return result, []
    from .cloud_schema import safe
    probe = dict(result, prospective=[dict(row, due_hours=1) if i in invalid else row for i, row in enumerate(rows)])
    if not safe(result) or schema_error("window_distill", probe):
        return result, []
    return (
        dict(result, prospective=[row for i, row in enumerate(rows) if i not in invalid]),
        [dict(actor="owner", index=i, reason="invalid_due_hours") for i in invalid],
    )


def decode_response(resp, kind, payload=None):
    if not isinstance(resp, dict):
        return None, "network_error", None
    code = resp.get("error")
    if resp.get("skipped") == "cloud_disabled":
        return None, "cloud_disabled", None
    if isinstance(code, str) and (code in ROUTE_HOLD or code == "missing_authorization"):
        return None, code, None
    if code in ("unauthorized", "forbidden", "authorization_revoked", "private_mode", "protected_view", "no_trace_mode"):
        raise TaskRejected("authorization rejected")
    if resp.get("cancelled"):
        return None, "aborted", None
    if code in ("truncated", "max-tokens", "length", "max_tokens"):
        return None, "truncated", None
    if not resp.get("ok") and not (code == "invalid_json" and "text" in resp):
        if resp.get("refused") or code == "refused":
            return None, "refused", None
        if code == "invalid_json":
            return None, code, "expected JSON object"
        return None, code if isinstance(code, str) and code in TRANSIENT else "network_error", None
    raw = resp.get("text")
    try:
        obj = parse_json_object(raw)
    except (ValueError, RecursionError) as exc:
        if isinstance(raw, str) and CLOUD_REFUSAL_RE.search(raw):
            return None, "refused", None
        detail = f"{exc.msg} at character {exc.pos}" if isinstance(exc, json.JSONDecodeError) else "expected JSON object"
        return None, "invalid_json", detail
    if security.contains_credential(raw, encode(obj)):
        raise TaskRejected("credential")
    if kind == "window_distill" and payload:
        obj = repair_single_turn(obj, payload)
    checked = isolate_schedules(obj)[0] if kind == "window_distill" else obj
    detail = schema_error(kind, checked)
    return (None, "invalid_json", detail) if detail else (obj, None, None)


def has_credentials(value):
    if isinstance(value, dict):
        return any(security.contains_credential(k) or has_credentials(v) for k, v in value.items())
    if isinstance(value, list):
        return any(map(has_credentials, value))
    return isinstance(value, str) and security.contains_credential(value)


def source_stamp(conn, payload):
    """Fingerprint referenced rows without retaining a second copy of their text."""
    refs = []
    for ref in payload.get("source_refs", []):
        if "mem_id" in ref:
            refs.append(source_stamp(conn, ref))
            continue
        if "loop_id" in ref:
            item = conn.execute(
                "SELECT body,status,created_at FROM prospective_loops WHERE id=?", (ref["loop_id"],)
            ).fetchone()
            refs.append(("loop_id", ref["loop_id"], tuple(item) if item else None))
    for key in ("memory_ids", "mem_ids", "memory_id", "mem_id"):
        ids = payload.get(key, [])
        for ident in ids if isinstance(ids, list) else [ids]:
            row = conn.execute(
                "SELECT m.updated_at,m.status,m.subject,m.body,m.privacy,m.zone,m.source_path,"
                "d.quarantine_state "
                "FROM memories m LEFT JOIN memory_dynamics d ON d.mem_id=m.id WHERE m.id=?",
                (ident,),
            ).fetchone()
            if row and (row["status"] != "live" or row["quarantine_state"] not in (None, "none")):
                raise TaskRejected("source withdrawn")
            refs.append((key, ident, tuple(row) if row else None))
    return hashlib.sha256(encode(refs).encode()).hexdigest()


def day_bounds(stamp):
    midnight = owner_datetime(stamp).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    return owner_timestamp(midnight), owner_timestamp(midnight + timedelta(days=1))


class TaskRejected(ValueError):
    """The input no longer qualifies for the requested operation."""


class ModelContentError(TaskRejected):
    """Validators reject this output, but the queue may repair it."""


class LLMQueue:
    def __init__(self, *, cloud_bridge=None, lock_dir=None, cloud_llm_enabled=True, route_status="ready",
                 reasoning_effort="low"):
        if reasoning_effort not in ("low", "none", None):
            raise ValueError("invalid reasoning_effort")
        self.reasoning_effort = reasoning_effort
        self.lock_dir = allowed_path(lock_dir) if lock_dir is not None else None
        self.cloud_bridge = cloud_bridge
        self._cancel = threading.Event()
        self._outages = 0
        self._open_until = 0
        self._permissions = {}
        self._host_ready = False
        self._cloud_revision = 0
        self.configure_cloud(cloud_llm_enabled, route_status)

    def configure_cloud(self, enabled, route_status="ready"):
        if type(enabled) is not bool or route_status not in ("route_not_ready", "route_unconfigured", "ready", "disabled"):
            raise ValueError("invalid cloud settings")
        with privacy.cloud_dispatch_mutex:
            if not enabled:
                self._cloud_revision += 1
            self.cloud_llm_enabled = enabled
            self.route_status = route_status if enabled else "disabled"

    def route_hold(self):
        if not self.cloud_llm_enabled:
            return "cloud_disabled"
        if self.route_status != "ready":
            return "route_unconfigured" if self.route_status == "route_unconfigured" else "route_not_ready"
        try:
            if self.cloud_bridge is None or not self.cloud_bridge.can_serve():
                return "route_not_ready"
        except Exception:
            return "route_not_ready"
        return ""

    @staticmethod
    def _policy(conn, sid=None):
        key = "privacy:" + (privacy.digest("session", sid) if sid else "global")
        row = conn.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return json.loads(row[0]) if row else {"epoch": 0}

    def privacy_status(self, conn, params):
        sid = params.get("session_id")
        global_policy = self._policy(conn)
        local = self._policy(conn, sid) if sid else {}
        refs = params.get("refs", {})
        well_formed = isinstance(refs, dict) and all(
            k in ("memory_ids", "loop_keys") and isinstance(ids, list)
            for k, ids in refs.items()
        )
        empty_refs = well_formed and not any(refs.values())
        auth_match = (
            self._valid_auth_version(params.get("authVersion"))
            and self._valid_auth_version(local.get("authVersion"))
            and params.get("authVersion") == local.get("authVersion")
        )
        answer = (
            sid
            and params.get("origin") == "reply"
            and not params.get("artifact")
            and (local.get("workOnly") is True or local.get("modeOffOnly") is True or local.get("dialogueOnly") is True)
            and empty_refs
            and auth_match
        )
        valid = well_formed and not (
            global_policy.get("blocked")
            or (local.get("blocked") and not answer)
            or privacy.forgotten(conn, session_id=sid)
            or privacy.forgotten_payload(conn, refs)
        )
        if not valid:
            refs = {}
        viewer = {**local, **({"session_id": sid} if sid else {})}
        local_scoped = all(viewer.get(k) for k in privacy.SCOPE)
        for key, table, col in (("memory_ids", "memories", "id"), ("loop_keys", "prospective_loops", "loop_instance_id")):
            for ident in refs.get(key, []):
                clause = {"memory_ids": " AND status='live'", "loop_keys": " AND status='active'"}.get(key, "")
                row = conn.execute(f"SELECT * FROM {table} WHERE {col}=?" + clause, (ident,)).fetchone()
                if not row:
                    valid = False
                    continue
                kind = "memory" if key == "memory_ids" else "loop"
                orig = privacy.read_origin(conn, kind, row["id"])
                if orig.get("denied"):
                    valid = False
                elif orig:
                    if sid != orig.get("session_id") or privacy.scope(viewer) != privacy.scope(orig):
                        valid = False
                elif local_scoped:
                    if key == "loop_keys":
                        row_dict = dict(row)
                        other_dep = conn.execute(
                            "SELECT 1 FROM retrieval_dependencies WHERE source_kind='session' "
                            "AND source_id!=? AND target_kind='loop' AND target_id=? LIMIT 1",
                            (sid, str(row["id"])),
                        ).fetchone()
                        if (other_dep or row_dict.get("session_id") != viewer["session_id"]
                                or row_dict.get("identity_scope") != viewer["identity_scope"]
                                or str(row_dict.get("binding_epoch") or "") != viewer["binding_epoch"]):
                            valid = False
                    else:
                        valid = False
        return {
            "forgetEpoch": privacy.epoch(conn),
            "privacyEpoch": global_policy["epoch"],
            "scopeEpoch": local.get("epoch", 0),
            "valid": valid,
        }

    _VEIL_KEYS = tuple(k for k in privacy._FIELDS["shielded"] if k != "shielded") + ("veil",)
    _STRICT_POLICY_KEYS = (
        *privacy._FIELDS["priv"],
        *privacy._FIELDS["noTrace"],
        *privacy._FIELDS["bystanderFrozen"],
        *_VEIL_KEYS,
        "excluded", "restricted", "credentialBlocked", "forgetFrozen",
        "unavailable", "configShielded",
        "privacyBlocked", "workCommand", "isolatedProjection",
    )
    _WORK_EVIDENCE_KEYS = tuple(k for k in privacy._FIELDS["workLocked"] if k != "workLock")
    _MODE_OFF_KEYS = tuple(privacy._FIELDS["modeOff"])
    _NESTED_POLICY_KEYS = ("policy", "restrictionReasons")

    @staticmethod
    def _valid_auth_version(value):
        if isinstance(value, bool) or value is None:
            return False
        if isinstance(value, int):
            return True
        return isinstance(value, str) and value.strip() != ""

    @classmethod
    def _expand_policy_objects(cls, root):
        out, seen, queue = [], set(), [root]
        while queue:
            obj = queue.pop(0)
            if not isinstance(obj, dict) or id(obj) in seen:
                continue
            seen.add(id(obj))
            out.append(obj)
            for key in cls._NESTED_POLICY_KEYS:
                sub = obj.get(key)
                if isinstance(sub, dict) and id(sub) not in seen:
                    queue.append(sub)
        return out

    @classmethod
    def _has_strict_policy_block(cls, objs):
        return any(bool(obj.get(k)) for obj in objs for k in cls._STRICT_POLICY_KEYS)

    @classmethod
    def _strip_allowed_base(cls, obj, base):
        if not isinstance(obj, dict):
            return obj
        copy = {**obj, "workLock": False}
        if base == "modeOff":
            for key in cls._MODE_OFF_KEYS:
                if key in copy:
                    copy[key] = False
            if "mode" in copy:
                copy["mode"] = "active"
        elif base == "work":
            for key in cls._WORK_EVIDENCE_KEYS:
                if key in copy:
                    copy[key] = False
            if copy.get("activeState") == 2:
                copy["activeState"] = 1
        for key in cls._NESTED_POLICY_KEYS:
            if isinstance(copy.get(key), dict):
                copy[key] = cls._strip_allowed_base(copy[key], base)
        return copy

    @classmethod
    def _dialogue_only_base(cls, params, merged):
        if params.get("dialogueOnly") is not True or params.get("workLock") is not True:
            return None
        if params.get("workOnly") is True or params.get("modeOffOnly") is True:
            return None
        if merged.get("private") or merged.get("trace"):
            return None
        objs = cls._expand_policy_objects(params)
        if any(obj.get("dialogueOnly") is False or obj.get("workOnly") is True or obj.get("modeOffOnly") is True for obj in objs):
            return None
        if cls._has_strict_policy_block(objs):
            return None
        if any(bool(obj.get("shielded")) for obj in objs):
            return None
        bases = set()
        for obj in objs:
            if "dialogueBase" in obj:
                val = obj.get("dialogueBase")
                if val not in ("open", "work", "modeOff"):
                    return None
                bases.add(val)
        if len(bases) != 1:
            return None
        base = next(iter(bases))

        def _has_work(obj):
            return any(bool(obj.get(k)) for k in cls._WORK_EVIDENCE_KEYS) or obj.get("activeState") == 2

        def _has_mode_off(obj):
            raw_mode = obj.get("mode")
            return (
                any(bool(obj.get(k)) for k in cls._MODE_OFF_KEYS)
                or obj.get("modeOffOnly") is True
                or str(raw_mode or "").lower() == "off"
            )

        has_work = any(_has_work(obj) for obj in objs)
        has_mode_off = any(_has_mode_off(obj) for obj in objs)
        if has_work and has_mode_off:
            return None
        if base == "open" and (has_work or has_mode_off):
            return None
        if base == "work" and (not has_work or has_mode_off):
            return None
        if base == "modeOff" and (not has_mode_off or has_work):
            return None
        probe = cls._strip_allowed_base(params, base)
        return base if not privacy.protected(probe) else None

    def sync_privacy(self, conn, params):
        from . import retrieval
        retrieval.clear_prewarm_cache()
        sid = params.get("session_id")
        flags = privacy.permission_flags(params)
        key = "privacy:" + (privacy.digest("session", sid) if sid else "global")
        with privacy.cloud_dispatch_mutex, transaction(conn):
            previous = self._policy(conn, sid)
            merged = {**previous.get("flags", {}), **flags}
            policy = {**previous, "flags": merged, "blocked": any(merged.values())}
            if sid:
                expanded = self._expand_policy_objects(params)
                strict_blocked = self._has_strict_policy_block(expanded) or any(bool(obj.get("shielded")) for obj in expanded)
                policy["workOnly"] = (
                    params.get("workOnly") is True
                    and params.get("workLock") is True
                    and not params.get("dialogueOnly")
                    and not strict_blocked
                    and not merged.get("private")
                    and not merged.get("trace")
                    and not privacy.protected({**params, "workLock": False})
                )
                policy["modeOffOnly"] = (
                    params.get("modeOffOnly") is True
                    and params.get("workLock") is True
                    and not params.get("dialogueOnly")
                    and not strict_blocked
                    and not merged.get("private")
                    and not merged.get("trace")
                    and not privacy.protected({**params, "workLock": False, "modeOff": False, "mode_off": False, "mode": "active"})
                    and not policy["workOnly"]
                )
                dlg_base = (
                    None
                    if (policy["workOnly"] or policy["modeOffOnly"] or strict_blocked)
                    else self._dialogue_only_base(params, merged)
                )
                policy["dialogueOnly"] = dlg_base is not None
                policy["dialogueBase"] = dlg_base
                for field in privacy.SCOPE:
                    if field in params:
                        policy[field] = params[field]
                if "authVersion" in params and self._valid_auth_version(params.get("authVersion")):
                    policy["authVersion"] = params["authVersion"]
                else:
                    policy.pop("authVersion", None)
            changed = (
                any(previous.get(k) != policy.get(k) for k in privacy.SCOPE if k in previous)
                or previous.get("authVersion") != policy.get("authVersion")
                or bool(previous.get("blocked")) != policy["blocked"]
                or bool(previous.get("workOnly")) != bool(policy.get("workOnly"))
                or bool(previous.get("modeOffOnly")) != bool(policy.get("modeOffOnly"))
                or bool(previous.get("dialogueOnly")) != bool(policy.get("dialogueOnly"))
                or previous.get("dialogueBase") != policy.get("dialogueBase")
            )
            policy["epoch"] += int(changed)
            conn.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, encode(policy)))
            if sid and policy.get("binding_epoch"):
                stored = conn.execute("SELECT v FROM meta WHERE k=?", ("scope:" + sid,)).fetchone()
                rebound = previous.get("binding_epoch") not in (None, policy["binding_epoch"])
                if rebound or stored and tuple(json.loads(stored[0])) != privacy.scope(policy):
                    for table in ("memory_windows", "continuity_snapshots", "continuity_flushes"):
                        conn.execute(f"DELETE FROM {table} WHERE session_id=?", (sid,))
                    if stored and tuple(json.loads(stored[0])) != privacy.scope(policy):
                        conn.execute("DELETE FROM meta WHERE k=?", ("scope:" + sid,))
            if changed or policy["blocked"] or sid:
                for row in conn.execute(
                    "SELECT id,payload_json FROM llm_task_queue WHERE status IN ('pending','backoff','running','running_cloud')"
                ).fetchall():
                    data = json.loads(row[1])
                    if sid and data.get("session_id") != sid:
                        continue
                    if not changed and not policy["blocked"] and not any(
                        k in policy and data.get(k) != policy[k] for k in (*privacy.SCOPE, "authVersion")
                    ):
                        continue
                    conn.execute(
                        "UPDATE llm_task_queue SET status='rejected',payload_json='{}',last_error='privacy_revoked' WHERE id=?",
                        (row[0],),
                    )
                    abort = privacy.pop_dispatch(conn, row[0])
                    if abort:
                        try:
                            abort()
                        except Exception:
                            pass
        if sid:
            self._permissions[sid] = {**policy, "restrictions": merged}
        else:
            self._host_ready = True
        return self.privacy_status(conn, params)

    def _authorization(self, conn, payload):
        sid = payload.get("session_id")
        global_policy = self._policy(conn)
        local = self._policy(conn, sid) if sid else {}
        auth = {**self._permissions.get(sid, {}), **local}
        if global_policy.get("blocked") or local.get("blocked") or self._permissions.get(sid, {}).get("blocked"):
            raise TaskRejected("authorization changed")
        return auth, [global_policy["epoch"], local.get("epoch", 0)]

    def observe_permissions(self, params, blocked=False):
        sid = params.get("session_id")
        if not isinstance(sid, str) or not sid:
            return
        flags = privacy.permission_flags(params)
        if not blocked and not flags and not any(
            k in params for k in (*privacy.SCOPE, "authVersion", "cloud_allowed") if k != "session_id"
        ):
            return
        with privacy.cloud_dispatch_mutex:
            current = self._permissions.get(sid, {}).copy()
            restrictions = {**current.get("restrictions", {}), **flags}
            if blocked and not any(flags.values()):
                restrictions["external"] = True
            elif flags:
                restrictions.pop("external", None)
            current.update(restrictions=restrictions, blocked=any(restrictions.values()))
            for key in (*privacy.SCOPE, "authVersion", "cloud_allowed"):
                if key in params:
                    current[key] = params[key]
            self._permissions[sid] = current

    def cancel(self):
        with privacy.cloud_dispatch_mutex:
            self._cancel.set()
            if self.cloud_bridge is not None:
                self.cloud_bridge.abort_all()

    def enqueue(self, conn, kind, payload, *, key=None, priority=0, now=None):
        if not self.cloud_llm_enabled:
            return cloud_disabled()
        if kind not in TASK_KINDS:
            raise ValueError("unknown task kind")
        current, rev = self._authorization(conn, payload)
        if (privacy.protected_payload(payload) or current.get("blocked")
                or current.get("cloud_allowed") is False or payload.get("cloud_allowed") is False):
            raise TaskRejected("authorization changed")
        payload = dict(payload)
        for field in (*privacy.SCOPE, "authVersion"):
            if field in current:
                payload.setdefault(field, current[field])
        if any(rev):
            payload["privacyEpoch"] = rev
        payload_json = encode(payload)
        if len(payload_json) > 100_000 or security.contains_credential(payload_json) or has_credentials(payload):
            raise TaskRejected("task payload was rejected")
        now = time.time() if now is None else now
        with transaction(conn):
            current_epoch = privacy.epoch(conn)
            supplied = payload.get("forgetEpoch", current_epoch)
            if type(supplied) is not int or supplied != current_epoch:
                raise TaskRejected("forgotten_epoch_stale")
            if "forgetEpoch" not in payload:
                last = conn.execute("SELECT v FROM meta WHERE k='forget_last_at'").fetchone()
                stamp = payload.get("created_at", 0 if "window_id" in payload else now)
                if last and (type(stamp) not in (int, float) or not float(last[0]) <= stamp <= now + 300):
                    raise TaskRejected("forgotten_epoch_stale")
            payload = dict(payload, forgetEpoch=current_epoch)
            if key and kind == "window_distill":
                if payload.get("task_key", key) != key:
                    raise TaskRejected("task_key_mismatch")
                payload["task_key"] = key
            payload_json = encode(payload)
            if len(payload_json) > 100_000 or security.contains_credential(payload_json):
                raise TaskRejected("task payload was rejected")
            if privacy.forgotten(conn, task_key=key) or privacy.forgotten_payload(conn, payload):
                raise TaskRejected("forgotten")
            version = source_stamp(conn, payload)
            if (payload.get("reserved") or payload.get("kind") in ("boundary", "correction")
                    or payload.get("boundary") is True or payload.get("correction") is True):
                priority = max(priority, 2)
            if not self.cloud_llm_enabled:
                return cloud_disabled()
            cursor = conn.execute(
                "INSERT INTO llm_task_queue(task_kind,payload_json,created_at,updated_at,task_key,priority,source_stamp) "
                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(task_key) DO NOTHING",
                (kind, payload_json, now, now, key, priority, version),
            )
            if cursor.rowcount:
                return cursor.lastrowid
            row = conn.execute("SELECT id,task_kind,status FROM llm_task_queue WHERE task_key=?", (key,)).fetchone()
            if row["task_kind"] != kind:
                raise ValueError("task key already used by a different kind")
            return row["id"]

    def _verify(self, conn, row, payload, version, epoch, now):
        current = conn.execute("SELECT * FROM llm_task_queue WHERE id=?", (row["id"],)).fetchone()
        if (not current or current["status"] != "running_cloud"
                or any(current[k] != row[k] for k in ("task_kind", "payload_json", "source_stamp", "updated_at", "created_at"))
                or source_stamp(conn, payload) != version or privacy.forgotten_payload(conn, payload)
                or privacy.forgotten(conn, task_key=current["task_key"]) or current["task_key"] != row["task_key"]
                or type(payload.get("forgetEpoch", 0)) is not int
                or not 0 <= payload.get("forgetEpoch", 0) <= privacy.epoch(conn)):
            raise TaskRejected("source changed")
        if security.contains_credential(current["payload_json"]) or has_credentials(payload):
            raise TaskRejected("credential")
        if now - row["created_at"] >= 86400:
            raise TaskRejected("expired")
        sid = payload.get("session_id")
        auth, rev = self._authorization(conn, payload)
        if payload.get("privacyEpoch", [0, 0]) != rev:
            raise TaskRejected("authorization revoked")
        if (auth.get("blocked") or auth.get("cloud_allowed") is False or payload.get("cloud_allowed") is False
                or privacy.protected_payload(payload)
                or ("authVersion" in payload and "authVersion" in auth
                    and (type(payload["authVersion"]) is not type(auth["authVersion"])
                         or payload["authVersion"] != auth["authVersion"]))
                or any(str(payload[k]) != str(auth[k]) for k in privacy.SCOPE if k in payload and k in auth)):
            raise TaskRejected("authorization changed")
        if sid and all(payload.get(k) for k in privacy.SCOPE):
            stored = conn.execute("SELECT v FROM meta WHERE k=?", ("scope:" + sid,)).fetchone()
            if stored and tuple(json.loads(stored[0])) != privacy.scope(payload):
                raise TaskRejected("scope changed")

        payload["forgetEpoch"] = privacy.epoch(conn)
        return dict(
            sessionId=sid,
            bindingInstanceId=payload.get("binding_epoch"),
            authBaseVersion=payload.get("authVersion"),
            forgetEpoch=payload["forgetEpoch"],
            taskId=row["id"],
            privacyEpoch=rev,
        )

    def _invoke_cloud(self, conn, lock, verify, task_id, system, user, budget, revision=None):
        if revision is None:
            revision = self._cloud_revision
        bridge = self.cloud_bridge
        key = handle = None
        try:
            with ExitStack() as handoff:
                with lock:
                    handoff.enter_context(privacy.cloud_dispatch_mutex)
                    if revision != self._cloud_revision:
                        return cloud_disabled()
                    hold = self.route_hold()
                    if hold:
                        return {"error": hold}
                    with transaction(conn):
                        caller = verify()
                        if security.contains_credential(system, user):
                            raise TaskRejected("credential")
                        if self._cancel.is_set():
                            return {"error": "aborted"}
                        dispatch = privacy.dispatch_key(conn, task_id)
                try:
                    options = {}
                    if self.reasoning_effort is not None:
                        try:
                            params = inspect.signature(bridge.complete).parameters
                        except (TypeError, ValueError):
                            params = {}
                        if "reasoning_effort" in params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                        ):
                            options["reasoning_effort"] = self.reasoning_effort
                    if getattr(bridge, "requires_authorization", False) is True:
                        if not self._host_ready:
                            return {"error": "route_unavailable"}
                        if not all(caller[k] for k in ("sessionId", "bindingInstanceId", "authBaseVersion")):
                            return {"error": "missing_authorization"}
                        options["caller"] = caller
                    handle = bridge.complete(system, user, max_tokens=budget, defer=True, **options)
                except Exception:
                    return {"error": "network_error"}
                if isinstance(handle, dict):
                    return handle
                valid = getattr(bridge, "is_abort_handle", None)
                if not callable(valid) or not valid(handle) or not callable(getattr(bridge, "abort", None)):
                    return {"error": "network_error"}
                key = dispatch
                privacy.register_dispatch(key, lambda: bridge.abort(handle))
            try:
                return bridge.finish(handle)
            except Exception:
                return {"error": "network_error"}
        finally:
            if key is not None:
                privacy.unregister_dispatch(key)

    def drain_one(self, conn, prepare, apply, *, now=None, db_lock=None):
        if not self.cloud_llm_enabled:
            return cloud_disabled()
        database = check_connection(conn)
        directory = self.lock_dir or database.parent
        if self._cancel.is_set():
            return {"status": "cancelled"}
        clock = time.time if now is None else lambda: now
        lock = db_lock or nullcontext()
        try:
            with core_io._file_lock(allowed_path(directory / ".llm-cloud.lock"), deadline=time.monotonic() + 0.015):
                return self._consume(conn, prepare, apply, clock, lock)
        except TimeoutError:
            return {"status": "busy"}

    def _claim(self, conn, stamp):
        if not self.cloud_llm_enabled or self.route_status != "ready":
            return None
        if self._policy(conn).get("blocked") or (
            not self._host_ready
            and getattr(self.cloud_bridge, "requires_authorization", False) is True
            and self.cloud_bridge.can_serve()
        ):
            return None
        conn.execute(
            "UPDATE llm_task_queue SET next_attempt_at=0,transient_count=0 "
            "WHERE status='pending' AND last_error IN ('route_unavailable','route_unconfigured',"
            "'route_not_ready') AND next_attempt_at>0"
        )
        conn.execute(
            "UPDATE llm_task_queue SET status='pending',next_attempt_at=0,last_error='interrupted' "
            "WHERE status IN ('running','running_cloud')"
        )
        conn.execute(
            "UPDATE llm_task_queue SET status='rejected',payload_json='{}',last_error='expired',updated_at=? "
            "WHERE status='pending' AND created_at<=?",
            (stamp, stamp - 86400),
        )
        if stamp < self._open_until:
            return None
        candidate = conn.execute(
            """
            SELECT id,payload_json FROM llm_task_queue WHERE status='pending' AND next_attempt_at<=?
            ORDER BY (CASE WHEN priority>=2 THEN 2 WHEN (created_at+86400)-? <= 900 THEN 2
                WHEN priority>0 THEN 1 ELSE 0 END
                + MAX(0, CAST((?-created_at)/1800 AS INTEGER))) DESC, created_at, id LIMIT 1
            """,
            (stamp, stamp, stamp),
        ).fetchone()
        if not candidate:
            return None
        try:
            data = parse_json_object(candidate["payload_json"])
            _, rev = self._authorization(conn, data)
            if data.get("privacyEpoch", [0, 0]) != rev:
                raise TaskRejected("authorization revoked")
        except (TaskRejected, ValueError, TypeError, RecursionError):
            conn.execute(
                "UPDATE llm_task_queue SET status='rejected',payload_json='{}',"
                "last_error='admission_rejected',updated_at=? WHERE id=? AND status='pending'",
                (stamp, candidate["id"]),
            )
            return {"id": candidate["id"], "status": "rejected"}
        cursor = conn.execute(
            "UPDATE llm_task_queue SET status='running_cloud',updated_at=? "
            "WHERE id=? AND status='pending' AND next_attempt_at<=?",
            (stamp, candidate["id"], stamp),
        )
        if cursor.rowcount != 1:
            return None
        return conn.execute("SELECT * FROM llm_task_queue WHERE id=?", (candidate["id"],)).fetchone()

    def _consume(self, conn, prepare, apply, clock, lock):
        with lock, transaction(conn):
            hold = self.route_hold()
            if hold:
                return cloud_disabled() if hold == "cloud_disabled" else {"status": "idle", "skipped": hold}
            revision = self._cloud_revision
            row = self._claim(conn, clock())
            if row is None:
                return {"status": "idle"}
            if row["status"] == "rejected":
                return row
            epoch = privacy.epoch(conn)
        tid, kind = row["id"], row["task_kind"]
        if row["attempts"] >= MAX_ATTEMPTS:
            return self._retry(conn, row, "max_attempts", clock(), lock)
        try:
            payload = parse_json_object(row["payload_json"])
            with lock:
                version = row["source_stamp"] or source_stamp(conn, payload)
                if payload.get("forgetEpoch", 0) != epoch:
                    self._verify(conn, row, payload, version, epoch, clock())
                system, user = prepare(conn, kind, payload)

            def verify():
                return self._verify(conn, row, payload, version, epoch, clock())

            budget, repaired = 1024, False
            while True:
                response = self._invoke_cloud(conn, lock, verify, tid, system, user, budget, revision)
                if revision != self._cloud_revision:
                    response = cloud_disabled()
                obj, error, detail = decode_response(response, kind, payload)
                if error in ROUTE_HOLD:
                    return self._retry(conn, row, error, clock(), lock)
                if error not in TRANSIENT:
                    self._outages = self._open_until = 0
                if error == "truncated" and budget == 1024:
                    budget = 2048
                    continue
                if not error:
                    try:
                        with lock, transaction(conn):
                            verify()
                            if revision != self._cloud_revision:
                                error = "cloud_disabled"
                            elif self._cancel.is_set():
                                error = "aborted"
                            else:
                                saved = apply(conn, kind, payload, obj)
                                conn.execute(
                                    "UPDATE llm_task_queue SET status='done',payload_json='{}',"
                                    "updated_at=?,last_error=NULL,transient_count=0 WHERE id=?",
                                    (clock(), tid),
                                )
                                return {"id": tid, "status": "done", "result": saved, "channel": "cloud"}
                    except ModelContentError as exc:
                        error, detail = "invalid_json", str(exc)
                    except TaskRejected:
                        raise
                    except (ValueError, KeyError, TypeError) as exc:
                        error = "invalid_json"
                        detail = f"{kind} validation: {type(exc).__name__}"
                        if type(exc) is ValueError and re.fullmatch(r"[a-zA-Z ,_]{1,100}", str(exc)):
                            detail = str(exc)
                if error == "invalid_json" and not repaired:
                    repaired = True
                    system += f"\nCorrect this error: {detail}. Return one strict JSON object, no fences or commentary."
                    continue
                return self._retry(conn, row, error, clock(), lock)
        except TaskRejected:
            with lock, transaction(conn):
                self._reject_claim(conn, row, clock())
            return {"status": "rejected", "id": tid}
        except sqlite3.OperationalError:
            return self._retry(conn, row, "database_busy", clock(), lock)
        except (KeyError, TypeError, ValueError, RecursionError):
            return self._retry(conn, row, "invalid_json", clock(), lock)
        except Exception:
            return self._retry(conn, row, "processing_error", clock(), lock)

    @staticmethod
    def _reject_claim(conn, row, now):
        conn.execute(
            "UPDATE llm_task_queue SET status='rejected',payload_json='{}',updated_at=?,"
            "last_error='admission_rejected' WHERE id=? AND created_at=? "
            "AND (status='running_cloud' OR payload_json=?)",
            (now, row["id"], row["created_at"], row["payload_json"]),
        )

    def _retry(self, conn, row, error, now, lock):
        if error in ROUTE_HOLD:
            with lock, transaction(conn):
                changed = conn.execute(
                    "UPDATE llm_task_queue SET status='pending',last_error=?,updated_at=?,next_attempt_at=0 "
                    "WHERE id=? AND status='running_cloud' AND payload_json=? AND updated_at=?",
                    (error, now, row["id"], row["payload_json"], row["updated_at"]),
                )
            if not changed.rowcount:
                return {"status": "rejected", "id": row["id"]}
            return cloud_disabled() if error == "cloud_disabled" else {"status": "idle", "skipped": error}
        missing_auth = error == "missing_authorization"
        transient = not missing_auth and (error in TRANSIENT or error == "database_busy")
        attempts = min(MAX_ATTEMPTS, row["attempts"] + int(not transient))
        count = row["transient_count"] + 1 if transient else (row["transient_count"] if missing_auth else 0)
        failed = attempts >= MAX_ATTEMPTS
        delay = BACKOFF[min(row["attempts"], len(BACKOFF) - 1)] if missing_auth else 2 ** attempts
        if transient:
            delay = min(900, BACKOFF[min(count - 1, len(BACKOFF) - 1)] * random.uniform(0.95, 1.05))
            self._outages += 1
            if self._outages >= 3:
                self._open_until = now + min(delay, 60)
        with lock:
            busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
            conn.execute("PRAGMA busy_timeout=1000")
            try:
                with transaction(conn):
                    changed = conn.execute(
                        "UPDATE llm_task_queue SET status=?,attempts=?,transient_count=?,last_error=?,updated_at=?,"
                        "next_attempt_at=?,payload_json=CASE WHEN ? THEN '{}' ELSE payload_json END "
                        "WHERE id=? AND status='running_cloud' AND payload_json=?",
                        (
                            "failed" if failed else "pending",
                            attempts,
                            count,
                            error,
                            now,
                            0 if failed else now + delay,
                            failed,
                            row["id"],
                            row["payload_json"],
                        ),
                    )
                    if changed.rowcount != 1:
                        self._reject_claim(conn, row, now)
                        return {"id": row["id"], "status": "rejected"}
            finally:
                conn.execute(f"PRAGMA busy_timeout={busy}")
        return {"status": "failed" if failed else "retry", "id": row["id"], "error": error}
