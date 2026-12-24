import hashlib
import math
import re
import time
import uuid
from datetime import timedelta

from .core import db as core_db, security, text as core_text
from .migrations.index import table_columns
from .policy import clean_turn, fiction_or_meta, private_text
from .policy_tuning import LOOP_POLICY, owner_datetime, owner_timestamp
from .schema import ensure_memory_schema, transaction

CARE_LOOP_EXPIRY_S = 14 * 86400
STALE_LOOP_EXPIRY_S = 7 * 86400
VALID_LOOP_KINDS = frozenset({"lf", "pr", "br", "prospective"})
VALID_LOOP_STATUSES = frozenset({"active", "consumed", "dismissed", "expired"})
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")


def _has_tables(conn):
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='prospective_loops'"
    ).fetchone()
    return bool(row)


def sanitize_text(text, *, max_chars=48):
    if not isinstance(text, str):
        return ""
    cleaned = " ".join(_CONTROL_RE.sub(" ", text).split()).strip()
    if not cleaned or security.contains_forbidden_char(cleaned) or security.contains_credential(cleaned):
        return ""
    return cleaned[:max_chars].strip()


def _now(value=None):
    return time.time() if value is None else _finite(value)


def _finite(value):
    if isinstance(value, bool):
        raise ValueError("invalid prospective time")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid prospective time") from exc
    if not math.isfinite(number):
        raise ValueError("invalid prospective time")
    return number


_NUMBER = r"[零〇一二两三四五六七八九十\d]{1,3}"
_CLOCK = re.compile(
    rf"(?P<day>明天|明|今早|今天|今晚|今夜|后天)(?P<period>凌晨|早上?|上午|中午|下午|傍晚|晚上?|夜里)?"
    rf"\s*(?P<hour>{_NUMBER})\s*(?:点|时|:|：)\s*(?:(?P<half>半)|(?P<minute>{_NUMBER})分?)?"
)
_DELAY = re.compile(rf"(?P<hours>{_NUMBER}|半)(?:个)?(?P<half>半)?小时(?:以|之)?后")
_OFFER = r"^\s*我来(?:画|写|查资料|整理|确认)"
_FUTURE = re.compile(
    r"明天|明早|明晚|后天|今晚|下次|等会儿?|一会儿?|待会儿?|稍后|晚点|小时后|答应你|说好了|我会|回去就|到时候|" + _OFFER
)
_PROMISE = re.compile(
    r"提醒你|叫你|喊你|帮你|给你|发你|带你|替你|问你|告诉你|催你|和你一起|跟你一起|" + _OFFER
)
_NEGATED = re.compile(
    r"不(?:能|会|要|用|想|打算|可以)|别再|没法|如果|假如|要是|能不能|可不可以|可以吗|你能|你会|你说"
)


def _number(value):
    if value.isdigit():
        return int(value)
    value = value.translate(str.maketrans("零〇一二两三四五六七八九", "001223456789"))
    if "十" in value:
        tens, _, ones = value.partition("十")
        value = (tens or "1") + (ones or "0")
    return int(value) if value.isdigit() else -1


def anchored_due_at(text, now):
    """Resolve calendar dates in owner wall time, and durations in elapsed seconds."""
    match = _DELAY.search(text)
    if match:
        hours = 0.5 if match["hours"] == "半" else _number(match["hours"])
        if match["half"]:
            hours += 0.5
        if 0 < hours <= LOOP_POLICY["max_hours"]:
            return now + hours * 3600
    match = _CLOCK.search(text)
    if match:
        day, period = match["day"], match["period"] or ""
        hour = _number(match["hour"])
        minute = 30 if match["half"] else _number(match["minute"] or "0")
        days = 1 if day.startswith("明") else 2 if day == "后天" else 0
        night = day in ("今晚", "今夜") or period in ("傍晚", "晚", "晚上", "夜里")
        if night and hour in (0, 12, 24):
            hour, days = 0, days + 1
        elif ((night or period == "下午") and 0 < hour < 12) or (period == "中午" and 0 < hour <= 5):
            hour += 12
        elif hour == 12 and period == "凌晨":
            hour = 0
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            wall = owner_datetime(now).replace(tzinfo=None, hour=hour, minute=minute, second=0, microsecond=0)
            return owner_timestamp(wall + timedelta(days=days))
    if re.search(r"等会儿?|一会儿?|待会儿?|稍后|晚点", text):
        return now + LOOP_POLICY["soon_hours"] * 3600
    if re.search(r"明早|明天早上|明晚|明天晚上|今晚", text):
        hour = LOOP_POLICY["default_evening_hour" if "晚" in text else "default_morning_hour"]
        wall = owner_datetime(now).replace(tzinfo=None, hour=hour, minute=0, second=0, microsecond=0)
        return owner_timestamp(wall + timedelta(days=0 if "今晚" in text else 1))
    if "明天" in text:
        return now + LOOP_POLICY["tomorrow_hours"] * 3600
    if "下次" in text:
        return now + LOOP_POLICY["next_time_hours"] * 3600
    return None


def event_stamp(value):
    if isinstance(value, str) and re.match(r"^\d{4}-\d\d-\d\d", value):
        from datetime import datetime
        from .policy_tuning import _zone
        wall = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if len(value) == 10:
            wall += timedelta(days=1)
        if wall.tzinfo is None:
            wall = wall.replace(tzinfo=_zone("Asia/Shanghai"))
        return wall.timestamp()
    stamp = _finite(value)
    return stamp / 1000 if stamp >= 1e11 else stamp


def event_end(text, now):
    """Latest end of the stated local period. Decline ambiguous future dates."""
    from datetime import datetime
    from .policy_tuning import _zone
    wall = datetime.fromtimestamp(now, _zone("Asia/Shanghai"))
    day = wall.replace(hour=0, minute=0, second=0, microsecond=0)
    if re.search(r"明年|下月|下个月|下下周|下星期|下礼拜|几天后|过几天|改天|跨周|某天|有空时|不确定哪天|择日|月底|下旬", text):
        raise ValueError("ambiguous date")
    sep = r"\s*(?:至|到|-|—|~|～)\s*"
    date = re.search(r"(?:(\d{4})[-年/])?(\d{1,2})[-月/](\d{1,2})[号日]?", text)
    week_re = r"(下|本|这)?(?:周|星期)([一二三四五六日天])"
    week = re.search(week_re, text)
    if date:
        year, month, num = date.groups()
        end = re.match(sep + r"(?:(\d{4})[-年/])?(?:(\d{1,2})[-月/])?(\d{1,2})[号日]?", text[date.end():])
        start = day.replace(year=int(year or day.year), month=int(month), day=int(num))
        day = start
        if end:
            last_month = int(end[2] or month)
            last_year = int(end[1] or (start.year + (last_month < start.month)))
            day = start.replace(year=last_year, month=last_month, day=int(end[3]))
            if day < start:
                raise ValueError("reversed date range")
        if not year and day.date() < wall.date():
            day = day.replace(year=day.year + 1)
    elif week:
        def weekday(match):
            return "一二三四五六日".index(match[2].replace("天", "日"))
        monday = day - timedelta(days=day.weekday())
        start = monday + timedelta(days=weekday(week) + (7 if week[1] == "下" else 0))
        end = re.match(sep + week_re, text[week.end():])
        day = start
        if end:
            day = (monday + timedelta(days=weekday(end) + (7 if end[1] == "下" else 0))
                   if end[1] else start + timedelta(days=(weekday(end) - weekday(week)) % 7))
            if day < start:
                raise ValueError("reversed weekday range")
        if not week[1] and not (end and end[1]) and day.date() < wall.date():
            day += timedelta(days=7)
    elif "下周" in text:
        return (day + timedelta(days=14 - day.weekday())).timestamp()
    else:
        day += timedelta(days=3 if "大后天" in text else 2 if "后天" in text else
                         1 if re.search("明天|明早|明晚|明日", text) else 0)
    span = re.search(rf"(上午|下午)({_NUMBER})点(?:到|至)({_NUMBER})点(?!半|{_NUMBER})", text)
    if span and not re.search(r"跨天|过夜|晚上|夜里", text):
        start, end = _number(span[2]), _number(span[3])
        if 0 < start < end <= 12:
            return (day + timedelta(hours=end + (12 if span[1] == "下午" and end < 12 else 0))).timestamp()
    period = 24
    if not re.search(r"晚上?|夜|跨天|过夜|到|至|[-~～]\d", text):
        period = 19 if "下午" in text else 14 if "中午" in text else 12 if re.search("早|上午", text) else 24
        if any(int(h) >= period for h in re.findall(r"(\d{1,2})(?=点|时|:|：)", text)):
            period = 24
    if "跨天" in text or "过夜" in text:
        period += 24
    duration = re.search(rf"({_NUMBER})天(?:后|结束|的|才|[，。]|$)", text)
    if duration and _number(duration[1]) > 0:
        period += 24 * _number(duration[1])
    return (day + timedelta(hours=period)).timestamp()


_TOPIC = re.compile(r"面试|考试|答辩|出差|体检|看病|手术|汇报|演讲|比赛|复试|复诊|复查|搬家|签约|高考|考研|笔试|发布|评审")
_REFUSAL = re.compile(
    r"(?:请)?避免(?:再)?(?:问|追问|提醒|过问)|不劳(?:你)?(?:问|追问|过问|提醒|费心)|"
    r"没(?:让|叫|要)(?:你)?(?:问|追问|提醒)|"
    r"(?:(?:别|不要|切勿|请勿|勿|莫)(?!忘)|不用|不必|不许|不准|无需|算了|禁止|不希望|不需要|不想)[^，,。；;！？!?\n]*?(?:问|追问|提醒|过问|提|管)"
)
_PERIOD = re.compile(
    r"(?:(?:\d{4}[-年/])?\d{1,2}[-月/]\d{1,2}[日号]?|(?:下|本)?(?:周|星期)[一二三四五六日天]|"
    r"早晨|大清早|清早|凌晨|半夜|午后|夜里|晚间|午间|早间|上午|早上|清晨|中午|下午|傍晚|晚上|今晚|明早|明晚|明日|今天|明天|大后天|后天|"
    r"(?:\d{1,2}|[一二两三四五六七八九十]{1,3})[点时:：](?:半|\d{1,2}分?)?)(?:到|至|[-—~～])?"
)


def topic(body):
    core = re.sub(r"[\W_]+", "", _PERIOD.sub("", core_text.normalize(body)))
    return re.sub(r"^(?:我|将要|要|有|参加|去|一场|一个)+", "", core) or core


def matter_key(body, event_at, intent_type="legacy_unknown"):
    from datetime import datetime
    from .policy_tuning import _zone
    wall = datetime.fromtimestamp(event_at, _zone("Asia/Shanghai"))
    if not (wall.hour or wall.minute or wall.second or wall.microsecond):
        wall -= timedelta(microseconds=1)
    return topic(body), wall.date().isoformat(), intent_type


def _matter(row):
    intent = row["intent_type"] if "intent_type" in row.keys() else "legacy_unknown"
    if (intent == "legacy_unknown" and "loop_instance_id" in row.keys() and not row["loop_instance_id"]
            and row["actor"] == "owner" and row["event_at"] and _TOPIC.search(row["body"])):
        intent = "event"
    return matter_key(row["body"], row["event_at"], intent)


def related(conn, row):
    """Count entries using the same local day and event core."""
    if not row["event_at"]:
        return [row]
    key = _matter(row)
    return [
        other for other in conn.execute(
            "SELECT * FROM prospective_loops WHERE session_id=? AND binding_epoch=? AND identity_scope=? "
            "AND actor=? AND event_at BETWEEN ? AND ?",
            (*[row[k] for k in ("session_id", "binding_epoch", "identity_scope", "actor")],
             row["event_at"] - 86400, row["event_at"] + 86400),
        )
        if other["event_at"] and _matter(other) == key
    ]


def aggregate(conn, row):
    group = related(conn, row)
    last = max(group, key=lambda x: x["last_followup_at"] or 0)
    return dict(
        row,
        related_ids=[x["id"] for x in group],
        related_instance_ids=[x["loop_instance_id"] for x in group if "loop_instance_id" in x.keys()],
        followup_cap=min(x["followup_cap"] for x in group),
        followup_count=sum(x["followup_count"] for x in group),
        cooldown_until=max((x["cooldown_until"] for x in group if "cooldown_until" in x.keys()), default=0),
        last_followup_at=last["last_followup_at"],
        last_followup_channel=last["last_followup_channel"],
        closed=any(x["status"] in ("consumed", "dismissed") for x in group),
    )


_CLOSE_REASONS = ("cancel", "refusal", "result", "repeat_dismissal")
_LOOP_SCOPE = ("session_id", "binding_epoch", "identity_scope")


def _matches_close(row, params):
    subject = params.get("topic")
    evidence = params.get("evidence_quote") or params.get("evidence")
    if (subject is not None and not isinstance(subject, str)
            or evidence is not None and not isinstance(evidence, str)):
        return False
    has_evidence = bool(evidence)
    subject = topic(subject or "")
    evidence = topic(evidence or "")
    core = topic(row["body"])
    if params.get("topic") and not subject:
        return False
    if subject:
        return len(subject) >= 2 and subject in core and (not has_evidence or subject in evidence)
    return min(len(core), len(evidence)) >= 2 and (core in evidence or evidence in core)


def _confirm_followup(conn, row, group, params, now):
    channel = params.get("channel")
    total = group["followup_count"]
    cap = min(2, group["followup_cap"])
    if (channel not in ("chat", "external")
            or (not row["event_at"] and row["intent_type"] not in ("care", "promise"))
            or now < max(row["event_at"] or 0, row["due_at"], group["cooldown_until"])):
        return False
    delay = min(12, max(6, _finite(params.get("delay_hours", 8)))) * 3600
    if total and (channel != "external" or group["last_followup_channel"] != "external"
                  or now < group["last_followup_at"] + delay):
        return False
    status = "consumed" if channel == "chat" else "expired" if total + 1 >= cap else "active"
    reason = {"consumed": "chat", "expired": "cap", "active": None}[status]
    cur = conn.execute(
        "UPDATE prospective_loops SET status=?,followup_count=followup_count+1,"
        "last_followup_channel=?,last_followup_at=?,due_at=?,updated_at=?,close_reason=? "
        "WHERE id=? AND loop_instance_id=? AND status='active' AND followup_count=?",
        (status, channel, now, now + delay, now, reason, row["id"], row["loop_instance_id"], row["followup_count"]),
    )
    return cur.rowcount == 1


def consume_action(conn, params):
    """Mutate at most one instance, and commit its receipt in the same transaction."""
    op = params.get("operation")
    if op == "activity":
        return {"ok": True, "paused": True, "updated": 0, "applied": False, "changed": []}
    if op != "delivery_miss" and params.get("reason") in _CLOSE_REASONS:
        op = "close"
    confirmed = op in ("confirmed", "followup")
    unchanged = {"ok": True, "updated": False if confirmed else 0, "ids": [], "changed": [], "applied": False}
    obsolete = {**unchanged, "status": "obsolete"}
    ident, instance = params.get("loop_id"), params.get("loop_instance_id")
    expected = params.get("expected")
    if op not in ("confirmed", "followup", "delivery_miss", "close"):
        return obsolete
    if type(ident) is not int or ident <= 0 or not isinstance(instance, str) or not instance.strip():
        return obsolete
    if (op != "delivery_miss" or "expected" in params) and (type(expected) is not int or expected < 0):
        return obsolete
    now = _now(params.get("now_sec"))
    action = None
    if confirmed and "action_id" in params:
        action = params["action_id"]
        if not isinstance(action, str) or not action.strip():
            raise ValueError("invalid followup receipt")
    if op == "delivery_miss" and params.get("delivery_key") is not None:
        key = params["delivery_key"]
        if not isinstance(key, str) or not key.strip():
            raise ValueError("invalid delivery_key")
        action = "miss:" + hashlib.sha256(key.encode()).hexdigest()

    ensure_memory_schema(conn)
    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM prospective_loops WHERE id=? AND loop_instance_id=?",
            (ident, instance),
        ).fetchone()
        if not row or any(str(params[k]) != row[k] for k in _LOOP_SCOPE if k in params):
            return obsolete
        if confirmed and not all(row[k] and k in params for k in _LOOP_SCOPE):
            return obsolete
        if action:
            previous = conn.execute(
                "SELECT ordinal FROM prospective_action_receipts "
                "WHERE loop_instance_id=? AND action_id=?",
                (instance, action),
            ).fetchone()
            if previous:
                if op == "delivery_miss" and previous[0] < 0:
                    return {
                        **unchanged,
                        "status": "already_applied",
                        "unconfirmed_delivery_count": row["unconfirmed_delivery_count"],
                        "cooldown_until": row["cooldown_until"],
                    }
                if not confirmed or previous[0] != expected:
                    return obsolete
                return {**unchanged, "applied": True, "status": "already_applied"}
        group = aggregate(conn, row)
        if (row["status"] != "active" or group["closed"]
                or expected is not None and expected != group["followup_count"]
                or confirmed and (group["followup_count"] >= min(2, group["followup_cap"])
                                  or row["expires_at"] is not None and now > row["expires_at"])):
            return obsolete

        ordinal = expected
        extra = {}
        cas = (ident, instance, row["followup_count"])
        if op == "close":
            reason = params.get("reason") or "close"
            if reason not in (*_CLOSE_REASONS, "close") or not _matches_close(row, params):
                return obsolete
            if (reason == "repeat_dismissal" and row["unconfirmed_delivery_count"] < 1
                    and row["followup_count"] < 1):
                return obsolete
            cur = conn.execute(
                "UPDATE prospective_loops SET status='dismissed',close_reason=?,updated_at=? "
                "WHERE id=? AND loop_instance_id=? AND status='active' AND followup_count=?",
                (reason, now, *cas),
            )
            applied = cur.rowcount == 1
        elif op == "delivery_miss":
            count = row["unconfirmed_delivery_count"] + 1
            until = row["cooldown_until"]
            if count >= 2:
                until = max(until, now + 86400)
            cur = conn.execute(
                "UPDATE prospective_loops SET unconfirmed_delivery_count=?,cooldown_until=?,updated_at=? "
                "WHERE id=? AND loop_instance_id=? AND status='active' AND followup_count=? "
                "AND unconfirmed_delivery_count=?",
                (count, until, now, *cas, count - 1),
            )
            applied = cur.rowcount == 1
            ordinal = -count
            extra = {"unconfirmed_delivery_count": count, "cooldown_until": until}
        else:
            applied = _confirm_followup(conn, row, group, params, now)
        if not applied:
            return {**unchanged, "status": "not_applied"}
        if action:
            conn.execute(
                "INSERT INTO prospective_action_receipts(loop_id,loop_instance_id,action_id,ordinal,applied_at) "
                "VALUES(?,?,?,?,?)",
                (ident, instance, action, ordinal, _now()),
            )
        return {
            "ok": True,
            "updated": True if confirmed else 1,
            "ids": [ident],
            "changed": [ident],
            "applied": True,
            "status": "applied",
            **extra,
        }


def followup(conn, params):
    """Preserve the list return value for direct Python callers."""
    if not params.get("loop_instance_id") and type(params.get("loop_id")) is int:
        row = conn.execute(
            "SELECT loop_instance_id FROM prospective_loops WHERE id=?",
            (params["loop_id"],),
        ).fetchone()
        if row and row["loop_instance_id"]:
            params = {**params, "loop_instance_id": row["loop_instance_id"]}
    return consume_action(conn, params)["changed"]


class ProspectiveDateError(ValueError):
    """Only schedule validation errors may be skipped by a window."""


_DATE_CUE = re.compile(
    r"今[天晚早夜日]|明[天日早晚年]|后天|下月|下个月|下周|下星期|下礼拜|几天后|过几天|改天|跨周|某天|有空时|不确定哪天|择日|月底|下旬|"
    r"(?:周|星期)[一二三四五六日天]|\d+[-月/]\d+|上午|下午|晚上|中午|点"
)


def _schedule(item, now, actor, kind, body, quote, source, intent, calendar_event):
    due_at = item.get("due_at")
    if due_at is None:
        due_hours = _finite(item.get("due_hours", LOOP_POLICY["default_hours"]))
        due_hours = max(LOOP_POLICY["min_hours"], min(LOOP_POLICY["max_hours"], due_hours))
        due_at = anchored_due_at(quote + "\n" + body, now)
        if due_at is None:
            due_at = now + due_hours * 3600
    due_at = _finite(due_at)
    scope = tuple(
        str(item.get(k)) if item.get(k) is not None else None
        for k in ("session_id", "binding_epoch", "identity_scope")
    )
    scoped = all(scope) and bool(item.get("source_turn"))
    event = None
    undated = intent in ("care", "promise") and not calendar_event and item.get("event_at", due_at) is None
    if scoped and not undated:
        event = event_stamp(item.get("event_at", due_at))
        if calendar_event:
            when = next((t for t in (quote, source) if t and _DATE_CUE.search(t)), item.get("body") or body)
            event = max(event_end(when, now), event_stamp(item.get("event_at", 0)))
            if item.get("due_at") is None:
                due_at = event
        due_at = max(due_at, event)
    grace = CARE_LOOP_EXPIRY_S if kind in ("lf", "pr") or actor == "assistant" else STALE_LOOP_EXPIRY_S
    expires = item.get("expires_at")
    expires_at = _finite(due_at + grace if expires is None else min(_finite(expires), due_at + grace))
    return scope, scoped, event, due_at, expires_at


def upsert_prospective_loop(conn, item, *, source_user_text=None, source_assistant_text=None, now=None):
    """Store one follow-up. The speaker comes from the verified source channel."""
    if not isinstance(item, dict):
        return None
    now = _now(now)
    kind = str(item.get("kind") or "prospective").strip()
    if kind not in VALID_LOOP_KINDS:
        kind = "prospective"
    actor = item.get("actor", "owner")
    source = None
    if source_user_text is not None:
        source, actor = source_user_text, "owner"
    elif source_assistant_text is not None:
        source, actor = source_assistant_text, "assistant"
    if actor not in ("owner", "assistant"):
        raise ValueError("invalid prospective actor")
    body = str(item.get("body") or item.get("summary") or "").strip()
    if security.contains_credential(body):
        return None
    from .privacy_guard import forgotten_turn
    if actor == "owner" and forgotten_turn(conn, source_user_text or body):
        return None
    if actor == "owner" and any(
        _REFUSAL.search(c) for c in re.split(r"[，,。；;！？!?\n]", (source_user_text or "") + "\n" + body)
    ):
        return None
    clean_body = sanitize_text(body, max_chars=LOOP_POLICY["summary_chars"])
    if len(clean_body) < 2:
        return None
    quote = ""
    if source is not None:
        quote = str(item.get("evidence_quote") or "").strip()
        if not quote or quote not in source or fiction_or_meta(quote) or security.contains_credential(quote):
            return None
    body = clean_body
    calendar_event = item.get("calendar_event") is True or (actor == "owner" and bool(_TOPIC.search(body + quote)))
    intent = item.get("intent_type")
    if intent is None:
        intent = (
            "event" if calendar_event else "promise" if kind == "pr"
            else "care" if item.get("care") is True else "legacy_unknown"
        )
    if intent not in ("care", "event", "promise", "legacy_unknown"):
        return None
    try:
        scope, scoped, event, due_at, expires_at = _schedule(
            item, now, actor, kind, body, quote, source, intent, calendar_event
        )
    except (ValueError, OverflowError, OSError, TypeError) as exc:
        raise ProspectiveDateError("ambiguous_date" if str(exc) == "ambiguous date" else "invalid_date") from exc
    identity = f"{kind}:{body}" if actor == "owner" else f"assistant:{kind}:{body}"
    if intent != "legacy_unknown":
        identity = f"{intent}:{identity}"
    raw_key = str(item.get("loop_key") or "").strip()
    if security.contains_forbidden_char(raw_key):
        raise ValueError("forbidden_char rejected")
    if security.contains_credential(raw_key):
        raise ValueError("credential rejected")
    loop_key = raw_key or hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    if scoped and source_assistant_text is None:
        identity = repr((actor, matter_key(body, event if event is not None else due_at, intent), scope))
        loop_key = hashlib.sha256(identity.encode()).hexdigest()
    ensure_memory_schema(conn)
    with transaction(conn):
        if scoped and actor == "owner" and event:
            prior = related(
                conn,
                dict(
                    session_id=scope[0],
                    binding_epoch=scope[1],
                    identity_scope=scope[2],
                    actor=actor,
                    event_at=event,
                    body=body,
                    intent_type=intent,
                ),
            )
            if prior:
                canonical = min(prior, key=lambda r: r["id"])
                if canonical["status"] == "active" and event > canonical["event_at"]:
                    conn.execute(
                        "UPDATE prospective_loops SET event_at=?,due_at=max(due_at,?),"
                        "expires_at=max(expires_at,?),updated_at=? WHERE id=?",
                        (event, due_at, expires_at, now, canonical["id"]),
                    )
                    canonical = conn.execute(
                        "SELECT * FROM prospective_loops WHERE id=?", (canonical["id"],)
                    ).fetchone()
                return aggregate(conn, canonical)
        conn.execute(
            "INSERT INTO prospective_loops(id,loop_instance_id,loop_key,kind,intent_type,body,due_at,expires_at,status,"
            "created_at,updated_at,actor,session_id,binding_epoch,identity_scope,event_at,followup_cap) "
            "VALUES(?,?,?,?,?,?,?,?,'active',?,?,?,?,?,?,?,?) "
            "ON CONFLICT(loop_key) DO UPDATE SET body=excluded.body, kind=excluded.kind, due_at=excluded.due_at, "
            "event_at=CASE WHEN prospective_loops.event_at IS NULL THEN prospective_loops.event_at ELSE excluded.event_at END, "
            "expires_at=excluded.expires_at, status='active', updated_at=excluded.updated_at "
            "WHERE (prospective_loops.event_at IS NULL "
            "OR (prospective_loops.actor='assistant' AND prospective_loops.intent_type='promise' "
            "AND prospective_loops.event_at=prospective_loops.due_at)) "
            "AND prospective_loops.actor=excluded.actor "
            "AND prospective_loops.intent_type=excluded.intent_type AND prospective_loops.status NOT IN ('consumed','dismissed')",
            (
                core_db.next_row_id(conn, "prospective_loops"),
                uuid.uuid4().hex,
                loop_key,
                kind,
                intent,
                body,
                due_at,
                expires_at,
                now,
                now,
                actor,
                *scope,
                event,
                min(2, max(1, int(item.get("followup_cap", 2)))),
            ),
        )
        row = conn.execute(
            "SELECT * FROM prospective_loops WHERE loop_key=? AND actor=? AND intent_type=?",
            (loop_key, actor, intent),
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE meta SET v=max(cast(v AS INTEGER),?) WHERE k='erased_max:prospective_loops'",
                (row["id"],),
            )
        return dict(row) if row else None


def assistant_sentences(text):
    """Keep future-looking assistant sentences out of the owner's evidence channel."""
    if not isinstance(text, str) or not clean_turn(text) or fiction_or_meta(text):
        return []
    sentences = []
    for part in re.split(r"[。！!\n]+", text):
        if not _FUTURE.search(part) or re.search(r"[?？]", part):
            continue
        action = _PROMISE.search(part)
        if not _NEGATED.search(part[:action.start()] if action else part):
            sentences.append(part.strip())
    return sentences


def record_assistant_promises(conn, texts, *, now, suggestions=None, recorded=None, scope=None, skips=None):
    """Use a direct utterance as the identity for both fallback and model extraction."""
    models = suggestions if isinstance(suggestions, list) else []
    ids = []
    for text in texts:
        for sentence in assistant_sentences(text):
            matched = next(
                (
                    it for it in models
                    if isinstance(it, dict)
                    and isinstance(it.get("evidence_quote"), str)
                    and it["evidence_quote"].strip()
                    and it["evidence_quote"] in sentence
                ),
                None,
            )
            if not matched and not _PROMISE.search(sentence):
                continue
            timestamp = (recorded or {}).get(sentence, (recorded or {}).get(text, now))
            identity = f"assistant:{owner_datetime(timestamp).date()}:{sentence}"
            loop_key = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
            if scope and scope.get("identity_scope") and scope.get("binding_epoch") is not None:
                turn = (scope.get("assistant_turn_ids") or {}).get(text) or scope.get("turn_id") or str(timestamp)
                identity = repr(
                    (identity, turn, timestamp, scope.get("session_id"), scope["identity_scope"], scope["binding_epoch"])
                )
                loop_key = hashlib.sha256(identity.encode()).hexdigest()
            previous = conn.execute(
                "SELECT id,created_at FROM prospective_loops WHERE loop_key=?", (loop_key,)
            ).fetchone()
            if previous and not matched:
                ids.append(previous["id"])
                continue
            item = {"loop_key": loop_key, "kind": "pr", "body": sentence, "evidence_quote": sentence}
            if scope and scope.get("identity_scope") and scope.get("binding_epoch") is not None:
                item.update({k: scope.get(k) for k in ("session_id", "identity_scope", "binding_epoch")})
                item["source_turn"] = turn
            if matched:
                if matched.get("body") and sanitize_text(matched["body"]):
                    item["body"] = matched["body"]
                if matched.get("due_hours") is not None:
                    item["due_hours"] = matched["due_hours"]
            try:
                row = upsert_prospective_loop(
                    conn,
                    item,
                    source_assistant_text=text,
                    now=previous["created_at"] if previous else timestamp,
                )
            except ProspectiveDateError as exc:
                if skips is not None:
                    skips.append({"actor": "assistant", "index": len(ids) + len(skips), "reason": str(exc)})
                continue
            if row:
                ids.append(row["id"])
            if len(ids) >= LOOP_POLICY["window_limit"]:
                return ids
    return ids


def _due_rows(conn, now, limit, allow_private):
    columns = table_columns(conn, "prospective_loops")
    defaults = {
        "actor": "'owner'",
        "intent_type": "'legacy_unknown'",
        "unconfirmed_delivery_count": "0",
        "cooldown_until": "0",
    }
    missing = "".join(f", {value} AS {name}" for name, value in defaults.items() if name not in columns)
    table = f"(SELECT *{missing} FROM prospective_loops)" if missing else "prospective_loops"
    rows = conn.execute(
        f"SELECT * FROM {table} "
        "WHERE status='active' AND due_at<=? AND cooldown_until<=? AND (expires_at IS NULL OR expires_at>=?) "
        "AND ?-due_at<=CASE WHEN actor='assistant' OR kind IN ('lf','pr') THEN ? ELSE ? END "
        "ORDER BY due_at,id",
        (now, now, now, now, CARE_LOOP_EXPIRY_S, STALE_LOOP_EXPIRY_S),
    )
    result = []
    seen = set()
    for row in rows:
        if "event_at" in row.keys() and (
            row["event_at"] or (row["session_id"] and row["intent_type"] in ("care", "promise"))
        ):
            row = aggregate(conn, row)
            if row["closed"] or row["cooldown_until"] > now or row["id"] in seen:
                continue
            seen.update(row["related_ids"])
        if "event_at" in row.keys() and (
            (row["event_at"] or 0) > now or row["followup_count"] >= min(2, row["followup_cap"])
        ):
            continue
        if not allow_private and private_text(row["body"]):
            continue
        result.append(dict(row))
        if len(result) == limit:
            break
    return result


def due_prospective_loops(conn, now_sec=None, *, allow_private=True):
    if not _has_tables(conn):
        return []
    now = _now(now_sec)
    return [
        {
            "id": r["id"],
            "loop_instance_id": r.get("loop_instance_id"),
            "kind": r["kind"],
            "summary": r["body"],
            "due_at": r["due_at"],
            "actor": r["actor"],
            "intent_type": r["intent_type"],
            "unconfirmed_delivery_count": r["unconfirmed_delivery_count"],
            "cooldown_until": r["cooldown_until"],
            **(
                {
                    k: r[k]
                    for k in (
                        "related_ids",
                        "related_instance_ids",
                        "event_at",
                        "expires_at",
                        "session_id",
                        "binding_epoch",
                        "identity_scope",
                        "followup_count",
                        "followup_cap",
                        "last_followup_at",
                        "last_followup_channel",
                    )
                }
                if "related_ids" in r
                else {}
            ),
        }
        for r in _due_rows(conn, now, LOOP_POLICY["snapshot_limit"], allow_private)
    ]


def list_due_prospective_loops(conn, now_sec=None, *, limit=3, allow_private=True, read_only=False):
    if not _has_tables(conn):
        return []
    now = _now(now_sec)
    if not read_only:
        with transaction(conn):
            conn.execute(
                "UPDATE prospective_loops SET status='expired', updated_at=? WHERE status='active' AND "
                "(expires_at<? OR ?-due_at>CASE WHEN actor='assistant' OR kind IN ('lf','pr') THEN ? ELSE ? END)",
                (now, now, now, CARE_LOOP_EXPIRY_S, STALE_LOOP_EXPIRY_S),
            )
    return _due_rows(conn, now, max(1, min(LOOP_POLICY["snapshot_limit"], int(limit))), allow_private)


def consume_prospective_loop(conn, loop_id, now_sec=None):
    """Claim a loop once. A concurrent or repeated claim leaves the first timestamp intact."""
    return mark_prospective_loop(conn, loop_id, "consumed", now_sec=now_sec)


def mark_prospective_loop(conn, loop_id, status, now_sec=None, *, instance=None, legacy_only=False):
    if status not in VALID_LOOP_STATUSES:
        raise ValueError("invalid prospective loop status")
    ensure_memory_schema(conn)
    now = _now(now_sec)
    with transaction(conn):
        cur = conn.execute(
            "UPDATE prospective_loops SET status=?, updated_at=? WHERE id=? AND status='active' AND status<>? "
            "AND (? IS NULL OR loop_instance_id=?) "
            "AND (NOT ? OR (session_id IS NULL AND binding_epoch IS NULL AND identity_scope IS NULL "
            "AND intent_type='legacy_unknown'))",
            (status, now, int(loop_id), status, instance, instance, legacy_only),
        )
        return cur.rowcount == 1
