"""Owner-local calendar conversions, including hosts without an IANA database."""
import json
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_path = Path(__file__).resolve().with_name("owner-date.json")
if not _path.is_file():  # In tooling the data lives two levels above shared/domain.
    _path = _path.parents[2] / "contracts" / _path.name
_calendar = json.loads(_path.read_text(encoding="utf-8"))
_days = _calendar["relativeDays"]
RELATIVE_DAYS_ZH = dict(_days)
RELATIVE_DAYS_EN = dict(_calendar.get("relativeDaysEn", {}))
_relative = re.compile("|".join(sorted(_days, key=len, reverse=True)))
_date_in_text = re.compile(_calendar["calendarDate"])
_iso = re.compile(_calendar["iso"], re.I)
_numeric = re.compile(_calendar["numeric"])
_offset = re.compile(_calendar["offset"], re.I)
_anchored = re.compile(_calendar["existingAnchor"])
EXISTING_ANCHOR = _anchored


@lru_cache(maxsize=32)
def _zone(name):
    if not name:
        return None
    match = _offset.fullmatch(name)
    if match:
        hours, minutes = int(match[2]), int(match[3] or 0)
        if hours >= 24 or minutes >= 60:
            return None
        delta = timedelta(hours=hours, minutes=minutes)
        return timezone(-delta if match[1] == "-" else delta)
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        minutes = _calendar["fallbackOffsetMinutes"].get(name)
        return timezone(timedelta(minutes=minutes)) if minutes is not None else None


def owner_zone(zone=None):
    return (_zone((zone or "").strip()) or _zone(os.environ.get(_calendar["zoneEnv"], "").strip())
            or _zone(_calendar["ownerTimeZone"]))


def owner_datetime(ts=None, zone=None):
    stamp = time.time() if ts is None else float(ts)
    if stamp > _calendar["msThreshold"]:
        stamp /= 1000
    # Windows' C runtime has a smaller timestamp range than datetime.
    instant = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=stamp)
    return instant.astimezone(owner_zone(zone))


def owner_timestamp(wall_clock, zone=None):
    if wall_clock.tzinfo is None:
        wall_clock = wall_clock.replace(tzinfo=owner_zone(zone))
    return wall_clock.timestamp()


def owner_date(value, zone=None):
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, date):
            return value.isoformat()
        elif isinstance(value, str) and not _numeric.fullmatch(value.strip()):
            text = value.strip()
            parts = _iso.fullmatch(text)
            if not parts:
                match = _date_in_text.fullmatch(text)
                return date(*map(int, match.groups())).isoformat() if match and match[1] else None
            if parts[5] and len(parts[5]) > 1 and _zone(parts[5]) is None:
                return None
            dt = datetime.fromisoformat(text.upper())
        else:
            dt = owner_datetime(value, zone)
        if dt.tzinfo is not None:
            dt = dt.astimezone(owner_zone(zone))
        return dt.date().isoformat()
    except (OSError, OverflowError, ValueError, TypeError):
        return None


def relative_day_offset(text):
    match = _relative.search(str(text or ""))
    return _days[match[0]] if match else None


def _shift(day, count):
    try:
        return (date.fromisoformat(day) + timedelta(days=count)).isoformat()
    except (ValueError, OverflowError):
        return None


def parse_owner_date(raw, now=None, zone=None):
    text = str(raw if raw is not None else "").strip()
    if _iso.fullmatch(text) or _numeric.fullmatch(text):
        return owner_date(text, zone)
    match = _date_in_text.search(text)
    today = owner_date(time.time() if now is None else now, zone)
    if match:
        year = match[1] or (today and today[:4])
        try:
            return date(int(year), int(match[2]), int(match[3])).isoformat() if year else None
        except ValueError:
            return None
    delta = relative_day_offset(text)
    return _shift(today, delta) if today and delta is not None else None


def anchor_relative_days(raw, reference, zone=None):
    day = owner_date(reference, zone)
    target = None

    def anchor(match):
        nonlocal target
        actual = day and _shift(day, _days[match[0]])
        if not actual:
            return match[0]
        target = target or actual
        if _anchored.match(match.string[match.end():]):
            return match[0]
        return match[0] + "(" + actual[5:] + ")"

    text = _relative.sub(anchor, str(raw or ""))
    return {"text": text, "targetDate": target}
