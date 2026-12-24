"""Read-only memory policies and owner-local calendar conversions."""
import json
import time
from pathlib import Path
from types import MappingProxyType

from ._contracts import owner_date_py

_shared = json.loads((Path(__file__).with_name("_contracts") / "policy.json").read_text(encoding="utf-8"))
_recall = _shared["recall"]

TIME_POLICY = MappingProxyType({
    "default_timezone": _shared["ownerTimeZone"],
    "timezone_env": _shared["time"]["ownerZoneEnv"],
    "day_seconds": _shared["time"]["dayMs"] // 1000,
    "millisecond_threshold": _shared["time"]["millisecondThreshold"],
    "snapshot_check_seconds": 30, "sweep_seconds": 1800,
})
LOOP_POLICY = MappingProxyType({
    "grace_hours": 18, "care_grace_hours": 48, "default_hours": 12, "min_hours": 0.5,
    "max_hours": 168, "snapshot_limit": 10, "window_limit": 5, "summary_chars": 160,
    "soon_hours": 0.5, "tomorrow_hours": 24, "next_time_hours": 24,
    "default_morning_hour": 8, "default_evening_hour": 20,
})
MEMORY_POLICY = MappingProxyType({
    "near_duplicate_cosine": 0.86, "long_importance": 4, "promotion_days": 2,
    "cold_summary_chars": 160, "cold_matches": 3, "cold_timeout_ms": 12,
    "delivery_batch": 32, "passive_factor": 1.08, "t0_daily_limit": 25,
    "forgetSleepBudget": MappingProxyType({"batch": 5, "daily": 20}),
})
RECALL_POLICY = MappingProxyType({
    "pending_sessions": 256, "query_chars": 1000,
    "work_rerank": _recall["workRerank"],
    "work_cosine": _recall["workCosine"],
})

_zone = owner_date_py._zone


def owner_zone():
    return owner_date_py.owner_zone()


def owner_datetime(ts=None):
    return owner_date_py.owner_datetime(time.time() if ts is None else ts)


def owner_timestamp(wall_clock):
    """Interpret a naive wall clock in the configured zone, including local DST."""
    return owner_date_py.owner_timestamp(wall_clock)


def owner_date(value):
    """SQLite function for seconds, millisecond timestamps, or calendar dates."""
    return owner_date_py.owner_date(value)
