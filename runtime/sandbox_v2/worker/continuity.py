from .. import continuity


def pre_compact_flush(self, params):
    if self._no_trace(params):
        return {"ok": False, "skipped": "no_trace_mode"}
    source_seq_to = self._integer(params, "source_seq_to", None, -1, 2**53)
    # Keep the initial projection at -1 so the first real event (0)
    # remains a strictly newer source sequence.
    source_seq_from = self._integer(params, "source_seq_from", min(0, source_seq_to), -1, 2**53)
    episode_version = (0 if params.get("active_episode_ver") is None else
                       self._integer(params, "active_episode_ver", None, 0, 2**53))
    result = continuity.pre_compact_flush(
        self._conn, session_id=self._session(params), window_id=self._text(params, "window_id"),
        source_seq_from=source_seq_from, source_seq_to=source_seq_to,
        read_scope=params, level=self._text(params, "level", "soft"), rolling_state=params.get("rolling_state", {}),
        active_episode_ver=episode_version,
        private_mode=self._private(params),
    )
    if result.get("memory_ids"):
        self._dirty.set()
    return result


def fetch_enrichment(self, params):
    return continuity.fetch_enrichment(
        self._conn, session_id=self._session(params), kind=self._text(params, "kind", ""),
        profile_id=params.get("profile_id"), identity_scope=params.get("identity_scope"),
        binding_epoch=params.get("binding_epoch"), auth_version=params.get("authVersion"),
        zone=self._text(params, "zone", "global"), max_items=self._integer(params, "max_items", 5, 0, 5),
        private_mode=self._private(params), shielded=self._shielded(params),
    )


def sync_snapshot(self, params):
    if self._no_trace(params):
        return {"ok": False, "skipped": "no_trace_mode"}
    return continuity.sync_snapshot(
        self._conn, session_id=self._session(params),
        source_seq=self._integer(params, "source_seq", None, -1, 2**53),
        revision=self._integer(params, "revision", None, 0, 2**53),
        snapshot=params.get("snapshot", params.get("rolling_state", {})), private_mode=self._private(params),
    )
