"""Complete SQL statements for the physical memory store."""

TIERS = ("L0_hot", "L1_active", "L2_ref", "L2_skill", "L2_snapshot")
KINDS = ("correction", "boundary", "preference", "howto", "fact", "episode",
         "state", "relation")
ZONES = ("global", "work", "daily", "private")
RETENTION = {
    "T0_1d": (0.5, 1, 60), "T1_7d": (3.5, 7, 100), "T2_14d": (10, 14, 150),
    "L_long": (90, None, 1000), "L_pinned": (90, None, None),
}
ACTORS = ("user", "hot_sync", "seed", "agent_auto")
PROTECTED = {"correction", "boundary"}

CTX = "local-0.6b-ctx-v1"
RAW = "local-0.6b-raw-v1"
BACKENDS = (CTX, RAW)

CHUNK_UPDATE = ("UPDATE OF id,mem_id,doc_id,source,heading,heading_full,text,n_chars,mtime,privacy,"
                "content_hash,fts_text,created_at,status,chunk_index,chunk_total,section_prefix,"
                "index_heading,fts_demark,tier,zone,write_actor,retention_tier,sub_zones,kind")

_TAGS = {
    "tier": f"TEXT NOT NULL DEFAULT 'L1_active' CHECK(tier IN {TIERS})",
    "zone": f"TEXT NOT NULL DEFAULT 'global' CHECK(zone IN {ZONES})",
    "write_actor": f"TEXT NOT NULL DEFAULT 'seed' CHECK(write_actor IN {ACTORS})",
    "retention_tier": f"TEXT NOT NULL DEFAULT 'L_long' CHECK(retention_tier IN {tuple(RETENTION)})",
    "sub_zones": "TEXT NOT NULL DEFAULT '[]'",
}

COLUMNS = {
    "retire_ledger": {
        "event_version": "TEXT",
    },
    "hot_proposals": {
        "canonical_path": "TEXT",
        "existed_before": "INTEGER",
    },
    "memories": {
        **_TAGS,
        "manual_id": "TEXT",
        "manual_revision": "TEXT",
        "manual_origin": "TEXT",
        "recall_day_key": "TEXT NOT NULL DEFAULT ''",
        "bare_anaphora_capped": "INTEGER NOT NULL DEFAULT 0",
        "observed_days_json": "TEXT NOT NULL DEFAULT '[]'",
        "observed_at": "TEXT",
        "cross_day_hits": "INTEGER NOT NULL DEFAULT 0",
    },
    "chunks": {
        **_TAGS,
        "kind": f"TEXT NOT NULL DEFAULT 'fact' CHECK(kind IN {KINDS})",
        "index_revision": "TEXT NOT NULL DEFAULT ''",
        "fts_demark": "INTEGER NOT NULL DEFAULT 0",
    },
    "llm_task_queue": {
        "transient_count": "INTEGER NOT NULL DEFAULT 0",
        "source_stamp": "TEXT",
    },
    "prospective_loops": {
        "loop_instance_id": "TEXT",
        "session_id": "TEXT",
        "binding_epoch": "TEXT",
        "identity_scope": "TEXT",
        "event_at": "REAL",
        "followup_count": "INTEGER NOT NULL DEFAULT 0",
        "followup_cap": "INTEGER NOT NULL DEFAULT 2",
        "last_followup_at": "REAL",
        "last_followup_channel": "TEXT",
        "close_reason": "TEXT",
        "intent_type": "TEXT NOT NULL DEFAULT 'general'",
        "unconfirmed_delivery_count": "INTEGER NOT NULL DEFAULT 0",
        "cooldown_until": "REAL NOT NULL DEFAULT 0",
        "actor": "TEXT NOT NULL DEFAULT 'owner'",
    },
}

ADDITIONS = {
    table: {name: f"ALTER TABLE {table} ADD COLUMN {name} {declaration};"
            for name, declaration in fields.items()}
    for table, fields in COLUMNS.items()
}


def _fields(table):
    return ",\n        ".join(f"{key} {decl}" for key, decl in COLUMNS[table].items())


def _create(table, *columns):
    return f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(columns)});"


CORE = (
    _create("meta", "k TEXT PRIMARY KEY", "v TEXT"),
    _create("docs", "source TEXT PRIMARY KEY", "abs_path TEXT", "mtime REAL", "sha1 TEXT",
            "n_chunks INTEGER DEFAULT 0", "privacy TEXT DEFAULT 'normal'", "n_chars INTEGER DEFAULT 0",
            "updated_at TEXT"),
    _create("memories", "id INTEGER PRIMARY KEY", "kind TEXT NOT NULL", "subject TEXT NOT NULL",
            "body TEXT NOT NULL", "detail TEXT", "importance INTEGER DEFAULT 3", "salience REAL DEFAULT 1.0",
            "source_path TEXT", "source_kind TEXT", "privacy TEXT DEFAULT 'normal'", "created_at TEXT NOT NULL",
            "updated_at TEXT NOT NULL", "last_used_at TEXT", "use_count INTEGER DEFAULT 0",
            "status TEXT DEFAULT 'live'", "superseded_by INTEGER", "content_hash TEXT", "meta TEXT",
            _fields("memories")),
    "CREATE INDEX IF NOT EXISTS idx_mem_subject ON memories(subject, kind, status);",
    "CREATE INDEX IF NOT EXISTS idx_mem_status ON memories(status, updated_at);",
    "CREATE INDEX IF NOT EXISTS idx_mem_hash ON memories(content_hash);",
    _create("chunks", "id INTEGER PRIMARY KEY", "mem_id INTEGER", "doc_id INTEGER", "source TEXT NOT NULL",
            "heading TEXT", "text TEXT NOT NULL", "n_chars INTEGER", "mtime TEXT", "privacy TEXT DEFAULT 'normal'",
            "content_hash TEXT", "fts_text TEXT", "created_at TEXT", "status TEXT DEFAULT 'live'",
            "heading_full TEXT", "chunk_index INTEGER DEFAULT 0", "chunk_total INTEGER DEFAULT 1",
            "parent_id INTEGER", "section_prefix TEXT", "index_heading TEXT", _fields("chunks")),
    "CREATE INDEX IF NOT EXISTS idx_chunk_src ON chunks(source);",
    "CREATE INDEX IF NOT EXISTS idx_chunk_hash ON chunks(source, content_hash);",
    "CREATE INDEX IF NOT EXISTS idx_chunk_status ON chunks(status);",
    _create("vectors", "chunk_id INTEGER NOT NULL", "backend TEXT NOT NULL", "dim INTEGER NOT NULL",
            "vec BLOB NOT NULL", "PRIMARY KEY (chunk_id, backend)"),
    _create("edges", "src_id INTEGER", "dst_id INTEGER", "type TEXT", "weight REAL",
            "PRIMARY KEY (src_id, dst_id, type)"),
    "CREATE INDEX IF NOT EXISTS idx_edge_src ON edges(src_id);",
    "CREATE INDEX IF NOT EXISTS idx_edge_dst ON edges(dst_id);",
    _create("oplog", "id INTEGER PRIMARY KEY", "ts TEXT", "op TEXT", "target TEXT", "payload TEXT"),
    "CREATE INDEX IF NOT EXISTS idx_oplog_op ON oplog(op, ts);",
    'CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, heading, tokenize = "unicode61 remove_diacritics 2");',
    _create("retire_ledger", "id INTEGER PRIMARY KEY AUTOINCREMENT", "target_type TEXT NOT NULL",
            "target_key TEXT NOT NULL", "source_path TEXT", "content_hash TEXT", "retired_at TEXT NOT NULL",
            "retired_reason TEXT", "actor TEXT DEFAULT 'user'", "superseded_by TEXT",
            "active INTEGER NOT NULL DEFAULT 1", "meta_json TEXT", _fields("retire_ledger"),
            "UNIQUE(target_type, target_key)"),
    "CREATE INDEX IF NOT EXISTS idx_retire_active ON retire_ledger(active, target_type);",
    _create("hot_proposals", "id TEXT PRIMARY KEY", "target_file TEXT NOT NULL", "rationale TEXT",
            "base_sha256 TEXT NOT NULL", "proposed_text TEXT NOT NULL", "unified_diff TEXT",
            "current_bytes INTEGER NOT NULL", "projected_bytes INTEGER NOT NULL", "byte_delta INTEGER NOT NULL",
            "limit_bytes INTEGER NOT NULL", "status TEXT NOT NULL DEFAULT 'pending'", "created_at TEXT NOT NULL",
            "resolved_at TEXT", "reject_reason TEXT", "actor TEXT DEFAULT 'agent'", _fields("hot_proposals")),
    "CREATE INDEX IF NOT EXISTS idx_hot_prop_status ON hot_proposals(status, created_at);",
    _create("governance_meta", "key TEXT PRIMARY KEY", "value TEXT NOT NULL"),
    _create("governance_retired", "entity TEXT NOT NULL", "row_id INTEGER NOT NULL", "PRIMARY KEY(entity, row_id)"),
    _create("hot_write_intents", "id INTEGER PRIMARY KEY AUTOINCREMENT", "path TEXT NOT NULL",
            "state TEXT NOT NULL", "payload TEXT NOT NULL"),
)

SIDE = (
    """CREATE TABLE IF NOT EXISTS memory_dynamics (
        mem_id INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
        retention_tier TEXT NOT NULL, half_life_days REAL NOT NULL CHECK(half_life_days > 0),
        stability REAL NOT NULL DEFAULT 1, last_reinforced_at REAL NOT NULL, expires_at REAL,
        quarantine_state TEXT NOT NULL DEFAULT 'none' CHECK(quarantine_state IN ('none','contested')),
        quarantine_at REAL, passive_hit_day TEXT, passive_hit_count INTEGER NOT NULL DEFAULT 0,
        write_actor TEXT NOT NULL, last_reinforced_session TEXT
    );""",
    "CREATE INDEX IF NOT EXISTS dynamics_expiry ON memory_dynamics(retention_tier, expires_at);",
    "CREATE INDEX IF NOT EXISTS dynamics_quarantine ON memory_dynamics(quarantine_state, quarantine_at);",
    """CREATE TABLE IF NOT EXISTS cold_archive (
        id INTEGER PRIMARY KEY, mem_id INTEGER REFERENCES memories(id), source_ref TEXT NOT NULL UNIQUE,
        subject TEXT NOT NULL, body TEXT NOT NULL, privacy TEXT NOT NULL, zone TEXT NOT NULL,
        half_life_days REAL, archived_at REAL NOT NULL, reactivated_at REAL,
        record_json TEXT NOT NULL DEFAULT '{}'
    );""",
    "CREATE VIRTUAL TABLE IF NOT EXISTS cold_fts USING fts5(terms);",
    f"""CREATE TABLE IF NOT EXISTS llm_task_queue (
        id INTEGER PRIMARY KEY, task_kind TEXT NOT NULL, payload_json TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
        last_error TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL,
        task_key TEXT UNIQUE, next_attempt_at REAL NOT NULL DEFAULT 0, priority INTEGER NOT NULL DEFAULT 0,
        {_fields('llm_task_queue')}
    );""",
    "CREATE INDEX IF NOT EXISTS llm_pending ON llm_task_queue(status, priority DESC, next_attempt_at, id);",
    """CREATE TABLE IF NOT EXISTS continuity_snapshots (
        session_id TEXT PRIMARY KEY, source_seq INTEGER NOT NULL, revision INTEGER NOT NULL,
        snapshot_json TEXT NOT NULL, updated_at REAL NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS continuity_flushes (
        session_id TEXT NOT NULL, window_id TEXT NOT NULL, source_seq_from INTEGER NOT NULL,
        source_seq_to INTEGER NOT NULL, active_episode_ver INTEGER NOT NULL,
        checkpoint_json TEXT NOT NULL, updated_at REAL NOT NULL,
        PRIMARY KEY(session_id, window_id)
    );""",
    """CREATE TABLE IF NOT EXISTS commitments (
        session_id TEXT NOT NULL, commitment_key TEXT NOT NULL, body TEXT NOT NULL,
        zone TEXT NOT NULL, source_seq INTEGER NOT NULL, created_at REAL NOT NULL, resolved INTEGER NOT NULL,
        PRIMARY KEY(session_id, commitment_key)
    );""",
    """CREATE TABLE IF NOT EXISTS memory_windows (
        session_id TEXT PRIMARY KEY, started_at REAL NOT NULL, updated_at REAL NOT NULL,
        turns_json TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS cold_reactivation_queue (
        archive_id INTEGER PRIMARY KEY REFERENCES cold_archive(id), requested_at REAL NOT NULL
    );""",
    f"""CREATE TABLE IF NOT EXISTS prospective_loops (
        id INTEGER PRIMARY KEY,
        loop_key TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK(kind IN ('br','pr','lf','prospective')),
        body TEXT NOT NULL,
        due_at REAL,
        expires_at REAL,
        status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','consumed','expired','dismissed')),
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        {_fields('prospective_loops')}
    );""",
    """CREATE TABLE IF NOT EXISTS prospective_action_receipts (
        loop_id INTEGER NOT NULL REFERENCES prospective_loops(id) ON DELETE CASCADE,
        loop_instance_id TEXT NOT NULL, action_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
        applied_at REAL NOT NULL, PRIMARY KEY(loop_instance_id, action_id),
        UNIQUE(loop_instance_id, ordinal)
    );""",
    "CREATE INDEX IF NOT EXISTS idx_prospective_loops_status_due ON prospective_loops(status, due_at);",
)

CLEAN_FTS = "CREATE VIRTUAL TABLE IF NOT EXISTS clean_fts USING fts5(body,title,keywords,tokenize='ascii');"
SHADOW = (
    """CREATE TABLE IF NOT EXISTS retrieval_features(
     chunk_id INTEGER PRIMARY KEY, mem_id INTEGER, title_clean TEXT, body_clean TEXT,
     keywords_text TEXT, ctx_label TEXT, content_hash TEXT, updated_at TEXT);""",
    CLEAN_FTS,
    "CREATE TABLE IF NOT EXISTS cfts_dirty(chunk_id INTEGER PRIMARY KEY, reason TEXT, updated_at REAL);",
    """CREATE TABLE IF NOT EXISTS vector_dirty(chunk_id INTEGER,backend TEXT,reason TEXT,updated_at REAL,
     PRIMARY KEY(chunk_id,backend));""",
    """CREATE TABLE IF NOT EXISTS vector_inputs(chunk_id INTEGER,backend TEXT,input_hash TEXT,ctx_text_hash TEXT,
     updated_at TEXT, PRIMARY KEY(chunk_id,backend));""",
    "CREATE TABLE IF NOT EXISTS vector_exclusions(chunk_id INTEGER PRIMARY KEY,reason TEXT,updated_at TEXT);",
    """CREATE TABLE IF NOT EXISTS retrieval_dependencies(
     dep_id INTEGER PRIMARY KEY AUTOINCREMENT, source_kind TEXT NOT NULL, source_id TEXT NOT NULL,
     target_kind TEXT NOT NULL, target_id TEXT NOT NULL, created_at REAL DEFAULT (unixepoch()),
     UNIQUE(source_kind,source_id,target_kind,target_id));""",
    """CREATE TABLE IF NOT EXISTS supersession_links(
     id INTEGER PRIMARY KEY AUTOINCREMENT,old_mem_id INTEGER NOT NULL,new_mem_id INTEGER NOT NULL,
     old_identifier TEXT,reason TEXT,created_at REAL DEFAULT (unixepoch()),
     UNIQUE(old_mem_id,new_mem_id), CHECK(old_mem_id<>new_mem_id));""",
    "CREATE TABLE IF NOT EXISTS forget_tombstones(digest TEXT PRIMARY KEY, epoch INTEGER NOT NULL);",
    """CREATE TABLE IF NOT EXISTS vector_changes(
     seq INTEGER PRIMARY KEY AUTOINCREMENT,chunk_id INTEGER,backend TEXT,UNIQUE(chunk_id,backend));""",
)

_REVISION_FIELDS = ("kind", "subject", "body", "detail", "importance", "privacy", "tier", "zone",
                    "retention_tier", "status", "content_hash", "observed_at", "updated_at")


def _revision_json(prefix):
    return "json_object(" + ",".join(f"'{key}',{prefix}.{key}" for key in _REVISION_FIELDS) + ")"


GOVERNANCE = (
    "CREATE UNIQUE INDEX IF NOT EXISTS memories_manual_id ON memories(manual_id) WHERE manual_id IS NOT NULL;",
    "INSERT OR IGNORE INTO governance_meta VALUES('index_generation',lower(hex(randomblob(16))));",
    "INSERT OR IGNORE INTO meta(k,v) VALUES('vector_cache_revision','0');",
    "INSERT OR IGNORE INTO meta(k,v) VALUES('created_at',strftime('%Y-%m-%dT%H:%M:%fZ','now'));",
    "INSERT OR IGNORE INTO meta(k,v) VALUES('fts_tokenizer','unicode61 + CJK unigram/bigram');",
    "UPDATE retire_ledger SET event_version=lower(hex(randomblob(16))) WHERE event_version IS NULL;",
    "UPDATE chunks SET index_revision=lower(hex(randomblob(16))) WHERE index_revision='';",
    *(f"""CREATE TRIGGER IF NOT EXISTS governance_chunk_{name} AFTER {event} ON chunks BEGIN
        UPDATE chunks SET index_revision=lower(hex(randomblob(16))) WHERE id=NEW.id;
        END;""" for name, event in (
            ("insert", "INSERT"), ("update", "UPDATE OF source, heading, text, privacy, status, mem_id"))),
    *(f"""CREATE TRIGGER IF NOT EXISTS governance_{entity}_delete AFTER DELETE ON {table} BEGIN
        DELETE FROM governance_retired WHERE entity='{entity}' AND row_id=OLD.id;
        END;""" for table, entity in (("chunks", "chunk"), ("memories", "memory"))),
    *(f"""CREATE TRIGGER IF NOT EXISTS governance_vector_{op} BEFORE {op} ON vectors
        WHEN NOT EXISTS (SELECT 1 FROM chunks c LEFT JOIN memories m ON m.id=c.mem_id
            WHERE c.id=NEW.chunk_id AND c.status='live' AND (c.mem_id IS NULL OR m.status='live')
            AND (substr(NEW.backend,1,5)='local' OR
                 (c.privacy='normal' AND (m.id IS NULL OR m.privacy='normal'))))
        BEGIN SELECT RAISE(ABORT, 'invalid vector target'); END;""" for op in ("insert", "update")),
    *(f"""CREATE TRIGGER IF NOT EXISTS vector_revision_{table}_{suffix} AFTER {event} ON {table} BEGIN
        UPDATE meta SET v=CAST(CAST(v AS INTEGER)+1 AS TEXT) WHERE k='vector_cache_revision';
        END;""" for table, specs in (
            ("vectors", (("INSERT", "insert"), ("UPDATE", "update"), ("DELETE", "delete"))),
            ("chunks", (("INSERT", "insert"), ("UPDATE OF id,status,mem_id,privacy", "update"),
                        ("UPDATE OF source", "source"), ("DELETE", "delete"))),
            ("memories", (("UPDATE OF status,privacy", "update"), ("DELETE", "delete"))),
        ) for event, suffix in specs),
)

_TRACKED = _REVISION_FIELDS[:-1]
_CHANGED = " OR ".join(f"OLD.{key} IS NOT NEW.{key}" for key in _TRACKED)
MEMORY = (
    """CREATE TABLE IF NOT EXISTS memory_revisions(
        id INTEGER PRIMARY KEY, mem_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
        snapshot_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);""",
    "CREATE INDEX IF NOT EXISTS idx_revision_memory ON memory_revisions(mem_id,id DESC);",
    "UPDATE memories SET observed_at=created_at WHERE observed_at IS NULL;",
    """CREATE TRIGGER IF NOT EXISTS trim_memory_revisions AFTER INSERT ON memory_revisions
        BEGIN DELETE FROM memory_revisions WHERE mem_id=NEW.mem_id AND id<=(
            SELECT id FROM memory_revisions WHERE mem_id=NEW.mem_id ORDER BY id DESC LIMIT 1 OFFSET 20);
        END;""",
    f"""CREATE TRIGGER IF NOT EXISTS record_memory_revision
        BEFORE UPDATE OF {','.join(_TRACKED)} ON memories WHEN OLD.observed_at IS NOT NULL AND ({_CHANGED})
        BEGIN INSERT INTO memory_revisions(mem_id,snapshot_json) VALUES(OLD.id,{_revision_json('OLD')});
        END;""",
    """CREATE TRIGGER IF NOT EXISTS default_memory_observation
        AFTER INSERT ON memories WHEN NEW.observed_at IS NULL
        BEGIN UPDATE memories SET observed_at=NEW.created_at WHERE id=NEW.id; END;""",
    """CREATE TRIGGER IF NOT EXISTS preserve_bare_cap
        BEFORE UPDATE ON memories WHEN OLD.bare_anaphora_capped=1
        AND (NEW.bare_anaphora_capped<>1 OR NEW.retention_tier<>OLD.retention_tier)
        BEGIN SELECT RAISE(ABORT,'irreversible anaphora cap'); END;""",
    f"""UPDATE chunks AS c SET kind=m.kind FROM memories AS m
        WHERE c.mem_id=m.id AND m.kind IN {KINDS} AND c.kind<>m.kind;""",
    f"""CREATE TRIGGER IF NOT EXISTS sync_parent_kind
        AFTER UPDATE OF kind ON memories WHEN NEW.kind IN {KINDS} AND OLD.kind<>NEW.kind
        BEGIN UPDATE chunks SET kind=NEW.kind WHERE mem_id=NEW.id AND kind<>NEW.kind; END;""",
    *(f"""CREATE TRIGGER IF NOT EXISTS sync_chunk_kind_{name}
        AFTER {event} ON chunks WHEN NEW.mem_id IS NOT NULL AND EXISTS
          (SELECT 1 FROM memories WHERE id=NEW.mem_id AND kind IN {KINDS} AND kind<>NEW.kind)
        BEGIN UPDATE chunks SET kind=(SELECT kind FROM memories WHERE id=NEW.mem_id)
          WHERE id=NEW.id; END;""" for event, name in (("INSERT", "insert"), ("UPDATE OF mem_id,kind", "update"))),
)

LOOP_INSTANCES = (
    """UPDATE prospective_loops SET loop_instance_id=lower(hex(randomblob(16)))
        WHERE loop_instance_id IS NULL OR loop_instance_id='';""",
    """INSERT INTO meta(k,v) SELECT 'erased_max:prospective_loops',coalesce(max(id),0)
        FROM prospective_loops WHERE 1 ON CONFLICT(k) DO UPDATE SET v=excluded.v
        WHERE cast(v AS INTEGER)<excluded.v;""",
)
LOOPS = (
    *LOOP_INSTANCES,
    "CREATE UNIQUE INDEX IF NOT EXISTS loop_instance ON prospective_loops(loop_instance_id);",
)

SEARCH_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_chunks_mem_id ON chunks(mem_id);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks(parent_id) WHERE parent_id IS NOT NULL;",
    "CREATE INDEX IF NOT EXISTS idx_chunks_successor ON chunks(source,mem_id,heading_full,chunk_index);",
)
REFRESH_TRIGGERS = (
    "DROP TRIGGER IF EXISTS shadow_chunks_UPDATE;",
    "DROP TRIGGER IF EXISTS shadow_next_UPDATE_OLD;",
    "DROP TRIGGER IF EXISTS shadow_next_UPDATE_NEW;",
    "DROP TRIGGER IF EXISTS recall_revision_chunks_UPDATE;",
)


def _retrieval_triggers():
    for table, key in (("chunks", "id"), ("memories", "id"), ("memory_dynamics", "mem_id"),
                       ("retrieval_features", "chunk_id"), ("vectors", "chunk_id")):
        for op, images in (("INSERT", ["NEW"]), ("UPDATE", ["OLD", "NEW"]), ("DELETE", ["OLD"])):
            body = []
            for image in images:
                ref = f"{image}.{key}"
                if table == "vectors":
                    body.append(f"""INSERT INTO vector_changes(chunk_id,backend)
                        SELECT {ref},{image}.backend WHERE {image}.backend IN {BACKENDS}
                        ON CONFLICT(chunk_id,backend) DO UPDATE SET seq=excluded.seq;""")
                    continue
                select = (f"SELECT id FROM chunks WHERE mem_id={ref}" if table in ("memories", "memory_dynamics")
                          else f"SELECT {ref} AS id")
                for backend in (None, *BACKENDS):
                    dest = "vector_dirty" if backend else "cfts_dirty"
                    extra = f",'{backend}'" if backend else ""
                    body.append(f"""INSERT INTO {dest} SELECT id{extra},'{table}.{op}',unixepoch()
                        FROM ({select}) WHERE 1 ON CONFLICT DO UPDATE SET
                        reason=excluded.reason,updated_at=excluded.updated_at;""")
            event = CHUNK_UPDATE if table == "chunks" and op == "UPDATE" else op
            yield (f"CREATE TRIGGER IF NOT EXISTS shadow_{table}_{op} AFTER {event} ON {table} "
                   "BEGIN " + "\n".join(body) + " END;")
    for op, images in (("INSERT", ["NEW"]), ("UPDATE", ["OLD", "NEW"]), ("DELETE", ["OLD"])):
        for image in images:
            event = CHUNK_UPDATE if op == "UPDATE" else op
            yield f"""CREATE TRIGGER IF NOT EXISTS shadow_next_{op}_{image} AFTER {event} ON chunks
                BEGIN
                INSERT INTO vector_dirty SELECT id,'{CTX}','lead',unixepoch() FROM chunks
                WHERE source={image}.source AND mem_id IS {image}.mem_id
                  AND heading_full IS {image}.heading_full AND chunk_index={image}.chunk_index+1
                ON CONFLICT DO UPDATE SET reason=excluded.reason,updated_at=excluded.updated_at;
                END;"""


def _recall_triggers():
    for table in ("memories", "chunks", "cold_archive", "memory_dynamics"):
        for op in ("INSERT", "UPDATE", "DELETE"):
            event = op
            if op == "UPDATE" and table == "memory_dynamics":
                event += " OF quarantine_state,expires_at,retention_tier"
            elif op == "UPDATE" and table == "chunks":
                event = CHUNK_UPDATE
            elif op == "UPDATE" and table == "memories":
                event += (" OF body,subject,detail,status,zone,privacy,source_path,kind,"
                          "source_kind,importance,salience,tier,sub_zones,content_hash")
            yield f"""CREATE TRIGGER IF NOT EXISTS recall_revision_{table}_{op}
                AFTER {event} ON {table} BEGIN
                INSERT INTO meta(k,v) VALUES('recall_revision',1)
                ON CONFLICT(k) DO UPDATE SET v=v+1;
                END;"""


RETRIEVAL_TRIGGERS = tuple(_retrieval_triggers())
RECALL_TRIGGERS = tuple(_recall_triggers())
