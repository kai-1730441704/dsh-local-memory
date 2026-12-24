import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync, readFileSync, realpathSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

// Physical plugin copies must share both the live connections and the generation clock.
const registry = globalThis[Symbol.for('dsh.instanceLock.registry.v1')] ??= {
  refs: new Map(),
  generation: 0,
  exitRegistered: false,
};

function canonical(path) {
  return process.platform === 'win32' ? path.toLowerCase() : path;
}

function directory(path) {
  const absolute = resolve(path);
  mkdirSync(absolute, { recursive: true });
  // Node permission allowlists can be case-sensitive even on Windows.
  return realpathSync.native(absolute);
}

function publish(file, record) {
  // Atomic replacement also handles an incomplete record left by a killed writer.
  const pending = `${file}.${record.owner}.tmp`;
  try {
    writeFileSync(pending, JSON.stringify(record), { flag: 'wx', mode: 0o600 });
    renameSync(pending, file);
  } catch (error) {
    if (error.code !== 'EEXIST') {
      try { unlinkSync(pending); } catch { /* No pending file to remove. */ }
    }
    throw error;
  }
}

function closeReservation(db) {
  try {
    if (db.isTransaction) db.exec('ROLLBACK');
  } finally {
    db.close();
  }
}

function release(key, entry) {
  registry.refs.delete(key);
  try {
    const disk = JSON.parse(readFileSync(entry.lockFile, 'utf8'));
    if (disk?.owner === entry.owner && disk.pid === entry.pid) unlinkSync(entry.lockFile);
  } catch {
    // A missing or unreadable diagnostic cannot be attributed to this owner.
  } finally {
    // Keep the reservation until diagnostic cleanup is complete. Never unlink the DB.
    closeReservation(entry.db);
  }
}

function registerExitCleanup() {
  if (registry.exitRegistered) return;
  registry.exitRegistered = true;
  process.once('exit', () => {
    for (const [key, entry] of registry.refs) {
      if (entry.pid === process.pid) {
        try { release(key, entry); } catch { /* Continue closing the other reservations. */ }
      }
    }
  });
}

function disposer(key, acquired) {
  const gen = acquired.generation;
  let released = false;
  return () => {
    if (released) return;
    released = true;
    const entry = registry.refs.get(key);
    if (entry !== acquired || entry.generation !== gen) return;
    if (--entry.count === 0) release(key, entry);
  };
}

function reserve(file, pluginName, dir) {
  const db = new DatabaseSync(file);
  try {
    // Bound contention during first-use schema creation. The lifetime claim is fail-fast.
    db.exec('PRAGMA busy_timeout = 40');
    const mode = db.prepare('PRAGMA journal_mode = DELETE').get();
    if (mode.journal_mode !== 'delete') throw new Error('Instance lock requires DELETE journal mode');
    db.exec(`CREATE TABLE IF NOT EXISTS lock_lease (
      id INTEGER PRIMARY KEY CHECK (id = 1),
      owner TEXT, pid INTEGER, generation INTEGER, started_at INTEGER, dir TEXT
    )`);
    db.exec('PRAGMA busy_timeout = 0');
    db.exec('BEGIN IMMEDIATE');
    return db;
  } catch (error) {
    closeReservation(db);
    // Extended SQLite error codes have the primary result in the low byte.
    const code = error.errcode & 255;
    if (code === 5 || code === 6) {
      throw new Error(`[${pluginName}] Instance lock conflict: ${dir} already locked by another instance`,
        { cause: error });
    }
    throw error;
  }
}

/**
 * Accept either an options object or the original (pluginName, targetDir, rawConfig).
 * Specify the same persistent local lockDir for every process using a resource.
 * Legacy instanceLockDir selects both locations. diagDir alone never changes authority.
 */
export function acquireInstanceLock(options, target, rawConfig = {}) {
  const config = typeof options === 'string'
    ? { ...rawConfig, pluginName: options, targetDir: target }
    : options;
  const { pluginName, targetDir, enabled, mode, lockDir, diagDir, instanceLockDir, _lockPidOverride } = config;
  if (!targetDir || targetDir === ':memory:' || enabled === false || mode === 'disabled') return () => {};
  if (typeof pluginName !== 'string' || !/^[a-z0-9_-][a-z0-9_.-]*$/iu.test(pluginName)) {
    throw new TypeError('Invalid instance lock pluginName');
  }

  const physicalDir = directory(targetDir);
  const dir = canonical(physicalDir);
  const root = directory(lockDir || instanceLockDir || join(physicalDir, '.dsh-locks'));
  const hash = createHash('sha256').update(dir).digest('hex').slice(0, 20);
  const name = `${pluginName}-${hash}.lock`;
  const file = join(root, `${name}.sqlite`);
  const pid = Number.isSafeInteger(_lockPidOverride) && _lockPidOverride > 0 ? _lockPidOverride : process.pid;
  const key = `${canonical(file)}\0${pid}`;
  const existing = registry.refs.get(key);
  if (existing) {
    if (typeof existing.owner !== 'string' || !existing.owner || !existing.db.isTransaction) {
      throw new Error(`[${pluginName}] Invalid instance lock reservation`);
    }
    existing.count++;
    return disposer(key, existing);
  }

  const db = reserve(file, pluginName, dir);
  try {
    const owner = randomUUID();
    const startedAt = Date.now();
    const generation = registry.generation = Math.max(registry.generation + 1, startedAt);
    const lockFile = join(directory(diagDir || instanceLockDir || join(tmpdir(), 'dsh-instance-locks')), name);
    db.prepare(`INSERT OR REPLACE INTO lock_lease (id, owner, pid, generation, started_at, dir)
      VALUES (1, ?, ?, ?, ?, ?)`).run(owner, pid, generation, startedAt, dir);
    const record = { owner, pid, generation, startedAt, dir, execPath: process.execPath };
    registerExitCleanup();
    publish(lockFile, record);
    const entry = { ...record, db, lockFile, count: 1 };
    registry.refs.set(key, entry);
    return disposer(key, entry);
  } catch (error) {
    closeReservation(db);
    throw error;
  }
}

export { acquireInstanceLock as acquirePanelInstanceLock };
