#!/usr/bin/env node
/**
 * Release hygiene & leak audit for dsh-local-memory.
 *
 * Checks tracked repository files for:
 *  1. Accidental local filesystem home paths or hardcoded secrets/credentials.
 *  2. Forbidden runtime/database/model-weight file extensions.
 *  3. Oversized binary artifacts (> 512 KiB, except the Apache-2.0 Qwen3 tokenizer).
 *  4. Optional maintainer-supplied local denylist patterns via `--denylist <file>`
 *     (kept outside Git history).
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ALLOWED_LARGE_FILES = new Set([
  'plugins/dsh-auto-recall/lib/assets/tokenizer.json',
]);
const MAX_FILE_BYTES = 512 * 1024;
const SKIP_DIRS = new Set(['.git', 'node_modules', '__pycache__', '.pytest_cache']);
const FORBIDDEN_EXTENSIONS = new Set([
  '.sqlite', '.sqlite3', '.db', '.db-wal', '.db-shm', '.jsonl', '.log',
  '.gguf', '.safetensors', '.bin', '.pt', '.pth', '.onnx', '.npz', '.npy', '.env', '.pyc',
]);

const GENERIC_RULES = [
  { name: 'windows_user_path', re: /[A-Za-z]:\\Users\\[^\\<>\s"'`]+\\/ },
  { name: 'macos_user_path', re: /\/Users\/(?!<)[A-Za-z0-9._-]+\// },
  { name: 'linux_home_path', re: /\/home\/(?!<)[A-Za-z0-9._-]+\// },
  { name: 'openai_or_provider_key', re: /\bsk-[A-Za-z0-9_-]{16,}\b/ },
  { name: 'github_token', re: /\b(?:gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{16,})\b/ },
  { name: 'aws_access_key', re: /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/ },
  { name: 'private_key_block', re: /-----BEGIN [A-Z ]*PRIVATE KEY-----/ },
];

function parseArgs(argv) {
  let denylistPath = null;
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--denylist' && argv[i + 1]) {
      denylistPath = path.resolve(argv[i + 1]);
      i += 1;
    }
  }
  return { denylistPath };
}

function loadExtraRules(denylistPath) {
  if (!denylistPath) return [];
  const raw = fs.readFileSync(denylistPath, 'utf8');
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line && !line.startsWith('#'))
    .map((pattern, idx) => ({ name: `denylist_${idx + 1}`, re: new RegExp(pattern, 'i') }));
}

function walk(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (SKIP_DIRS.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(full, out);
    } else if (entry.isFile()) {
      out.push(full);
    }
  }
  return out;
}

const { denylistPath } = parseArgs(process.argv.slice(2));
const rules = [...GENERIC_RULES, ...loadExtraRules(denylistPath)];
const files = walk(REPO_ROOT);
const violations = [];
const TEST_CREDENTIAL_FIXTURES = new Set([
  'tests/py/test_memory_engine.py',
  'tests/js/plugins.test.mjs',
  'benchmarks/run_benchmarks.py',
]);

for (const full of files) {
  const rel = path.relative(REPO_ROOT, full).replace(/\\/g, '/');
  const stat = fs.statSync(full);
  const ext = path.extname(rel).toLowerCase();
  const base = path.basename(rel).toLowerCase();

  if (FORBIDDEN_EXTENSIONS.has(ext) || base === '.env' || base.endsWith('-wal') || base.endsWith('-shm')) {
    violations.push({ rel, rule: 'forbidden_file_type', detail: base });
    continue;
  }
  if (stat.size > MAX_FILE_BYTES && !ALLOWED_LARGE_FILES.has(rel)) {
    violations.push({ rel, rule: 'oversized_file', detail: `${stat.size} bytes` });
  }
  if (ALLOWED_LARGE_FILES.has(rel) || rel.endsWith('.b64') || rel === 'runtime/sandbox_v2/embed_gold.json') {
    continue;
  }

  let text;
  try {
    text = fs.readFileSync(full, 'utf8');
  } catch {
    continue;
  }

  for (const rule of rules) {
    if (TEST_CREDENTIAL_FIXTURES.has(rel) && rule.name === 'openai_or_provider_key') {
      continue;
    }
    if (rel === 'scripts/audit-privacy.mjs' && rule.name === 'private_key_block') {
      continue;
    }
    const m = rule.re.exec(text);
    if (m) {
      violations.push({ rel, rule: rule.name, detail: `matched pattern (${m[0].length} chars)` });
    }
  }
}

if (violations.length > 0) {
  console.error(`Release hygiene audit FAILED (${violations.length} violation(s)):`);
  for (const v of violations) {
    console.error(`  - [${v.rule}] ${v.rel}: ${v.detail}`);
  }
  process.exit(1);
}

console.log(`Release hygiene audit PASSED (${files.length} files scanned, 0 violations).`);
