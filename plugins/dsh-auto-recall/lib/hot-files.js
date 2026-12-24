import fs from 'node:fs/promises';
import path from 'node:path';
import { scoreHotSection, tokenizeForHotScore } from './hot-ranking.js';
import { HOT_PRIVATE_TAG_PATTERNS } from './limits.js';

export function createHotReader({ hotDir, hotCache, isHotSectionPrivate }) {
  async function readHotFilesLocal(query, maxItems = 4, { shielded = false } = {}) {
    const tokens = tokenizeForHotScore(query);
    if (tokens.size === 0) return [];

    const scored = [];
    for (const fname of ['USER.md', 'MEMORY.md']) {
      const fullPath = path.join(hotDir, fname);
      try {
        const st = await fs.stat(fullPath);
        const cached = hotCache.get(fname);
        let raw;
        if (cached && cached.mtimeMs === st.mtimeMs && cached.size === st.size) {
          raw = cached.raw;
        } else {
          raw = await fs.readFile(fullPath, 'utf8');
          hotCache.set(fname, { mtimeMs: st.mtimeMs, size: st.size, raw });
        }

        const sections = raw
          .split(/\r?\n[ \t]*§[ \t]*(?:\r?\n|$)|(?=^[ \t]*#{1,6}(?:\s+|private\b|\[))/imu)
          .map((s) => s.trim())
          .filter(Boolean);

        const tagged = (text) => HOT_PRIVATE_TAG_PATTERNS.some((pattern) => pattern.test(text));
        let privateLevel = 0;
        for (let idx = 0; idx < sections.length; idx += 1) {
          const sec = sections[idx];
          const heading = sec.match(/^(#{1,6})(?=\s|private\b|\[).*/iu);
          if (heading && (!privateLevel || heading[1].length <= privateLevel)) {
            privateLevel = tagged(heading[0]) ? heading[1].length : 0;
          }
          const sensitive = Boolean(privateLevel || tagged(sec));
          if (isHotSectionPrivate(sensitive ? '[private]\n' + sec : sec, shielded)) continue;
          const score = scoreHotSection(sec, tokens);
          // Strict gate: zero-match sections are forbidden from fallback injection
          if (score <= 0) continue;
          scored.push({
            id: `hot:${fname}#${idx}`,
            kind: 'hot',
            source: fname,
            target_type: fname,
            target_key: `${fname}#${idx}`,
            can_retire: false,
            privacy: sensitive ? 'private' : 'normal',
            status: 'live',
            subject: fname,
            score,
            text: sec,
          });
        }
      } catch {
        // Missing or unreadable hot file is non-fatal
      }
    }

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, maxItems);
  }

  return readHotFilesLocal;
}
