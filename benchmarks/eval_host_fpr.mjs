#!/usr/bin/env node
/**
 * Host-side end-to-end auto-recall planner & evidence-gate evaluator.
 *
 * Reads a JSON file produced by Python `retrieval.recall(..., purpose="auto")`:
 *   [{ id, category, query, expected?, level, items }]
 *
 * Runs every query through the real JS plugin gates:
 *   1. `planRecallQuery` from plugins/dsh-auto-recall/conversation.js
 *   2. `gradeRecallItems` from plugins/dsh-auto-recall/evidence.js
 *
 * Prints a deterministic JSON summary covering positive recall survival and
 * negative false-positive rate (overall + per-category + inspectable FP list).
 */

import fs from 'node:fs';
import path from 'node:path';
import { planRecallQuery } from '../plugins/dsh-auto-recall/conversation.js';
import { gradeRecallItems } from '../plugins/dsh-auto-recall/evidence.js';

const NEGATIVE_CATEGORY_ORDER = [
  'casual_chitchat',
  'lexical_overlap_trap',
  'entity_mismatch',
  'hypothetical_or_fiction',
];

function round4(n) {
  return Number(n.toFixed(4));
}

function uniqueExtIds(items) {
  const out = [];
  const seen = new Set();
  for (const it of items) {
    const extId = it?.ext_id ?? null;
    if (extId && !seen.has(extId)) {
      seen.add(extId);
      out.push(extId);
    }
  }
  return out;
}

function main() {
  const inputPath = process.argv[2];
  if (!inputPath) {
    console.error('Usage: node benchmarks/eval_host_fpr.mjs <input.json>');
    process.exit(2);
  }

  const raw = JSON.parse(fs.readFileSync(path.resolve(inputPath), 'utf8'));
  const records = Array.isArray(raw) ? raw : Array.isArray(raw?.entries) ? raw.entries : null;
  if (!records) {
    console.error('Input JSON must be an array of recall records.');
    process.exit(2);
  }

  const readers = { readMessage: (m) => m.content, isPrivate: () => false };

  let posTotal = 0;
  let posPlannerPassed = 0;
  let posPlannerGated = 0;
  let posAdmitted = 0;
  let posHit1 = 0;
  let posHit3 = 0;
  const posByCat = {};
  const posMissed = [];

  let negTotal = 0;
  let negPlannerGated = 0;
  let negBackendEmpty = 0;
  let negEvidenceRejected = 0;
  let negFp = 0;
  const negByCat = {};
  const negAdmittedIds = [];
  const negAdmittedDetails = [];

  for (const entry of records) {
    const query = String(entry.query ?? '');
    const items = Array.isArray(entry.items) ? entry.items : [];
    const expected = Array.isArray(entry.expected) ? entry.expected : null;
    const isPositive = expected !== null && expected.length > 0;
    const cat = String(entry.category || 'uncategorized');

    const plan = planRecallQuery(query, [], readers);
    let gradedItems = [];
    let rejectedReasons = {};
    const gatedByPlanner = Boolean(plan?.gate || !plan?.query);

    if (!gatedByPlanner) {
      const graded = gradeRecallItems(items, plan.query, query, {
        intent: plan.intentScore ?? 0,
        anchors: plan.anchors ?? [],
      });
      gradedItems = graded.items || [];
      rejectedReasons = graded.rejectedReasons || {};
    }

    if (isPositive) {
      posTotal += 1;
      if (gatedByPlanner) posPlannerGated += 1;
      else posPlannerPassed += 1;

      const admitted = gradedItems.length > 0;
      if (admitted) posAdmitted += 1;

      const expSet = new Set(expected);
      const rankedExtIds = uniqueExtIds(gradedItems);
      const hit1 = rankedExtIds.slice(0, 1).some((id) => expSet.has(id));
      const hit3 = rankedExtIds.slice(0, 3).some((id) => expSet.has(id));
      if (hit1) posHit1 += 1;
      if (hit3) posHit3 += 1;

      if (!hit3) {
        posMissed.push({
          id: entry.id,
          category: cat,
          gated_by_planner: gatedByPlanner,
          planner_gate: plan?.gate ?? null,
          backend_ext_ids: uniqueExtIds(items),
          admitted_ext_ids: rankedExtIds,
          rejected_reasons: rejectedReasons,
        });
      }

      const bucket = (posByCat[cat] ??= { n: 0, admitted: 0, hit1: 0, hit3: 0 });
      bucket.n += 1;
      if (admitted) bucket.admitted += 1;
      if (hit1) bucket.hit1 += 1;
      if (hit3) bucket.hit3 += 1;
    } else {
      negTotal += 1;
      if (gatedByPlanner) {
        negPlannerGated += 1;
      } else if (items.length === 0) {
        negBackendEmpty += 1;
      } else if (gradedItems.length === 0) {
        negEvidenceRejected += 1;
      }

      const fp = gradedItems.length > 0;
      if (fp) {
        negFp += 1;
        negAdmittedIds.push(entry.id);
        negAdmittedDetails.push({
          id: entry.id,
          category: cat,
          intent_score: plan?.intentScore ?? 0,
          admitted_items: gradedItems.map((it) => ({
            ext_id: it.ext_id ?? null,
            mem_id: it.mem_id ?? null,
            tier: it.tier ?? null,
            rr: typeof it.parts?.rr === 'number' ? Number(it.parts.rr.toFixed(4)) : null,
            cos: typeof it.parts?.cos === 'number' ? Number(it.parts.cos.toFixed(4)) : null,
            subject: it.subject ?? '',
          })),
        });
      }

      const bucket = (negByCat[cat] ??= { total: 0, planner_gated: 0, false_positives: 0 });
      bucket.total += 1;
      if (gatedByPlanner) bucket.planner_gated += 1;
      if (fp) bucket.false_positives += 1;
    }
  }

  const orderedNegCats = [
    ...NEGATIVE_CATEGORY_ORDER.filter((c) => c in negByCat),
    ...Object.keys(negByCat).filter((c) => !NEGATIVE_CATEGORY_ORDER.includes(c)).sort(),
  ];

  const summary = {
    positive: {
      total: posTotal,
      planner_passed: posPlannerPassed,
      planner_gated: posPlannerGated,
      admitted_count: posAdmitted,
      admitted_rate: posTotal ? round4(posAdmitted / posTotal) : 0,
      recall_at_1: posTotal ? round4(posHit1 / posTotal) : 0,
      recall_at_3: posTotal ? round4(posHit3 / posTotal) : 0,
      by_category: Object.fromEntries(
        Object.keys(posByCat).sort().map((cat) => {
          const b = posByCat[cat];
          return [cat, {
            n: b.n,
            admitted_rate: round4(b.admitted / b.n),
            recall_at_1: round4(b.hit1 / b.n),
            recall_at_3: round4(b.hit3 / b.n),
          }];
        }),
      ),
      missed_count: posMissed.length,
      missed: posMissed,
    },
    negative: {
      total: negTotal,
      planner_gated: negPlannerGated,
      backend_empty: negBackendEmpty,
      evidence_rejected: negEvidenceRejected,
      false_positives: negFp,
      false_positive_rate: negTotal ? round4(negFp / negTotal) : 0,
      by_category: Object.fromEntries(
        orderedNegCats.map((cat) => {
          const b = negByCat[cat];
          return [cat, {
            total: b.total,
            planner_gated: b.planner_gated,
            false_positives: b.false_positives,
            false_positive_rate: round4(b.false_positives / b.total),
          }];
        }),
      ),
      admitted_ids: negAdmittedIds,
      admitted_details: negAdmittedDetails,
    },
  };

  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

main();
