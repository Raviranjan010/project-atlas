/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 *
 * File-backed persistent shift handover store (`handover.json`) that separates
 * verified facts from outdated/contradicted claims with exact citations.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const HANDOVER_JSON_PATH = path.join(__dirname, 'handover.json');
const HANDOVER_MD_PATH = path.join(__dirname, 'handover.md');

export const BLACK_BOX_STATUS = {
  implemented: true,
  storagePath: 'candidate/black-box/handover.json',
  summaryPath: 'candidate/black-box/handover.md',
  message: 'Persistent Level 2 Black Box shift handover is active.',
};

function readStore() {
  if (!fs.existsSync(HANDOVER_JSON_PATH)) {
    return {
      schemaVersion: '1.0.0',
      verifiedFacts: [],
      outdatedOrContradictedClaims: [],
      workcellChanges: [],
      keyFiles: [],
      nextActions: [],
      customEntries: [],
    };
  }
  return JSON.parse(fs.readFileSync(HANDOVER_JSON_PATH, 'utf8'));
}

function writeStore(data) {
  fs.writeFileSync(HANDOVER_JSON_PATH, JSON.stringify(data, null, 2) + '\n', 'utf8');
}

function toUnifiedEntries(data) {
  const entries = [];
  for (const item of data.verifiedFacts || []) {
    entries.push({ ...item, kind: 'verified_fact' });
  }
  for (const item of data.outdatedOrContradictedClaims || []) {
    entries.push({ ...item, kind: 'outdated_or_contradicted' });
  }
  for (const item of data.customEntries || []) {
    entries.push({ ...item, kind: item.kind || 'custom' });
  }
  return entries;
}

/**
 * Save a contextual engineering record persistently to disk.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'Entry must be a non-null object.' };
  }
  const data = readStore();
  const stamped = {
    id: entry.id || `CUSTOM-${(data.customEntries?.length || 0) + 1}`,
    savedAt: new Date().toISOString(),
    ...entry,
  };
  if (entry.classification === 'outdated' || entry.classification === 'contradicted' || entry.classification === 'false_diagnosis') {
    data.outdatedOrContradictedClaims = data.outdatedOrContradictedClaims || [];
    data.outdatedOrContradictedClaims.push(stamped);
  } else if (entry.status === 'verified') {
    data.verifiedFacts = data.verifiedFacts || [];
    data.verifiedFacts.push(stamped);
  } else {
    data.customEntries = data.customEntries || [];
    data.customEntries.push(stamped);
  }
  data.updatedAt = new Date().toISOString();
  writeStore(data);
  return { ok: true, implemented: true, entry: stamped };
}

/**
 * List all stored engineering context entries.
 */
export async function listEntries() {
  const data = readStore();
  const entries = toUnifiedEntries(data);
  return {
    ok: true,
    implemented: true,
    count: entries.length,
    entries,
  };
}

/**
 * Query relevant context entries by keyword, status, classification, or file/record citation.
 * @param {{ keyword?: string, kind?: string, citation?: string }} [query]
 */
export async function queryEntries(query = {}) {
  const data = readStore();
  const all = toUnifiedEntries(data);
  const kw = typeof query.keyword === 'string' ? query.keyword.trim().toLowerCase() : '';
  const kind = typeof query.kind === 'string' ? query.kind.trim().toLowerCase() : '';
  const citation = typeof query.citation === 'string' ? query.citation.trim().toLowerCase() : '';

  const matched = all.filter((entry) => {
    if (kind && String(entry.kind || '').toLowerCase() !== kind) return false;
    if (citation) {
      const cits = (entry.citations || []).map((c) => String(c).toLowerCase());
      if (!cits.some((c) => c.includes(citation))) return false;
    }
    if (kw) {
      const blob = JSON.stringify(entry).toLowerCase();
      if (!blob.includes(kw)) return false;
    }
    return true;
  });

  return {
    ok: true,
    implemented: true,
    count: matched.length,
    entries: matched,
  };
}

/**
 * Generate a complete shift-handover bundle for a fresh engineering or AI session.
 */
export async function exportHandover() {
  const data = readStore();
  const markdown = fs.existsSync(HANDOVER_MD_PATH) ? fs.readFileSync(HANDOVER_MD_PATH, 'utf8') : '';
  return {
    ok: true,
    implemented: true,
    summary: {
      workcell: data.workcell,
      updatedAt: data.updatedAt,
      verifiedCount: (data.verifiedFacts || []).length,
      outdatedOrContradictedCount: (data.outdatedOrContradictedClaims || []).length,
      verifiedFacts: data.verifiedFacts || [],
      outdatedOrContradictedClaims: data.outdatedOrContradictedClaims || [],
      workcellChanges: data.workcellChanges || [],
      keyFiles: data.keyFiles || [],
      nextActions: data.nextActions || [],
      markdownSummary: markdown,
    },
  };
}
