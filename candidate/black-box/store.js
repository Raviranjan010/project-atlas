/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 *
 * Dual-environment (Node.js + Browser Dashboard) persistent shift handover store
 * backed by `handover.json` and `handover.md`. Uses dynamic `node:*` imports
 * only when running in Node.js so the Vite browser dashboard loads cleanly.
 */

const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);

export const BLACK_BOX_STATUS = {
  implemented: true,
  storagePath: 'candidate/black-box/handover.json',
  summaryPath: 'candidate/black-box/handover.md',
  message: 'Persistent Level 2 Black Box shift handover is active.',
};

async function getNodeContext() {
  if (!isNode) return null;
  const load = (spec) => import(/* @vite-ignore */ spec);
  const [{ default: fs }, { default: path }, { fileURLToPath }] = await Promise.all([
    load(['node', 'fs'].join(':')),
    load(['node', 'path'].join(':')),
    load(['node', 'url'].join(':')),
  ]);
  const dir = path.dirname(fileURLToPath(import.meta.url));
  return {
    fs,
    jsonPath: path.join(dir, 'handover.json'),
    mdPath: path.join(dir, 'handover.md'),
  };
}

function emptyStore() {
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

async function readStore() {
  const nodeCtx = await getNodeContext();
  if (nodeCtx) {
    if (!nodeCtx.fs.existsSync(nodeCtx.jsonPath)) return emptyStore();
    return JSON.parse(nodeCtx.fs.readFileSync(nodeCtx.jsonPath, 'utf8'));
  }

  // Browser fallback: read handover.json relative to store.js, then /api/black-box custom entries
  let base = emptyStore();
  try {
    const res = await fetch(new URL('./handover.json', import.meta.url).href);
    if (res.ok) base = await res.json();
  } catch {
    // ignore fetch error
  }
  try {
    const apiRes = await fetch('/api/black-box');
    if (apiRes.ok) {
      const apiJson = await apiRes.json();
      if (apiJson.ok && Array.isArray(apiJson.data?.customEntries)) {
        base.customEntries = apiJson.data.customEntries;
      }
    }
  } catch {
    // ignore fetch error
  }
  return base;
}

async function writeStore(data) {
  const nodeCtx = await getNodeContext();
  if (nodeCtx) {
    nodeCtx.fs.writeFileSync(nodeCtx.jsonPath, JSON.stringify(data, null, 2) + '\n', 'utf8');
    return;
  }
  await fetch('/api/black-box', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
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
  const data = await readStore();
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
  await writeStore(data);
  return { ok: true, implemented: true, entry: stamped };
}

/**
 * List all stored engineering context entries.
 */
export async function listEntries() {
  const data = await readStore();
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
  const data = await readStore();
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
  const data = await readStore();
  const nodeCtx = await getNodeContext();
  let markdown = '';
  if (nodeCtx) {
    markdown = nodeCtx.fs.existsSync(nodeCtx.mdPath)
      ? nodeCtx.fs.readFileSync(nodeCtx.mdPath, 'utf8')
      : '';
  } else {
    try {
      const res = await fetch(new URL('./handover.md', import.meta.url).href);
      if (res.ok) markdown = await res.text();
    } catch {
      // ignore fetch error
    }
  }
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
