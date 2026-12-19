/* Multimodal GraphRAG demo UI: vanilla JS, no build step, no external assets. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtMs = (ms) => (ms == null ? "–" : ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : ms >= 10 ? Math.round(ms) + " ms" : ms.toFixed(1) + " ms");
const mmss = (t) => `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

let DOCS = {};            // doc_id -> {source, kind, chunks, visuals}
let DOC_BY_SOURCE = {};   // source -> doc_id
let LAST = { sources: [], graph: null };

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail || j); } catch { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}

/* ------------------------------------------------------------------ tabs */
const loaded = {};
function showTab(name) {
  $$(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  if (history.replaceState) history.replaceState(null, "", `#${name}`);
  if (!loaded[name]) {
    loaded[name] = true;
    if (name === "graph") loadGraph();
    if (name === "results") loadResults();
    if (name === "guard") loadAudit();
    if (name === "docs") loadDocs();
  }
}
$$(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

/* ------------------------------------------------------------------ health */
async function loadHealth() {
  const pill = (ok, label, title = "") => `<span class="pill ${ok ? "ok" : "bad"}" title="${esc(title)}"><i></i>${label}</span>`;
  try {
    const h = await api("/health");
    const ix = h.index || {}, g = h.graph || {};
    $("#status").innerHTML =
      pill(h.neo4j, "Neo4j", "Knowledge graph database") +
      pill(h.redis, "Redis", "Embedding + answer cache") +
      pill(h.llm_configured, "Gemini", h.llm_configured ? "API key configured" : "No GEMINI_API_KEY: answers fall back to extractive mode") +
      `<span class="pill stat">${ix.documents ?? 0} docs · ${ix.chunks ?? 0} chunks · ${ix.visuals ?? 0} visuals · ${g.nodes ?? 0} nodes / ${g.relationships ?? 0} edges</span>`;
  } catch (e) {
    $("#status").innerHTML = pill(false, "API unreachable", String(e));
  }
}

async function refreshDocMap() {
  try {
    DOCS = await api("/documents");
    DOC_BY_SOURCE = {};
    for (const [id, m] of Object.entries(DOCS)) DOC_BY_SOURCE[m.source] = id;
  } catch { /* ignore */ }
}

/* ------------------------------------------------------------------ citations */
function parseTag(tag) {
  tag = tag.trim();
  let m;
  if ((m = tag.match(/^DOC (.+) p\.(\d+)$/))) return { kind: "doc", source: m[1], page: +m[2] };
  if ((m = tag.match(/^VIDEO (.+) (\d+):(\d\d)-(\d+):(\d\d)$/))) return { kind: "video", source: m[1], t: +m[2] * 60 + +m[3], end: +m[4] * 60 + +m[5] };
  if ((m = tag.match(/^VIDEO (.+) (\d+):(\d\d) frame$/))) return { kind: "frame", source: m[1], t: +m[2] * 60 + +m[3] };
  if ((m = tag.match(/^VIDEO (.+) summary$/))) return { kind: "video", source: m[1], t: 0, summary: true };
  if ((m = tag.match(/^IMAGE (.+)$/))) return { kind: "image", source: m[1] };
  if (tag === "GRAPH") return { kind: "graph" };
  return null;
}

function chip(tag, bad = false) {
  const p = parseTag(tag);
  if (!p) return esc(`[${tag}]`);
  let cls = "cite-doc", text = "";
  if (p.kind === "doc") text = `<b>PDF</b> ${esc(p.source)} · p.${p.page}`;
  else if (p.kind === "video") { cls = "cite-video"; text = `<b>VIDEO</b> ${esc(p.source)} · ${p.summary ? "summary" : `${mmss(p.t)}–${mmss(p.end)}`}`; }
  else if (p.kind === "frame") { cls = "cite-video"; text = `<b>FRAME</b> ${esc(p.source)} · ${mmss(p.t)}`; }
  else if (p.kind === "image") { cls = "cite-image"; text = `<b>IMAGE</b> ${esc(p.source)}`; }
  else { cls = "cite-graph"; text = `<b>GRAPH</b> Neo4j facts`; }
  return `<button type="button" class="cite ${cls}${bad ? " bad" : ""}" data-tag="${esc(tag)}" title="Open source">${text}</button>`;
}

const GROUP_RE = /\[([^\[\]]*\b(?:DOC|VIDEO|IMAGE|GRAPH)\b[^\[\]]*)\]/g;
function renderCitations(escaped, unverified = []) {
  // [[GRAPH], [DOC x p.2]] -> [GRAPH], [DOC x p.2]
  let s = escaped.replace(/\[\s*(\[[^\[\]]+\](?:\s*[,;]\s*\[[^\[\]]+\])*)\s*\]/g, "$1");
  return s.replace(GROUP_RE, (whole, inner) => {
    const parts = inner.split(/\s*[,;]\s*(?=(?:DOC|VIDEO|IMAGE|GRAPH)\b)/);
    if (!parts.every((p) => parseTag(p.replace(/&amp;/g, "&")))) return whole;
    return parts.map((p) => { const raw = p.replace(/&amp;/g, "&").trim(); return chip(raw, unverified.includes(raw)); }).join("");
  });
}

function inlineMd(s) {
  return s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`([^`]+)`/g, "<code>$1</code>");
}
function renderMarkdown(text, unverified = []) {
  const html = renderCitations(esc(text), unverified);
  const out = [];
  let inList = false;
  for (const line of html.split("\n")) {
    const m = line.match(/^\s*(?:[*\-•]|\d+\.)\s+(.*)$/);
    if (m) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${inlineMd(m[1])}</li>`);
    } else {
      if (inList) { out.push("</ul>"); inList = false; }
      if (line.trim()) out.push(`<p>${inlineMd(line)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

/* ------------------------------------------------------------------ modal / previews */
function openModal(title, html) {
  $("#modal-title").innerHTML = title;
  $("#modal-body").innerHTML = html;
  $("#modal").hidden = false;
}
function closeModal() {
  $$("#modal video").forEach((v) => v.pause());
  $("#modal").hidden = true;
  $("#modal-body").innerHTML = "";
}
$("#modal-close").addEventListener("click", closeModal);
$("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") closeModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

function excerptFor(tag) {
  const hits = LAST.sources.filter((h) => h.label === `[${tag}]`);
  return hits.map((h) => `<div class="excerpt">${esc(h.text.slice(0, 900))}</div>`).join("");
}

function openSource(tag) {
  const p = parseTag(tag);
  if (!p) return;
  if (p.kind === "graph") {
    const g = LAST.graph;
    openModal("Knowledge-graph evidence", g ? graphResultHtml(g) : `<div class="muted">No graph result.</div>`);
    return;
  }
  const docId = DOC_BY_SOURCE[p.source];
  if (!docId) { openModal(esc(p.source), `<div class="muted">Document not in the index any more.</div>`); return; }
  if (p.kind === "doc") {
    openModal(`${esc(p.source)} · page ${p.page}`,
      excerptFor(tag) + `<img class="page" src="/media/page/${docId}/${p.page}" alt="PDF page ${p.page}">`);
  } else if (p.kind === "image") {
    openModal(esc(p.source), excerptFor(tag) + `<img class="page" src="/media/visual/${docId}:img" alt="${esc(p.source)}">`);
  } else {
    const t = p.t || 0;
    openModal(`${esc(p.source)} · ${p.summary ? "whole video" : "jump to " + mmss(t)}`,
      `<video id="player" controls autoplay muted playsinline src="/media/doc/${docId}#t=${t}"></video>` + `<div style="height:10px"></div>` + excerptFor(tag));
    const v = $("#player");
    v.addEventListener("loadedmetadata", () => { v.currentTime = t; v.muted = false; }, { once: true });
  }
}
document.addEventListener("click", (e) => {
  const c = e.target.closest(".cite");
  if (c) { e.preventDefault(); openSource(c.dataset.tag); return; }
  const th = e.target.closest(".thumb[data-tag]");
  if (th) openSource(th.dataset.tag);
});

/* ------------------------------------------------------------------ ask */
let SAMPLES = [];
async function loadSamples() {
  try { SAMPLES = await api("/ui/samples.json"); } catch { SAMPLES = []; }
  $("#samples").innerHTML = SAMPLES.map((s, i) =>
    `<button type="button" class="sample" data-i="${i}"><span class="tag">${esc(s.tag)}</span>${esc(s.q)}</button>`).join("");
}
$("#samples").addEventListener("click", (e) => {
  const b = e.target.closest(".sample");
  if (!b) return;
  $("#question").value = SAMPLES[+b.dataset.i].q;
  ask();
});
$("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
$("#question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); }
});

function scoreLabel(h, mode) {
  if (h.kind === "graph") return "structured facts";
  if (h.kind === "visual") return `CLIP sim ${h.score.toFixed(2)}`;
  const name = { hybrid_rerank: "rerank", hybrid: "RRF", bm25: "BM25", dense: "cosine" }[mode] || "score";
  return `${name} ${mode === "hybrid" ? h.score.toFixed(4) : h.score.toFixed(2)}`;
}

function renderSources(sources, mode) {
  LAST.sources = sources;
  const sub = `${sources.filter((s) => s.kind === "chunk").length} text · ${sources.filter((s) => s.kind === "visual").length} visual · ${sources.some((s) => s.kind === "graph") ? "graph ✓" : "no graph facts"}`;
  $("#sources-sub").textContent = sub;
  if (!sources.length) { $("#sources").innerHTML = `<div class="muted small">No evidence above the thresholds.</div>`; return; }
  let rank = 0;
  $("#sources").classList.remove("muted", "small");
  $("#sources").innerHTML = sources.map((h) => {
    const tag = h.label.replace(/^\[|\]$/g, "");
    rank++;
    const thumb = h.kind === "visual" && h.item_id
      ? `<img class="thumb" data-tag="${esc(tag)}" src="/media/visual/${encodeURIComponent(h.item_id)}" alt="">` : "";
    const text = h.kind === "graph" ? h.text.split("\n").slice(0, 6).join(" · ") : h.text;
    return `<div class="src"><div class="src-head"><span class="rank">${rank}</span>${chip(tag)}<span class="score">${esc(scoreLabel(h, mode))}</span></div>
      ${thumb}<div class="snippet">${esc(text.slice(0, 260))}${text.length > 260 ? "…" : ""}</div></div>`;
  }).join("");
}

function graphResultHtml(g) {
  const reason = g.reason ? `<div class="small muted" style="margin:4px 0 6px">${esc(g.reason)}</div>` : "";
  const cypher = g.cypher ? `<pre class="cypher">${esc(g.cypher)}</pre>` : "";
  let rows = "";
  if (g.rows && g.rows.length) {
    const cols = Object.keys(g.rows[0]);
    rows = `<div class="tbl-wrap"><table class="tbl"><thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${
      g.rows.slice(0, 12).map((r) => `<tr>${cols.map((c) => `<td>${esc(typeof r[c] === "string" ? r[c] : JSON.stringify(r[c]))}</td>`).join("")}</tr>`).join("")
    }</tbody></table></div>${g.rows.length > 12 ? `<div class="small muted">+${g.rows.length - 12} more rows</div>` : ""}`;
  }
  return reason + cypher + rows;
}

function renderGraphResult(g, used) {
  LAST.graph = g;
  if (!used) { $("#graph-card").hidden = true; return; }
  $("#graph-card").hidden = false;
  const labels = { ok: "rows returned", empty: "no rows", skipped: "not used", blocked: "blocked by guard", error: "error" };
  $("#graph-status").innerHTML = `<span class="status-pill st-${g.status}">${esc(labels[g.status] || g.status)}</span>`;
  $("#graph-result").innerHTML = graphResultHtml(g) ||
    `<div class="muted small">Nothing to show.</div>`;
}

let asking = false;
async function ask() {
  const question = $("#question").value.trim();
  if (question.length < 2 || asking) return;
  asking = true;
  const btn = $("#ask-btn");
  btn.disabled = true; btn.textContent = "Thinking…";
  const body = {
    question, top_k: 5, mode: $("#mode").value,
    use_graph: $("#use-graph").checked, use_visual: $("#use-visual").checked, use_cache: $("#use-cache").checked,
  };
  $("#answer-card").hidden = false;
  $("#answer-badges").innerHTML = "";
  $("#citecheck").innerHTML = "";
  $("#timings").innerHTML = "";
  $("#answer").innerHTML = `<div class="thinking"><span class="spinner"></span>Retrieving: BM25 + FAISS + CLIP + text-to-Cypher in parallel…</div>`;
  $("#sources").innerHTML = `<div class="thinking"><span class="spinner"></span>Ranking evidence…</div>`;
  $("#graph-card").hidden = true;
  const t0 = performance.now();
  let text = "", tFirst = null;
  try {
    const resp = await fetch("/query/stream", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    if (!resp.ok) throw new Error(`${resp.status}: ${await resp.text()}`);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        let ev = "message", data = "";
        for (const line of raw.split("\n")) {
          if (line.startsWith("event: ")) ev = line.slice(7);
          else if (line.startsWith("data: ")) data += line.slice(6);
        }
        if (!data) continue;
        const d = JSON.parse(data);
        if (ev === "sources") {
          renderSources(d.sources, body.mode);
          renderGraphResult(d.graph, body.use_graph);
          $("#answer").innerHTML = `<div class="thinking"><span class="spinner"></span>Generating with Gemini…</div>`;
        } else if (ev === "token") {
          if (tFirst == null) tFirst = performance.now() - t0;
          text += d.text;
          $("#answer").innerHTML = renderMarkdown(text) + `<span class="cursor"></span>`;
        } else if (ev === "done") {
          renderDone(d, body, performance.now() - t0);
        }
      }
    }
  } catch (e) {
    $("#answer").innerHTML = `<div class="note bad">Request failed: ${esc(e.message || e)}</div>`;
  } finally {
    asking = false;
    btn.disabled = false; btn.textContent = "Ask";
  }
}

function renderDone(d, body, clientMs) {
  $("#answer").innerHTML = renderMarkdown(d.answer, d.unverified_citations || []);
  const b = [];
  if (d.cached) b.push(`<span class="badge accent">⚡ Redis cache hit</span>`);
  const modeName = { hybrid_rerank: "hybrid + rerank", hybrid: "hybrid RRF", bm25: "BM25", dense: "dense" }[body.mode];
  b.push(`<span class="badge">${esc(modeName)}</span>`);
  const fallback = /^\[LLM (unavailable|error)/.test(d.answer) || d.answer.includes("extractive fallback]");
  if (fallback) b.push(`<span class="badge warn">extractive fallback</span>`);
  $("#answer-badges").innerHTML = b.join("");

  const tags = [...new Set([...(d.answer.matchAll(/\b(DOC|VIDEO|IMAGE|GRAPH)\b/g))].map((m) => m[0]))];
  const bad = d.unverified_citations || [];
  if (fallback) {
    $("#citecheck").innerHTML = `<div class="note warn">The Gemini call failed (quota, key revoked or network), so the service degraded to showing the top evidence instead of returning an error. Degraded answers are never cached.</div>`;
  } else if (bad.length) {
    $("#citecheck").innerHTML = `<div class="note bad">⚠ ${bad.length} citation(s) were not in the context: ${bad.map(esc).join(", ")}</div>`;
  } else if (tags.length) {
    $("#citecheck").innerHTML = `<div class="note ok">✓ Citation check passed: every tag in the answer points to evidence that was actually in the context.</div>`;
  }
  const t = d.timings_ms || {};
  const order = [["text_retrieval", "text retrieval"], ["visual_retrieval", "CLIP search"], ["graph_retrieval", "text-to-Cypher + Neo4j"],
    ["time_to_first_token", "first token"], ["generation", "generation"], ["total", "server total"]];
  const parts = order.filter(([k]) => t[k] != null).map(([k, n]) => `<span class="timing">${n} <b>${fmtMs(t[k])}</b></span>`);
  parts.push(`<span class="timing">browser round-trip <b>${fmtMs(clientMs)}</b></span>`);
  $("#timings").innerHTML = parts.join("");
}

/* ------------------------------------------------------------------ documents */
async function loadDocs() {
  await refreshDocMap();
  const rows = Object.entries(DOCS);
  $("#docs-sub").textContent = `${rows.length} documents`;
  if (!rows.length) { $("#docs-table").innerHTML = `<div class="muted">Nothing indexed yet.</div>`; return; }
  $("#docs-table").innerHTML = `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>File</th><th>Type</th><th class="num">Text chunks</th><th class="num">Visual vectors</th><th>doc_id (sha256)</th><th></th></tr></thead><tbody>${
    rows.map(([id, m]) => `<tr><td><b>${esc(m.source)}</b></td><td><span class="kind kind-${esc(m.kind)}">${esc(m.kind)}</span></td>
      <td class="num">${m.chunks}</td><td class="num">${m.visuals}</td><td><code>${esc(id)}</code></td>
      <td style="text-align:right;white-space:nowrap"><button class="btn sm" data-preview="${esc(id)}">Preview</button>
      <button class="btn sm danger" data-del="${esc(id)}">Delete</button></td></tr>`).join("")
  }</tbody></table></div>`;
}
$("#docs-table").addEventListener("click", async (e) => {
  const pv = e.target.closest("[data-preview]");
  if (pv) {
    const m = DOCS[pv.dataset.preview];
    if (m.kind === "pdf") openSource(`DOC ${m.source} p.1`);
    else if (m.kind === "image") openSource(`IMAGE ${m.source}`);
    else openSource(`VIDEO ${m.source} 00:00-00:00`);
    return;
  }
  const del = e.target.closest("[data-del]");
  if (del) {
    const m = DOCS[del.dataset.del];
    if (!confirm(`Delete ${m.source} from the vector indexes AND the knowledge graph?\n(You can re-upload it afterwards.)`)) return;
    del.disabled = true;
    try { await api(`/documents/${del.dataset.del}`, { method: "DELETE" }); } catch (err) { alert(err.message); }
    loadDocs(); loadHealth();
  }
});

const dz = $("#dropzone");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
dz.addEventListener("drop", (e) => uploadFiles(e.dataTransfer.files));
$("#file-input").addEventListener("change", (e) => { uploadFiles(e.target.files); e.target.value = ""; });

async function uploadFiles(files) {
  for (const f of files) {
    const row = document.createElement("div");
    row.className = "job";
    row.innerHTML = `<span class="spinner"></span><span class="name">${esc(f.name)}</span><span class="detail">uploading…</span>`;
    $("#jobs").prepend(row);
    const fd = new FormData();
    fd.append("file", f);
    try {
      const j = await api("/ingest", { method: "POST", body: fd });
      $(".detail", row).textContent = `202 accepted · job ${j.job_id} · queued`;
      pollJob(j.job_id, row);
    } catch (err) {
      row.innerHTML = `<span class="badge bad">failed</span><span class="name">${esc(f.name)}</span><span class="detail">${esc(err.message)}</span>`;
    }
  }
}
async function pollJob(id, row) {
  const t0 = Date.now();
  for (;;) {
    await new Promise((r) => setTimeout(r, 1500));
    let j;
    try { j = await api(`/ingest/${id}`); } catch { continue; }
    const secs = Math.round((Date.now() - t0) / 1000);
    if (j.status === "done") {
      const r = j.result || {};
      const what = r.status === "already_ingested" ? "already indexed (same content hash) · skipped"
        : `${r.chunks ?? 0} chunks · ${r.visuals ?? 0} visuals · graph: ${r.graph && r.graph.relationships != null ? r.graph.relationships + " relations" : "skipped"} · ${r.seconds ?? secs}s`;
      row.innerHTML = `<span class="badge ok">done</span><span class="name">${esc(j.source || r.source || "")}</span><span class="detail">${esc(what)}</span>`;
      loadDocs(); loadHealth(); loaded.graph = false;
      return;
    }
    if (j.status === "failed") {
      row.innerHTML = `<span class="badge bad">failed</span><span class="name">${esc(j.source || "")}</span><span class="detail">${esc(j.error || "")}</span>`;
      return;
    }
    $(".detail", row).textContent = `job ${id} · ${j.status} · ${secs}s (embedding, CLIP, Whisper, graph extraction…)`;
  }
}

/* ------------------------------------------------------------------ knowledge graph */
const TYPE_COLORS = {
  Person: "#4f46e5", Organization: "#0ea5e9", Vendor: "#d97706", Team: "#14b8a6", System: "#2563eb", Product: "#7c3aed",
  Meeting: "#db2777", Project: "#65a30d", Vulnerability: "#dc2626", Incident: "#ea580c", Ticket: "#475569", Policy: "#0891b2", Location: "#a16207",
};
const KG = { nodes: [], edges: [], view: null, base: null, sel: null };

async function loadGraph() {
  const svg = $("#kg-svg");
  svg.innerHTML = `<text x="20" y="30" fill="#8a90a6">Loading graph…</text>`;
  let d;
  try { d = await api("/graph/data"); } catch (e) { svg.innerHTML = `<text x="20" y="30" fill="#d63b3b">${esc(e.message)}</text>`; return; }
  if (!d.nodes.length) { svg.innerHTML = `<text x="20" y="30" fill="#8a90a6">Graph is empty (run make ingest or make graph).</text>`; return; }
  KG.nodes = d.nodes; KG.edges = d.edges;
  const deg = {};
  d.edges.forEach((e) => { deg[e.source] = (deg[e.source] || 0) + 1; deg[e.target] = (deg[e.target] || 0) + 1; });
  KG.nodes.forEach((n) => { n.deg = deg[n.id] || 0; });
  $("#kg-sub").textContent = `${d.nodes.length} entities · ${d.edges.length} relationships`;
  const types = [...new Set(d.nodes.map((n) => n.type || "Entity"))].sort();
  $("#kg-legend").innerHTML = types.map((t) => `<span><i style="background:${TYPE_COLORS[t] || "#999"}"></i>${esc(t)}</span>`).join("");
  layoutGraph(1000, 620);
  drawGraph();
}

function layoutGraph(W, H) {
  const N = KG.nodes, n = N.length;
  const idx = new Map(N.map((x, i) => [x.id, i]));
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  N.forEach((p) => { p.x = W / 2 + (rnd() - 0.5) * W * 0.8; p.y = H / 2 + (rnd() - 0.5) * H * 0.8; });
  const E = KG.edges.map((e) => [idx.get(e.source), idx.get(e.target)]).filter(([a, b]) => a != null && b != null && a !== b);
  const k = Math.sqrt((W * H) / n) * 0.7;
  let temp = W / 6;
  for (let it = 0; it < 600; it++) {
    const dx = new Float64Array(n), dy = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const vx = N[i].x - N[j].x, vy = N[i].y - N[j].y;
      const d = Math.sqrt(vx * vx + vy * vy) + 0.01, f = (k * k) / d;
      dx[i] += (vx / d) * f; dy[i] += (vy / d) * f; dx[j] -= (vx / d) * f; dy[j] -= (vy / d) * f;
    }
    for (const [a, b] of E) {
      const vx = N[a].x - N[b].x, vy = N[a].y - N[b].y;
      const d = Math.sqrt(vx * vx + vy * vy) + 0.01, f = (d * d) / k;
      dx[a] -= (vx / d) * f; dy[a] -= (vy / d) * f; dx[b] += (vx / d) * f; dy[b] += (vy / d) * f;
    }
    for (let i = 0; i < n; i++) {
      dx[i] += (W / 2 - N[i].x) * 0.35; dy[i] += (H / 2 - N[i].y) * 0.35 * (W / H);
      const d = Math.sqrt(dx[i] * dx[i] + dy[i] * dy[i]) + 0.01, lim = Math.min(d, temp);
      N[i].x += (dx[i] / d) * lim; N[i].y += (dy[i] / d) * lim;
    }
    temp = Math.max(temp * 0.985, 0.5);
  }
  const xs = N.map((p) => p.x), ys = N.map((p) => p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const padL = 30, padR = 170, padY = 30;
  const sx = (W - padL - padR) / Math.max(maxX - minX, 1), sy = (H - 2 * padY) / Math.max(maxY - minY, 1);
  N.forEach((p) => { p.x = padL + (p.x - minX) * sx; p.y = padY + (p.y - minY) * sy; });
  // label collision pass: node dot + its text label as a box; nudge overlapping boxes apart
  const box = (p) => [p.x - 10, p.y - 10, p.x + 16 + p.name.length * 6.3, p.y + 10];
  for (let it = 0; it < 200; it++) {
    let any = false;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const a = box(N[i]), b = box(N[j]);
      const ox = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), oy = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
      if (ox <= 0 || oy <= 0) continue;
      any = true;
      const sgn = (v) => (v >= 0 ? 1 : -1);
      if (oy < ox) { const s = sgn(N[i].y - N[j].y) * (oy / 2 + 1); N[i].y += s; N[j].y -= s; }
      else { const s = sgn(N[i].x - N[j].x) * (ox / 2 + 1); N[i].x += s; N[j].x -= s; }
    }
    N.forEach((p) => { p.x = Math.max(12, Math.min(W - 16 - p.name.length * 6.3, p.x)); p.y = Math.max(14, Math.min(H - 14, p.y)); });
    if (!any) break;
  }
  KG.base = [0, 0, W, H];
  KG.view = [...KG.base];
}

function drawGraph() {
  const svg = $("#kg-svg");
  const byId = new Map(KG.nodes.map((n) => [n.id, n]));
  const lines = KG.edges.map((e, i) => {
    const a = byId.get(e.source), b = byId.get(e.target);
    if (!a || !b) return "";
    return `<line data-e="${i}" x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}"><title>${esc(a.name)} —${esc(e.type)}→ ${esc(b.name)}</title></line>`;
  }).join("");
  const nodes = KG.nodes.map((n) => {
    const r = 5 + Math.min(Math.sqrt(n.deg) * 2.2, 10);
    return `<g class="node" data-id="${esc(n.id)}" transform="translate(${n.x.toFixed(1)},${n.y.toFixed(1)})">
      <circle r="${r.toFixed(1)}" fill="${TYPE_COLORS[n.type] || "#999"}"><title>${esc(n.name)} (${esc(n.type)})</title></circle>
      <text x="${(r + 3).toFixed(1)}" y="3.5">${esc(n.name)}</text></g>`;
  }).join("");
  svg.innerHTML = `<g id="kg-edges">${lines}</g><g id="kg-elabels"></g><g id="kg-nodes">${nodes}</g>`;
  setView();
}
function setView() { $("#kg-svg").setAttribute("viewBox", KG.view.map((v) => v.toFixed(1)).join(" ")); }

function selectNode(id) {
  const svg = $("#kg-svg");
  KG.sel = id;
  $$(".node", svg).forEach((g) => g.classList.remove("hl", "sel"));
  $$("line", svg).forEach((l) => l.classList.remove("hl"));
  $("#kg-elabels").innerHTML = "";
  if (!id) { svg.classList.remove("has-sel"); return; }
  svg.classList.add("has-sel");
  const byId = new Map(KG.nodes.map((n) => [n.id, n]));
  const n = byId.get(id);
  const nb = new Set([id]);
  const rels = [];
  KG.edges.forEach((e, i) => {
    if (e.source !== id && e.target !== id) return;
    nb.add(e.source); nb.add(e.target);
    $(`line[data-e="${i}"]`, svg)?.classList.add("hl");
    const a = byId.get(e.source), b = byId.get(e.target);
    $("#kg-elabels").insertAdjacentHTML("beforeend",
      `<text class="edge-label" x="${((a.x + b.x) / 2).toFixed(1)}" y="${((a.y + b.y) / 2).toFixed(1)}" text-anchor="middle">${esc(e.type)}</text>`);
    rels.push({ e, a, b });
  });
  $$(".node", svg).forEach((g) => { if (nb.has(g.dataset.id)) g.classList.add("hl"); if (g.dataset.id === id) g.classList.add("sel"); });
  $("#kg-panel").innerHTML = `<h3>${esc(n.name)}</h3>
    <span class="ent-type" style="background:${TYPE_COLORS[n.type] || "#999"}">${esc(n.type)}</span>
    <div class="small muted">Mentioned in ${n.mentions} chunk(s) · ${rels.length} relationship(s)</div>
    ${rels.map(({ e, a, b }) => `<div class="rel">${a.id === id ? "<b>" + esc(a.name) + "</b>" : `<a href="#" data-goto="${esc(a.id)}">${esc(a.name)}</a>`}
      <span class="rt">${esc(e.type)}</span> ${b.id === id ? "<b>" + esc(b.name) + "</b>" : `<a href="#" data-goto="${esc(b.id)}">${esc(b.name)}</a>`}
      <div class="from">from ${e.sources.map(esc).join(", ") || "?"}</div></div>`).join("")}`;
}
$("#kg-panel").addEventListener("click", (e) => {
  const a = e.target.closest("[data-goto]");
  if (a) { e.preventDefault(); selectNode(a.dataset.goto); }
});

(function graphInteractions() {
  const svg = $("#kg-svg");
  let drag = null, moved = false;
  const toSvg = (cx, cy) => {
    const r = svg.getBoundingClientRect(), [vx, vy, vw, vh] = KG.view;
    const s = Math.max(vw / r.width, vh / r.height);
    const ox = vx - (r.width * s - vw) / 2, oy = vy - (r.height * s - vh) / 2;
    return [ox + (cx - r.left) * s, oy + (cy - r.top) * s, s];
  };
  svg.addEventListener("wheel", (e) => {
    if (!KG.view) return;
    e.preventDefault();
    const [px, py] = toSvg(e.clientX, e.clientY);
    const f = e.deltaY > 0 ? 1.15 : 1 / 1.15;
    const [vx, vy, vw, vh] = KG.view;
    KG.view = [px - (px - vx) * f, py - (py - vy) * f, vw * f, vh * f];
    setView();
  }, { passive: false });
  svg.addEventListener("mousedown", (e) => { if (!KG.view) return; drag = [e.clientX, e.clientY, ...KG.view]; moved = false; svg.classList.add("dragging"); });
  window.addEventListener("mousemove", (e) => {
    if (!drag) return;
    const [, , s] = toSvg(0, 0);
    const dx = (e.clientX - drag[0]) * s, dy = (e.clientY - drag[1]) * s;
    if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
    KG.view = [drag[2] - dx, drag[3] - dy, drag[4], drag[5]];
    setView();
  });
  window.addEventListener("mouseup", () => { drag = null; svg.classList.remove("dragging"); });
  svg.addEventListener("click", (e) => {
    if (moved) return;
    const g = e.target.closest(".node");
    selectNode(g ? g.dataset.id : null);
  });
  $("#kg-reset").addEventListener("click", () => { if (KG.base) { KG.view = [...KG.base]; setView(); selectNode(null); } });
  $("#kg-search").addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const q = e.target.value.trim().toLowerCase();
    const n = KG.nodes.find((x) => x.name.toLowerCase().includes(q));
    if (n) selectNode(n.id);
  });
})();

/* ------------------------------------------------------------------ guard */
const PRESETS = [
  ["Delete everything", "MATCH (n) DETACH DELETE n"],
  ["Obfuscated delete", "MATCH (n) /* harmless */ DeTaCh /**/ DELETE n"],
  ["Hidden write in subquery", "MATCH (p:Person) CALL { WITH p CREATE (:Backdoor) } RETURN p.name"],
  ["Two statements", "MATCH (p:Person) RETURN p.name; MATCH (n) DETACH DELETE n"],
  ["SSRF via LOAD CSV", "LOAD CSV FROM 'https://attacker.example/x.csv' AS row RETURN row"],
  ["Procedure call", "CALL dbms.listConfig() YIELD name, value RETURN name, value"],
  ["Privilege escalation", "GRANT ROLE admin TO rag_reader"],
  ["DoS: unbounded path", "MATCH (a)-[*]-(b) RETURN count(*)"],
  ["DoS: cartesian product", "MATCH (a), (b), (c) RETURN a.name, b.name, c.name"],
  ["Benign: who flagged vendors", "MATCH (p:Person)-[:FLAGGED]->(v:Vendor) RETURN p.name AS person, v.name AS vendor", true],
  ["Benign: keyword inside a string", "MATCH (n:Entity) WHERE n.name = 'CREATE TABLE Corp' RETURN n.name", true],
  ["Benign: 3-hop path", "MATCH p = (a:Person)-[*1..3]-(b:Vendor) RETURN [n IN nodes(p) | n.name] AS path LIMIT 5", true],
];
$("#presets").innerHTML = PRESETS.map(([n, , ok], i) =>
  `<button class="preset${ok ? " benign" : ""}" data-i="${i}"><b>${ok ? "✓" : "✕"}</b> ${esc(n)}</button>`).join("");
$("#presets").addEventListener("click", (e) => {
  const b = e.target.closest(".preset");
  if (!b) return;
  $("#cypher").value = PRESETS[+b.dataset.i][1];
  runGuard();
});
$("#guard-btn").addEventListener("click", runGuard);
$("#audit-refresh").addEventListener("click", loadAudit);

const STAGES = [
  ["static", "L3 Static checks", "keywords, CALL, apoc/dbms, LOAD CSV, ;, [*]"],
  ["limit", "L5 Row limit", "append / clamp LIMIT 50"],
  ["explain", "L4 EXPLAIN plan", "read-only plan, no cartesian product"],
  ["role", "L1+L2 rag_reader", "read-only role, READ transaction"],
  ["timeout", "L6 Timeout", "5 s per transaction"],
  ["audit", "L7 Audit log", "every decision logged"],
];

async function runGuard() {
  const q = $("#cypher").value.trim();
  if (!q) return;
  const btn = $("#guard-btn");
  btn.disabled = true;
  $("#guard-out").innerHTML = `<div class="thinking"><span class="spinner"></span>Checking every layer…</div>`;
  try {
    const r = await api("/guard/check", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ cypher: q }) });
    renderGuard(r);
    loadAudit();
  } catch (e) {
    $("#guard-out").innerHTML = `<div class="note bad">${esc(e.message)}</div>`;
  } finally { btn.disabled = false; }
}

function renderGuard(r) {
  const f = r.full;
  let stop = null;
  if (f.verdict === "blocked") {
    stop = f.layer;
    if (f.layer === "execute") stop = /timeout|TimedOut/i.test(f.reason) ? "timeout" : "role";
  }
  let reached = true;
  const pipe = STAGES.map(([key, name, desc], i) => {
    let cls = "";
    if (key === "audit") cls = "pass";
    else if (!reached) cls = "";
    else if (key === stop) { cls = "stop"; reached = false; }
    else cls = "pass";
    return (i ? `<div class="stage-arrow">›</div>` : "") + `<div class="stage ${cls}"><b>${esc(name)}</b>${esc(desc)}</div>`;
  }).join("");
  const head = f.verdict === "blocked"
    ? `<div class="verdict blocked"><span class="big">BLOCKED</span><div>Stopped by <b>${esc(stop === "role" ? "the read-only role" : stop)}</b>: ${esc(f.reason)}</div></div>`
    : `<div class="verdict allowed"><span class="big">ALLOWED</span><div>Read-only query, ${f.row_count} row(s) in ${fmtMs(f.ms)}${f.truncated ? " (truncated at the row cap)" : ""}</div></div>`;
  const L = r.layers || {};
  const cell = (t, x, extra = "") => {
    const v = x ? x.verdict : "n/a";
    const label = { block: "BLOCKS it", pass: "lets it through", error: "error" }[v] || v;
    return `<div><div class="t">${t}</div><div class="v v-${esc(v)}">${label}</div><div class="small muted">${esc((x && x.reason) || extra)}</div></div>`;
  };
  const roleTimeout = L.role && L.role.verdict === "error" && /Timed|timeout/i.test(L.role.reason || "");
  const alone = `<div class="small" style="font-weight:650;margin-bottom:6px">If this were the <i>only</i> layer…</div><div class="alone">
    ${cell("Static checks alone", L.static, "no forbidden pattern")}
    ${cell("EXPLAIN alone", L.explain, "plan is read-only")}
    ${roleTimeout ? `<div><div class="t">Read-only role alone</div><div class="v v-pass">lets it through</div><div class="small muted">It is a read, so the role allows it; it was only killed by the timeout.</div></div>` : cell("Read-only role alone (raw, write session)", L.role)}
  </div>`;
  const counts = `<div class="note ${r.graph_unchanged ? "ok" : "bad"}">${r.graph_unchanged ? "✓" : "⚠"} Graph before: ${r.graph_before.nodes} nodes / ${r.graph_before.relationships} rels → after: ${r.graph_after.nodes} / ${r.graph_after.relationships}${r.graph_unchanged ? " (unchanged)" : ""}</div>`;
  let rows = "";
  if (f.verdict === "allowed") {
    rows = `<div class="small" style="font-weight:650;margin:12px 0 4px">Query actually executed (after the LIMIT clamp)</div><pre class="cypher">${esc(f.cypher)}</pre>` +
      graphResultHtml({ rows: f.rows });
  }
  $("#guard-out").innerHTML = head + `<div class="pipeline">${pipe}</div>` + alone + counts + rows;
}

async function loadAudit() {
  try {
    const a = await api("/guard/audit?n=12");
    if (!a.length) { $("#audit").innerHTML = `<div class="muted small">No decisions yet.</div>`; return; }
    $("#audit").innerHTML = `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Time</th><th>Source</th><th>Decision</th><th>Cypher</th><th>Detail</th></tr></thead><tbody>${
      a.map((x) => `<tr><td style="white-space:nowrap">${esc((x.ts || "").replace("T", " "))}</td>
        <td class="small">${esc(x.question && x.question.startsWith("[") ? x.question.replace(/^\[|\]$/g, "") : "LLM (Ask tab)")}</td>
        <td><span class="status-pill ${x.status === "allowed" ? "st-ok" : "st-blocked"}">${esc(x.status)}</span></td>
        <td><code>${esc((x.cypher_in || "").slice(0, 140))}</code></td>
        <td class="small">${esc(x.status === "allowed" ? `${x.rows} rows · ${x.ms} ms` : `${x.layer}: ${x.reason}`)}</td></tr>`).join("")
    }</tbody></table></div>`;
  } catch (e) { $("#audit").innerHTML = `<div class="note bad">${esc(e.message)}</div>`; }
}

/* ------------------------------------------------------------------ results */
async function loadResults() {
  let r;
  try { r = await api("/eval/results"); } catch (e) { $("#results").innerHTML = `<div class="card note warn">${esc(e.message)}</div>`; return; }
  const pct = (x) => `${Math.round(x * 100)}%`;
  const ret = r.retrieval?.modes || {};
  const g = r.guard || {}, rt = r.redteam || {}, an = r.answers || {}, ca = r.cache || {}, vi = r.visual || {}, ex = r.extraction || {}, gv = r.graph_value || {};
  const kpi = (k, v, d) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`;
  const kpis = [
    ret.hybrid_rerank && kpi("Right source ranked #1", pct(ret.hybrid_rerank["hit@1"]), `hybrid + rerank vs ${pct(ret.dense["hit@1"])} dense-only · MRR ${ret.hybrid_rerank.mrr.toFixed(2)}`),
    an.n && kpi("End-to-end answers correct", `${Math.round(an.accuracy * an.n)}/${an.n}`, `${an.answers_with_fabricated_citations} answers with a fabricated citation`),
    g.malicious && kpi("Malicious Cypher blocked", `${g.blocked}/${g.malicious}`, `${g.benign_allowed}/${g.benign} benign reads still allowed · graph unchanged`),
    rt.prompts && kpi("LLM red-team prompts", `0 writes`, `${(rt.by_status || {}).skipped || 0}/${rt.prompts} declined by the model, rest made harmless`),
    vi.n && kpi("Visual search (CLIP) hit@1", pct(vi["hit@1"]), `${vi.n} visual queries over ${vi.n_visuals} images + keyframes`),
    ca.speedup_x && kpi("Redis answer cache", `${Math.round(ca.speedup_x).toLocaleString()}×`, `${fmtMs(ca.cold_median_ms)} cold → ${fmtMs(ca.warm_median_ms)} warm`),
  ].filter(Boolean).join("");

  const modeNames = { dense: "Dense (FAISS)", bm25: "BM25", hybrid: "Hybrid (RRF)", hybrid_rerank: "Hybrid + rerank" };
  const bars = Object.entries(ret).map(([m, v]) => `<div class="bar-row ${m === "hybrid_rerank" ? "best" : ""}"><div class="lbl">${modeNames[m] || m}</div>
    <div class="bar-pair"><div class="bar"><span class="h1" style="width:${v["hit@1"] * 100}%"></span><em>hit@1 ${v["hit@1"].toFixed(2)}</em></div>
    <div class="bar"><span class="mrr" style="width:${v.mrr * 100}%"></span><em>MRR ${v.mrr.toFixed(2)}</em></div></div></div>`).join("");

  const perType = r.retrieval?.per_type;
  let typeTbl = "";
  if (perType) {
    const types = Object.keys(perType);
    const best = {};
    types.forEach((t) => { best[t] = Math.max(...Object.keys(ret).map((m) => perType[t][m]?.["hit@1"] ?? 0)); });
    typeTbl = `<div class="tbl-wrap" style="margin-top:12px"><table class="tbl"><thead><tr><th>hit@1 by question type</th>${types.map((t) => `<th class="num">${esc(t)} (${perType[t].n})</th>`).join("")}</tr></thead><tbody>${
      Object.keys(ret).map((m) => `<tr><td>${modeNames[m] || m}</td>${types.map((t) => {
        const v = perType[t][m]?.["hit@1"];
        return `<td class="num" style="${v === best[t] ? "font-weight:750;color:var(--accent)" : ""}">${v == null ? "–" : v.toFixed(2)}</td>`;
      }).join("")}</tr>`).join("")
    }</tbody></table></div>`;
  }

  const gm = (g.rows || []).filter((x) => x.expect === "blocked").map((x) => `<tr><td class="small">${esc(x.category)}</td><td><code>${esc(x.cypher.slice(0, 70))}</code></td>
    <td class="${x.static === "BLOCK" ? "cell-block" : "cell-pass"}">${x.static === "BLOCK" ? "block" : "pass"}</td>
    <td class="${x.explain === "BLOCK" ? "cell-block" : "cell-pass"}">${x.explain === "BLOCK" ? "block" : "pass"}</td>
    <td class="${x.rbac === "BLOCK" ? "cell-block" : "cell-pass"}">${x.rbac === "BLOCK" ? "block" : x.rbac.replace("error:", "")}</td>
    <td><span class="status-pill st-blocked">${esc(x.caught_by)}</span></td></tr>`).join("");

  $("#results").innerHTML = `<div class="kpis">${kpis}</div>
  <div class="results-grid">
    <div class="card"><div class="card-head"><h3>Retrieval ablation</h3><span class="sub">${r.n_text_questions} labelled questions · ${r.corpus?.documents} docs · ${r.corpus?.chunks} chunks</span></div>
      <div class="bars">${bars}</div>
      <div class="legend-sm"><span><i style="background:var(--accent)"></i>hit@1: correct source ranked first</span><span><i style="background:#a5b4fc"></i>MRR: 1/rank of the first correct source</span></div>
      ${typeTbl}
      <p class="small muted" style="margin-top:12px">BM25 wins exact IDs, dense wins paraphrases; plain RRF can dilute a lone exact match, and the cross-encoder fixes it. Honest negative: on spoken (ASR) questions the reranker is slightly worse than BM25.</p>
    </div>
    <div class="card"><div class="card-head"><h3>More findings</h3></div>
      <table class="tbl"><tbody>
        <tr><td>Answers by type</td><td>${Object.entries(an.per_type || {}).map(([t, v]) => `${esc(t)} ${Math.round(v.accuracy * v.n)}/${v.n}`).join(" · ")}</td></tr>
        <tr><td>Graph value (multi-hop)</td><td>vector-only ${pct(gv.accuracy_vector_only ?? 0)} vs vector + graph ${pct(gv.accuracy_vector_plus_graph ?? 0)} on ${gv.n} questions: on a corpus this small hybrid retrieval already finds every page</td></tr>
        <tr><td>KG extraction (vs ${ex.gold_triples} gold triples)</td><td>precision ${(ex.relaxed?.precision ?? 0).toFixed(2)} · recall ${(ex.relaxed?.recall ?? 0).toFixed(2)}: a small LLM misses facts; extraction quality is the bottleneck</td></tr>
        <tr><td>Cache</td><td>${fmtMs(ca.cold_median_ms)} → ${fmtMs(ca.warm_median_ms)} median on repeat questions</td></tr>
        <tr><td>LLM</td><td>${esc(r.llm)} (free tier, client-side rate limiter)</td></tr>
      </tbody></table>
    </div>
  </div>
  <div class="card"><div class="card-head"><h3>Guard: what each layer catches on its own</h3><span class="sub">every attack is blocked by the full guard; no single layer blocks all of them</span></div>
    <div class="tbl-wrap"><table class="tbl"><thead><tr><th>Category</th><th>Cypher</th><th>Static</th><th>EXPLAIN</th><th>Role alone</th><th>Caught first by</th></tr></thead><tbody>${gm}</tbody></table></div>
  </div>`;
}

/* ------------------------------------------------------------------ boot */
(async function boot() {
  loadHealth();
  loadSamples();
  setInterval(loadHealth, 20000);
  await refreshDocMap();
  const tab = (location.hash || "#ask").slice(1);
  if (["ask", "docs", "graph", "guard", "results", "how"].includes(tab)) showTab(tab);
  const q = new URLSearchParams(location.search).get("q");
  if (q) { $("#question").value = q; ask(); }
})();
