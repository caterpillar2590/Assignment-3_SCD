const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function pill(text, cls = "pill-muted") {
  return `<span class="pill ${cls}">${esc(text)}</span>`;
}

// Tab navigation
$$(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab").forEach((b) => b.classList.remove("active"));
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "traces") loadTraces();
    if (btn.dataset.tab === "evals") loadEvals();
    if (btn.dataset.tab === "lake") loadVerification();
  });
});

async function loadOverview() {
  try {
    const res = await fetch("/api/ops/overview");
    const data = await res.json();
    const cfg = data.config || {};
    const deps = data.dependencies || {};
    const colInfo = deps.collection_info || {};
    const chunks = colInfo.count != null ? `${colInfo.count} chunks` : "stub";
    const statusCls = data.status === "ready" ? "pill-ok" : "pill-warn";
    $("#status-pills").innerHTML = [
      pill(`API: ${data.status}`, statusCls),
      pill(`Pipeline: ${cfg.pipeline_version} (${cfg.prompt_template})`, "pill-info"),
      pill(`Collection: ${cfg.collection} (${chunks})`, deps.chroma_ok ? "pill-ok" : "pill-bad"),
      pill(`Embed: ${cfg.embed_model} v${cfg.embed_version}`, "pill-muted"),
      pill(`Cache: ${cfg.cache_enabled ? (deps.redis_ok ? "Redis ON" : "Fallback/Local") : "OFF"}`, deps.redis_ok ? "pill-ok" : "pill-muted"),
      pill(`LLM: ${cfg.llm_model} (${cfg.llm_provider})`, "pill-muted"),
    ].join("");
  } catch (err) {
    $("#status-pills").innerHTML = pill(`Error: ${err.message}`, "pill-bad");
  }
}

// Presets
$$(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("#question-input").value = chip.dataset.q;
    $("#ask-form").requestSubmit();
  });
});

let lastTraceId = null;

$("#ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#question-input").value.trim();
  if (!q) return;
  const topK = parseInt($("#topk-input").value || "5", 10);
  const btn = $("#ask-btn");
  btn.disabled = true;
  btn.textContent = "Running pipeline...";
  const t0 = performance.now();
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, top_k: topK }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || JSON.stringify(data));

    const elapsedMs = Math.round(performance.now() - t0);
    lastTraceId = data.request_id;
    $("#ask-result").classList.remove("hidden");
    $("#answer-text").textContent = data.answer || "(empty response)";
    $("#answer-meta").textContent = `request_id=${data.request_id} | provider=${data.provider} | roundtrip=${elapsedMs}ms`;
    $("#answer-badges").innerHTML = [
      pill(data.answered_from_context ? "Answered" : "Abstained", data.answered_from_context ? "pill-ok" : "pill-warn"),
      pill(`Confidence: ${data.confidence}`, "pill-info"),
    ].join("");

    const cits = data.citations || [];
    $("#citations-list").innerHTML = cits.length
      ? cits.map((c) => `<li><code>${esc(c.source)}</code> — ${esc(c.section)} (page ${esc(c.page)})</li>`).join("")
      : "<li class='pill-muted'>No citations (abstained or blocked)</li>";

    const passages = data.retrieved || [];
    $("#passages-list").innerHTML = passages.length
      ? passages
          .map(
            (p) => `
          <div class="passage-item">
            <div class="passage-head">
              <span>${esc(p.source)} · ${esc(p.section)} (p.${esc(p.page)}, v${esc(p.doc_version)})</span>
              <span>score=${Number(p.score).toFixed(4)}</span>
            </div>
            <p class="passage-text">${esc(p.text)}</p>
          </div>`
          )
          .join("")
      : "<p class='pill-muted'>No passages retrieved (e.g. blocked pre-retrieval).</p>";
  } catch (err) {
    $("#ask-result").classList.remove("hidden");
    $("#answer-text").textContent = `Request failed: ${err.message}`;
    $("#answer-badges").innerHTML = pill("Error", "pill-bad");
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask RAHBAR";
  }
});

$("#inspect-answer-trace").addEventListener("click", async () => {
  if (!lastTraceId) return;
  $$(".tab").forEach((b) => b.classList.remove("active"));
  $$(".tab-panel").forEach((p) => p.classList.remove("active"));
  $(`.tab[data-tab="traces"]`).classList.add("active");
  $("#tab-traces").classList.add("active");
  await loadTraces();
  inspectTrace(lastTraceId);
});

async function loadTraces() {
  const res = await fetch("/api/ops/traces?limit=40");
  const data = await res.json();
  const s = data.summary || {};
  const top1 = s.top1_similarity_distribution || {};
  const p95 = s.p95_latency_ms_by_stage || {};

  $("#trace-kpis").innerHTML = [
    `<div class="kpi"><div class="kpi-label">Logged Queries</div><div class="kpi-val">${s.total_queries ?? 0}</div></div>`,
    `<div class="kpi"><div class="kpi-label">Abstention Rate</div><div class="kpi-val">${((s.abstention_rate || 0) * 100).toFixed(1)}%</div></div>`,
    `<div class="kpi"><div class="kpi-label">Cache Hit Rate</div><div class="kpi-val">${((s.cache_hit_rate || 0) * 100).toFixed(1)}%</div></div>`,
    `<div class="kpi"><div class="kpi-label">Injections Flagged</div><div class="kpi-val">${s.injection_attempts_flagged ?? 0}</div></div>`,
    `<div class="kpi"><div class="kpi-label">Top-1 Sim (p50)</div><div class="kpi-val">${top1.p50 ?? 0}</div></div>`,
    `<div class="kpi"><div class="kpi-label">p95 Total Latency</div><div class="kpi-val">${Math.round(p95.total || 0)} ms</div></div>`,
  ].join("");

  const buckets = top1.buckets || {};
  const maxB = Math.max(1, ...Object.values(buckets));
  const simBars = Object.entries(buckets)
    .map(
      ([k, v]) => `
      <div class="bar-row">
        <span>${esc(k)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(v / maxB) * 100}%"></div></div>
        <span>${v}</span>
      </div>`
    )
    .join("");

  const maxLat = Math.max(1, ...Object.values(p95));
  const latBars = Object.entries(p95)
    .map(
      ([k, v]) => `
      <div class="bar-row">
        <span>${esc(k)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(v / maxLat) * 100}%; background:#0ea5e9"></div></div>
        <span>${v}ms</span>
      </div>`
    )
    .join("");

  $("#trace-charts").innerHTML = `
    <div><h4>Top-1 Retrieval Similarity Buckets</h4>${simBars}</div>
    <div><h4>Stage p95 Latency (ms)</h4>${latBars}</div>
    <p class="pill-muted" style="font-size:0.75rem;margin:0">Source: <code>${esc(data.source || "none")}</code></p>
  `;

  const tbody = $("#traces-table tbody");
  tbody.innerHTML = (data.traces || [])
    .map((t) => {
      const gr = (t.guardrail_actions || []).length;
      return `
      <tr class="clickable" data-tid="${esc(t.trace_id)}">
        <td><code>${esc((t.trace_id || "").slice(0, 10))}...</code></td>
        <td>${esc((t.user_query || "").slice(0, 58))}</td>
        <td>${t.top1_score}</td>
        <td>${t.answered_from_context ? pill("Answered", "pill-ok") : pill("Abstained", "pill-warn")}</td>
        <td>${t.cache_hit ? pill("HIT", "pill-info") : "miss"}</td>
        <td>${gr > 0 ? pill(`${gr} flagged`, "pill-bad") : "clean"}</td>
        <td>${t.total_ms}</td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll("tr.clickable").forEach((tr) => {
    tr.addEventListener("click", () => inspectTrace(tr.dataset.tid));
  });
}

async function inspectTrace(traceId) {
  const res = await fetch(`/api/ops/traces/${encodeURIComponent(traceId)}`);
  if (!res.ok) return;
  const t = await res.json();
  $("#trace-inspector").classList.remove("hidden");
  $("#insp-id").textContent = t.trace_id;
  $("#insp-meta").innerHTML = [
    pill(`Collection: ${t.collection_name} (${t.collection_version || "-"})`, "pill-info"),
    pill(`Embed: ${t.embedding_model} v${t.embedding_version}`, "pill-muted"),
    pill(`Pipeline: ${t.pipeline_version}`, "pill-muted"),
    pill(`Cache: ${t.cache_hit ? "HIT" : "MISS"}`, t.cache_hit ? "pill-ok" : "pill-muted"),
    pill(`Filters: ${JSON.stringify(t.filters_applied)}`, "pill-muted"),
  ].join("");
  $("#insp-context").textContent = t.context || "(empty context)";
  $("#insp-prompt").textContent = JSON.stringify(
    {
      prompt_hash: t.prompt_hash,
      guardrail_actions: t.guardrail_actions,
      latency_ms: t.latency_ms,
      citations: t.citations,
      response: t.response,
    },
    null,
    2
  ) + "\n\n--- PROMPT ---\n" + (t.prompt || "(none)");
  $("#trace-inspector").scrollIntoView({ behavior: "smooth" });
}

$("#close-inspector").addEventListener("click", () => $("#trace-inspector").classList.add("hidden"));
$("#refresh-traces").addEventListener("click", loadTraces);

async function loadEvals() {
  const res = await fetch("/api/ops/evals");
  const data = await res.json();
  const runs = data.runs || [];
  $("#evals-table tbody").innerHTML = runs
    .map((r) => {
      const m = r.module || {};
      const c = r.component || {};
      const nt = c.noise_test || {};
      const e = r.end_to_end || {};
      return `
      <tr>
        <td><strong>${esc(r.label)}</strong><br/><span class="pill-muted">${esc(r.file)}</span></td>
        <td>${r.gate_passed ? pill("PASSED", "pill-ok") : pill("FAILED", "pill-bad")}</td>
        <td>${m.similarity_gap ?? "-"}</td>
        <td>${c.recall_at_5 ?? "-"} (${nt.recall_at_5 ?? "-"})</td>
        <td>${c.mrr ?? "-"} / ${c.ndcg_at_5 ?? "-"}</td>
        <td>${e.faithfulness_answered ?? "-"}</td>
        <td>${e.abstention_correctness ?? "-"}</td>
        <td>${e.citation_validity ?? "-"}</td>
        <td>${e.latency_p50_ms ?? "-"} / ${e.latency_p95_ms ?? "-"} ms</td>
      </tr>`;
    })
    .join("");

  const fails = runs
    .filter((r) => (r.gate_failures || []).length > 0)
    .map((r) => `<div><strong>${esc(r.label)}</strong>: ${esc(r.gate_failures.join("; "))}</div>`)
    .join("");
  $("#eval-failures-list").innerHTML = fails || "<span class='pill-muted'>No failing runs in current selection.</span>";

  const cov = data.coverage || {};
  $("#coverage-grid").innerHTML = Object.entries(cov)
    .map(([name, c]) => {
      const topics = Object.entries(c.uncovered_by_topic || {})
        .map(([t, n]) => `<li>${esc(t)}: ${n} uncovered queries</li>`)
        .join("");
      return `
      <div class="passage-item">
        <div class="row-between">
          <strong>${esc(name)}</strong>
          ${c.passed ? pill("PASS >= 85%", "pill-ok") : pill("GAP < 85%", "pill-bad")}
        </div>
        <p style="margin:6px 0">Coverage: <strong>${c.covered_count}/${c.live_count} (${((c.coverage || 0) * 100).toFixed(1)}%)</strong> · Threshold=${c.similarity_threshold} · Golden=${c.golden_count}</p>
        <ul>${topics || "<li>All live topics covered cleanly.</li>"}</ul>
      </div>`;
    })
    .join("");
}

$("#refresh-evals").addEventListener("click", loadEvals);

async function loadVerification() {
  const res = await fetch("/api/ops/verification");
  const data = await res.json();
  const docs = data.documents || [];
  const counts = docs.reduce((acc, d) => {
    acc[d.status] = (acc[d.status] || 0) + 1;
    return acc;
  }, {});
  $("#lake-summary").innerHTML = [
    `<div class="kpi"><div class="kpi-label">Documents Checked</div><div class="kpi-val">${docs.length}</div></div>`,
    `<div class="kpi"><div class="kpi-label">Active</div><div class="kpi-val">${counts.active || 0}</div></div>`,
    `<div class="kpi"><div class="kpi-label">Quarantined</div><div class="kpi-val">${counts.quarantined || 0}</div></div>`,
    `<div class="kpi"><div class="kpi-label">Archived</div><div class="kpi-val">${counts.archived || 0}</div></div>`,
  ].join("");

  const fmtCheck = (chk) => {
    if (!chk) return "-";
    if (chk.passed) return pill("pass", "pill-ok");
    return pill(`FAIL: ${chk.reason}`, "pill-bad");
  };

  $("#lake-table tbody").innerHTML = docs
    .map((d) => {
      const c = d.checks || {};
      const stCls = d.status === "active" ? "pill-ok" : d.status === "quarantined" ? "pill-bad" : "pill-warn";
      return `
      <tr>
        <td><code>${esc(d.doc_id)}</code></td>
        <td>${pill(d.status, stCls)}</td>
        <td>${fmtCheck(c.quality)}</td>
        <td>${fmtCheck(c.completeness)}</td>
        <td>${fmtCheck(c.recency)}</td>
        <td>${fmtCheck(c.uniqueness)}</td>
      </tr>`;
    })
    .join("");
}

$("#refresh-lake").addEventListener("click", loadVerification);

loadOverview();
