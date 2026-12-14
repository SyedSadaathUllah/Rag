const $ = (id) => document.getElementById(id);
let abortController = null;

async function init() {
  await Promise.all([loadModels(), loadDocuments()]);
}

async function loadModels() {
  try {
    const res = await fetch("/models");
    const data = await res.json();
    const sel = $("model-select");
    sel.innerHTML = "";
    const models = data.ollama_models || [];
    if (models.length === 0) {
      const opt = document.createElement("option");
      opt.value = data.default_ollama_model;
      opt.textContent = `${data.default_ollama_model} (not pulled / offline)`;
      sel.appendChild(opt);
    } else {
      models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = `${m.name} (${m.size_gb} GB)`;
        if (m.name === data.default_ollama_model) opt.selected = true;
        sel.appendChild(opt);
      });
    }
    $("status-bar").textContent = data.ollama_available
      ? `Ollama: OK | Embed: ${data.embedding_model} (${data.embedding_backend})`
      : `Ollama: Unavailable | ${data.error || ""}`;
  } catch (e) {
    $("status-bar").textContent = `Backend error: ${e.message}`;
  }
}

async function loadDocuments() {
  const res = await fetch("/documents");
  const data = await res.json();
  const tbody = $("docs-table").querySelector("tbody");
  tbody.innerHTML = "";
  (data.documents || []).forEach((doc) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><input type="checkbox" class="doc-check" value="${doc.document_id}" /></td>
      <td><a href="/documents/${doc.document_id}/download" target="_blank">${doc.filename}</a></td>
      <td>${doc.status}</td>
      <td>${doc.total_pages}</td>
      <td>${doc.total_chunks}</td>
      <td>${doc.processing_duration_ms ?? "-"}</td>
      <td>
        <button class="secondary" onclick="reindexDoc('${doc.document_id}')">Reindex</button>
        <button class="danger" onclick="deleteDoc('${doc.document_id}')">Delete</button>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

function selectedDocIds() {
  return Array.from(document.querySelectorAll(".doc-check:checked")).map((el) => el.value);
}

$("upload-btn").addEventListener("click", async () => {
  const files = $("pdf-files").files;
  if (!files.length) return alert("Select one or more PDF files first.");
  const form = new FormData();
  for (const f of files) form.append("files", f);
  $("upload-status").textContent = `Uploading & indexing ${files.length} PDF(s)...`;
  try {
    const res = await fetch("/documents/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    const errText = (data.errors || []).map((e) => `${e.filename}: ${e.error}`).join("; ");
    $("upload-status").textContent = `Processed ${data.uploaded_count} file(s). ${errText}`;
    await loadDocuments();
  } catch (e) {
    $("upload-status").textContent = `Error: ${e.message}`;
  }
});

$("refresh-docs-btn").addEventListener("click", loadDocuments);

window.deleteDoc = async (id) => {
  await fetch(`/documents/${id}`, { method: "DELETE" });
  await loadDocuments();
};

window.reindexDoc = async (id) => {
  $("upload-status").textContent = `Reindexing ${id}...`;
  await fetch(`/documents/${id}/reindex`, { method: "POST" });
  $("upload-status").textContent = `Reindexed ${id}.`;
  await loadDocuments();
};

function buildPayload() {
  return {
    question: $("question-input").value.trim(),
    document_ids: selectedDocIds(),
    retrieval_mode: $("mode-select").value,
    reranking_enabled: $("rerank-enabled").checked,
    top_k: Number($("top-k").value),
    rerank_top_k: Number($("rerank-top-k").value),
    model: $("model-select").value,
    context_size: Number($("ctx-size").value),
    max_tokens: Number($("max-tokens").value),
    num_threads: Number($("num-threads").value),
  };
}

$("retrieval-btn").addEventListener("click", async () => {
  const payload = buildPayload();
  if (!payload.question) return alert("Enter a question.");
  $("answer-output").textContent = "(Retrieval-only test — Ollama not called)";
  $("citation-status").textContent = "";
  const res = await fetch("/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  renderChunks(data.results || []);
  renderMetrics(data.metrics || {}, "(none)");
});

$("ask-btn").addEventListener("click", async () => {
  const payload = buildPayload();
  if (!payload.question) return alert("Enter a question.");
  $("answer-output").textContent = "";
  $("citation-status").textContent = "Streaming...";
  $("stop-btn").disabled = false;
  abortController = new AbortController();

  try {
    const res = await fetch("/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: abortController.signal,
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        const evt = JSON.parse(part.slice(6));
        if (evt.type === "sources") {
          renderSources(evt.sources || []);
        } else if (evt.type === "token") {
          $("answer-output").textContent += evt.content;
        } else if (evt.type === "done") {
          const cv = evt.citation_validation || {};
          $("citation-status").textContent = cv.valid
            ? `Citations valid (${(cv.cited_ids || []).join(", ") || "none"})`
            : `Citation warning: ${cv.reason}`;
          renderMetrics(evt.metrics || {}, evt.model);
        } else if (evt.type === "error") {
          $("citation-status").textContent = `Error: ${evt.detail}`;
        }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") {
      $("citation-status").textContent = `Error: ${e.message}`;
    } else {
      $("citation-status").textContent = "Generation stopped.";
    }
  } finally {
    $("stop-btn").disabled = true;
    abortController = null;
  }
});

$("stop-btn").addEventListener("click", () => {
  if (abortController) abortController.abort();
});

$("clear-btn").addEventListener("click", () => {
  $("question-input").value = "";
  $("answer-output").textContent = "";
  $("citation-status").textContent = "";
  $("sources-list").textContent = "No sources yet.";
  $("metrics-table").querySelector("tbody").innerHTML = "";
});

function renderSources(sources) {
  if (!sources.length) {
    $("sources-list").textContent = "No matching sources retrieved.";
    return;
  }
  $("sources-list").innerHTML = sources
    .map(
      (s) => `
    <div class="source-item">
      <strong>[${s.source_id}]</strong>
      <a href="/documents/${s.document_id}/download#page=${s.page_number}" target="_blank">
        ${s.filename} (Page ${s.page_number})
      </a>
      | Retrieval: ${s.retrieval_score?.toFixed?.(4) ?? "-"}
      | Rerank: ${s.rerank_score?.toFixed?.(4) ?? "-"}
      <div>${s.text}</div>
    </div>`
    )
    .join("");
}

function renderChunks(chunks) {
  if (!chunks.length) {
    $("sources-list").textContent = "No matching chunks retrieved.";
    return;
  }
  $("sources-list").innerHTML = chunks
    .map(
      (c, i) => `
    <div class="source-item">
      <strong>#${i + 1}</strong>
      <a href="/documents/${c.document_id}/download#page=${c.page_number}" target="_blank">
        ${c.filename} (Page ${c.page_number})
      </a>
      | Score: ${c.score?.toFixed?.(4) ?? "-"}
      | Rerank: ${c.rerank_score?.toFixed?.(4) ?? "-"}
      <div>${c.text}</div>
    </div>`
    )
    .join("");
}

function renderMetrics(m, modelName) {
  const rows = [
    ["Selected Model", modelName || "-"],
    ["Query Embedding (ms)", m.embedding_ms],
    ["Semantic Search (ms)", m.semantic_search_ms],
    ["BM25 Search (ms)", m.keyword_search_ms],
    ["Hybrid Fusion (ms)", m.fusion_ms],
    ["Reranking (ms)", m.reranking_ms],
    ["Context Building (ms)", m.context_building_ms],
    ["Ollama Model Load (ms)", m.model_load_ms],
    ["Time to First Token (ms)", m.time_to_first_token_ms],
    ["LLM Generation (ms)", m.generation_ms],
    ["Tokens / sec", m.tokens_per_second],
    ["Total Response Time (ms)", m.total_ms],
    ["Process RAM RSS (MiB)", m.ram_rss_mb],
  ];
  $("metrics-table").querySelector("tbody").innerHTML = rows
    .map(([k, v]) => `<tr><td>${k}</td><td>${v ?? "null"}</td></tr>`)
    .join("");
}

init();
