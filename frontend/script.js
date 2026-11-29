/* StudyMate AI Frontend Controller */
(() => {
  "use strict";

  const MODE_LABELS = {
    ask: "Ask Notes",
    explain: "Explain Concept",
    summarize: "Chapter Summary",
    compare: "Compare Topics",
    quiz: "Practice Quiz",
    cheatsheet: "Exam Cheat Sheet",
  };

  const state = {
    sessionId: null,
    mode: "ask",
    documents: [],
    activeDocIds: new Set(),
    sessions: [],
    latestCitations: [],
    isSending: false,
  };

  const el = {
    leftSidebar: document.getElementById("leftSidebar"),
    rightSidebar: document.getElementById("rightSidebar"),
    mobileBackdrop: document.getElementById("mobileBackdrop"),
    openLeftSidebarBtn: document.getElementById("openLeftSidebarBtn"),
    closeLeftSidebarBtn: document.getElementById("closeLeftSidebarBtn"),
    openRightSidebarBtn: document.getElementById("openRightSidebarBtn"),
    closeRightSidebarBtn: document.getElementById("closeRightSidebarBtn"),

    newChatBtn: document.getElementById("newChatBtn"),
    navItems: document.querySelectorAll(".nav-item[data-nav]"),
    navSections: {
      chat: document.getElementById("navSectionChat"),
      documents: document.getElementById("navSectionDocuments"),
      knowledge: document.getElementById("navSectionKnowledge"),
      settings: document.getElementById("navSectionSettings"),
    },

    historyCountBadge: document.getElementById("historyCountBadge"),
    docsCountBadge: document.getElementById("docsCountBadge"),
    chatHistoryList: document.getElementById("chatHistoryList"),
    leftDocsList: document.getElementById("leftDocsList"),
    rightDocsList: document.getElementById("rightDocsList"),
    sidebarUploadTrigger: document.getElementById("sidebarUploadTrigger"),

    kbDocCount: document.getElementById("kbDocCount"),
    kbChunkCount: document.getElementById("kbChunkCount"),
    kbDimCount: document.getElementById("kbDimCount"),
    kbSelectAllDocsBtn: document.getElementById("kbSelectAllDocsBtn"),
    toggleAllDocsBtn: document.getElementById("toggleAllDocsBtn"),

    settingsApiStatus: document.getElementById("settingsApiStatus"),
    settingsModelName: document.getElementById("settingsModelName"),
    settingsEmbedModel: document.getElementById("settingsEmbedModel"),
    settingsMaxUpload: document.getElementById("settingsMaxUpload"),
    maxSizeLabel: document.getElementById("maxSizeLabel"),
    apiStatusDot: document.getElementById("apiStatusDot"),
    apiStatusLabel: document.getElementById("apiStatusLabel"),

    activeChatTitle: document.getElementById("activeChatTitle"),
    activeScopeSubtitle: document.getElementById("activeScopeSubtitle"),
    modePills: document.querySelectorAll(".mode-pill[data-mode]"),
    activeModePill: document.getElementById("activeModePill"),
    activeDocsCountPill: document.getElementById("activeDocsCountPill"),

    chatMessagesContainer: document.getElementById("chatMessagesContainer"),
    welcomeHero: document.getElementById("welcomeHero"),
    chatForm: document.getElementById("chatForm"),
    chatInput: document.getElementById("chatInput"),
    sendBtn: document.getElementById("sendBtn"),

    uploadDropzone: document.getElementById("uploadDropzone"),
    fileInput: document.getElementById("fileInput"),
    browseFilesBtn: document.getElementById("browseFilesBtn"),
    uploadProgressBox: document.getElementById("uploadProgressBox"),
    uploadProgressText: document.getElementById("uploadProgressText"),

    citationsPanel: document.getElementById("citationsPanel"),
    citationsCountBadge: document.getElementById("citationsCountBadge"),

    openSummarizeModalBtn: document.getElementById("openSummarizeModalBtn"),
    openCompareModalBtn: document.getElementById("openCompareModalBtn"),
    summarizeForm: document.getElementById("summarizeForm"),
    summarizeDocSelect: document.getElementById("summarizeDocSelect"),
    summarizeTopicInput: document.getElementById("summarizeTopicInput"),
    compareForm: document.getElementById("compareForm"),
    compareTopicA: document.getElementById("compareTopicA"),
    compareTopicB: document.getElementById("compareTopicB"),

    docPreviewTitle: document.getElementById("docPreviewTitle"),
    docPreviewMeta: document.getElementById("docPreviewMeta"),
    docPreviewSections: document.getElementById("docPreviewSections"),
    docPreviewText: document.getElementById("docPreviewText"),

    toastContainer: document.getElementById("toastContainer"),
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, variant = "info") {
    const id = "toast_" + Date.now();
    const bgClass =
      variant === "error"
        ? "text-bg-danger"
        : variant === "success"
        ? "text-bg-success"
        : "text-bg-dark border border-success border-opacity-50";

    const html = `
      <div id="${id}" class="toast align-items-center ${bgClass}" role="alert" aria-live="assertive" aria-atomic="true">
        <div class="d-flex">
          <div class="toast-body small">${escapeHtml(message)}</div>
          <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button>
        </div>
      </div>`;
    el.toastContainer.insertAdjacentHTML("beforeend", html);
    const toastEl = document.getElementById(id);
    const toast = new bootstrap.Toast(toastEl, { delay: 4000 });
    toastEl.addEventListener("hidden.bs.toast", () => toastEl.remove());
    toast.show();
  }

  function renderMarkdown(rawText) {
    let text = escapeHtml(rawText);

    text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    text = text.replace(
      /\[Source\s+(\d+)\]/gi,
      '<span class="citation-badge" data-source-index="$1">[Source $1]</span>'
    );

    const lines = text.split("\n");
    const out = [];
    let inList = false;

    for (const line of lines) {
      const trimmed = line.trim();
      if (/^#{1,4}\s+/.test(trimmed)) {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        const headingText = trimmed.replace(/^#{1,4}\s+/, "");
        out.push(`<h6 class="mt-2 mb-1 text-accent fw-semibold">${headingText}</h6>`);
      } else if (/^[-*]\s+/.test(trimmed)) {
        if (!inList) {
          out.push('<ul class="mb-2 ps-3">');
          inList = true;
        }
        out.push(`<li>${trimmed.replace(/^[-*]\s+/, "")}</li>`);
      } else if (trimmed === "") {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        out.push("<br/>");
      } else {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        out.push(`<div>${line}</div>`);
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || `Request failed (${resp.status})`);
    }
    return data;
  }

  function setMode(mode) {
    if (!MODE_LABELS[mode]) return;
    state.mode = mode;
    el.modePills.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    });
    el.activeModePill.textContent = MODE_LABELS[mode];
  }

  function updateScopeIndicators() {
    const total = state.documents.length;
    const activeCount = state.activeDocIds.size;
    el.activeDocsCountPill.textContent = `${activeCount} / ${total} docs active`;

    if (total === 0) {
      el.activeScopeSubtitle.textContent = "Upload notes or textbooks to start studying";
    } else if (activeCount === 0) {
      el.activeScopeSubtitle.textContent = "No documents selected — select at least one in Study Library";
    } else if (activeCount === total) {
      el.activeScopeSubtitle.textContent = `Searching across all ${total} study file(s)`;
    } else {
      el.activeScopeSubtitle.textContent = `Filtered to ${activeCount} selected study file(s)`;
    }

    el.toggleAllDocsBtn.textContent =
      total > 0 && activeCount === total ? "Deselect All" : "Select All";
  }

  async function refreshHealth() {
    try {
      const data = await apiFetch("/health");
      el.settingsModelName.textContent = data.model || "-";
      el.settingsEmbedModel.textContent = data.embedding_model || "-";
      el.settingsMaxUpload.textContent = `${data.max_file_size_mb || 15} MB`;
      el.maxSizeLabel.textContent = String(data.max_file_size_mb || 15);

      if (data.gemini_configured) {
        el.apiStatusDot.className = "status-dot online";
        el.apiStatusLabel.textContent = "Gemini Ready";
        el.settingsApiStatus.className = "badge bg-success";
        el.settingsApiStatus.textContent = "Configured";
      } else {
        el.apiStatusDot.className = "status-dot warning";
        el.apiStatusLabel.textContent = "API Key Missing";
        el.settingsApiStatus.className = "badge bg-warning text-dark";
        el.settingsApiStatus.textContent = "Missing Key";
      }

      if (data.knowledge_base) {
        el.kbDocCount.textContent = data.knowledge_base.document_count ?? 0;
        el.kbChunkCount.textContent = data.knowledge_base.chunk_count ?? 0;
        el.kbDimCount.textContent = data.knowledge_base.embedding_dimension ?? 768;
      }
    } catch {
      el.apiStatusDot.className = "status-dot offline";
      el.apiStatusLabel.textContent = "Backend Offline";
      el.settingsApiStatus.className = "badge bg-danger";
      el.settingsApiStatus.textContent = "Offline";
    }
  }

  async function refreshDocuments() {
    try {
      const data = await apiFetch("/documents");
      const docs = data.documents || [];
      const prevIds = new Set(state.documents.map((d) => d.id));
      state.documents = docs;

      docs.forEach((doc) => {
        if (!prevIds.has(doc.id)) {
          state.activeDocIds.add(doc.id);
        }
      });

      const currentIds = new Set(docs.map((d) => d.id));
      Array.from(state.activeDocIds).forEach((id) => {
        if (!currentIds.has(id)) state.activeDocIds.delete(id);
      });

      el.docsCountBadge.textContent = String(docs.length);
      if (data.knowledge_base) {
        el.kbDocCount.textContent = data.knowledge_base.document_count ?? docs.length;
        el.kbChunkCount.textContent = data.knowledge_base.chunk_count ?? 0;
      }

      renderDocuments();
      updateScopeIndicators();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderDocuments() {
    const docs = state.documents;

    el.summarizeDocSelect.innerHTML = '<option value="">All Active Documents</option>';
    docs.forEach((doc) => {
      const opt = document.createElement("option");
      opt.value = doc.id;
      opt.textContent = doc.filename;
      el.summarizeDocSelect.appendChild(opt);
    });

    if (docs.length === 0) {
      el.rightDocsList.innerHTML = '<div class="empty-mini">No documents indexed yet.</div>';
      el.leftDocsList.innerHTML = '<div class="empty-mini">No study materials uploaded yet.</div>';
      return;
    }

    el.rightDocsList.innerHTML = docs
      .map((doc) => {
        const isActive = state.activeDocIds.has(doc.id);
        return `
          <div class="doc-item ${isActive ? "active-doc" : ""}" data-doc-id="${escapeHtml(doc.id)}">
            <div class="d-flex align-items-start justify-content-between gap-2">
              <div class="form-check m-0">
                <input class="form-check-input doc-toggle-cb" type="checkbox" ${isActive ? "checked" : ""} data-doc-id="${escapeHtml(doc.id)}" id="cb_${escapeHtml(doc.id)}" />
                <label class="form-check-label small fw-semibold" for="cb_${escapeHtml(doc.id)}">${escapeHtml(doc.filename)}</label>
              </div>
              <div class="d-flex gap-1">
                <button class="btn btn-xs btn-glass doc-preview-btn" data-doc-id="${escapeHtml(doc.id)}" title="Preview text">
                  <i class="bi bi-eye"></i>
                </button>
                <button class="btn btn-xs btn-glass text-danger doc-delete-btn" data-doc-id="${escapeHtml(doc.id)}" title="Delete file">
                  <i class="bi bi-trash"></i>
                </button>
              </div>
            </div>
            <div class="text-secondary mt-1" style="font-size: 0.72rem;">
              ${escapeHtml(doc.file_type)} • ${doc.page_count} pg • ${doc.chunk_count} chunks
            </div>
          </div>`;
      })
      .join("");

    el.leftDocsList.innerHTML = docs
      .map(
        (doc) => `
        <div class="doc-item d-flex align-items-center justify-content-between gap-2">
          <div class="text-truncate small">${escapeHtml(doc.filename)}</div>
          <span class="badge bg-dark border border-secondary border-opacity-25">${escapeHtml(doc.file_type)}</span>
        </div>`
      )
      .join("");
  }

  async function handleFilesUpload(fileList) {
    if (!fileList || fileList.length === 0) return;
    const formData = new FormData();
    for (const f of fileList) {
      formData.append("files", f);
    }

    el.uploadProgressBox.classList.remove("d-none");
    el.uploadProgressText.textContent = `Indexing ${fileList.length} study file(s)...`;

    try {
      const data = await apiFetch("/upload", { method: "POST", body: formData });
      const count = (data.uploaded || []).length;
      if (count > 0) {
        showToast(`Indexed ${count} study document(s) successfully.`, "success");
      }
      if (data.errors && data.errors.length > 0) {
        data.errors.forEach((e) => showToast(`${e.filename}: ${e.error}`, "error"));
      }
      await refreshDocuments();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      el.uploadProgressBox.classList.add("d-none");
      el.fileInput.value = "";
    }
  }

  async function refreshHistory() {
    try {
      const data = await apiFetch("/history");
      state.sessions = data.sessions || [];
      el.historyCountBadge.textContent = String(state.sessions.length);

      if (state.sessions.length === 0) {
        el.chatHistoryList.innerHTML =
          '<div class="empty-mini">No study sessions yet. Ask a question from your notes to begin.</div>';
        return;
      }

      el.chatHistoryList.innerHTML = state.sessions
        .map(
          (s) => `
          <div class="history-item ${s.session_id === state.sessionId ? "active" : ""}" data-session-id="${escapeHtml(s.session_id)}">
            <div class="history-title">${escapeHtml(s.title)}</div>
            <button class="btn btn-xs btn-link text-secondary p-0 history-delete-btn" data-session-id="${escapeHtml(s.session_id)}" title="Delete session">
              <i class="bi bi-trash"></i>
            </button>
          </div>`
        )
        .join("");
    } catch {
      /* ignore silent history refresh errors */
    }
  }

  function renderCitations(citations) {
    state.latestCitations = citations || [];
    el.citationsCountBadge.textContent = String(state.latestCitations.length);

    if (state.latestCitations.length === 0) {
      el.citationsPanel.innerHTML =
        '<div class="empty-mini">Citations for the latest answer will appear here with page numbers and relevance scores.</div>';
      return;
    }

    el.citationsPanel.innerHTML = state.latestCitations
      .map(
        (c) => `
        <div class="citation-card" id="citation_card_${c.source_index}">
          <div class="d-flex align-items-center justify-content-between mb-1">
            <span class="citation-badge">[Source ${c.source_index}]</span>
            <span class="small font-mono text-accent">${Math.round((c.relevance_score || 0) * 100)}% match</span>
          </div>
          <div class="small fw-semibold text-truncate">${escapeHtml(c.document_name)}</div>
          <div class="text-secondary mb-1" style="font-size: 0.72rem;">
            ${c.page_number ? `Page ${c.page_number} • ` : ""}${escapeHtml(c.section || "General")}
          </div>
          <div class="small text-secondary" style="font-size: 0.78rem;">${escapeHtml(c.excerpt)}</div>
        </div>`
      )
      .join("");
  }

  function appendMessage(role, content, mode, citations = []) {
    if (el.welcomeHero) {
      el.welcomeHero.classList.add("d-none");
    }
    const modeLabel = MODE_LABELS[mode] || "Ask Notes";
    const row = document.createElement("div");
    row.className = `msg-row ${role}`;

    const headerLabel = role === "user" ? "You" : "StudyMate AI";
    const bodyHtml = role === "user" ? escapeHtml(content).replace(/\n/g, "<br/>") : renderMarkdown(content);

    let citationsFooter = "";
    if (role === "assistant" && citations && citations.length > 0) {
      const pills = citations
        .map(
          (c) =>
            `<span class="citation-badge" data-source-index="${c.source_index}">[Source ${c.source_index}] ${escapeHtml(c.document_name)}${c.page_number ? ` p.${c.page_number}` : ""}</span>`
        )
        .join("");
      citationsFooter = `<div class="msg-citations-bar">${pills}</div>`;
    }

    row.innerHTML = `
      <div class="msg-bubble">
        <div class="msg-header">
          <strong>${headerLabel}</strong>
          <span class="mode-tag">${escapeHtml(modeLabel)}</span>
        </div>
        <div class="msg-body">${bodyHtml}</div>
        ${citationsFooter}
      </div>`;

    el.chatMessagesContainer.appendChild(row);
    el.chatMessagesContainer.scrollTop = el.chatMessagesContainer.scrollHeight;
  }

  function appendLoadingBubble() {
    if (el.welcomeHero) el.welcomeHero.classList.add("d-none");
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    row.id = "loadingBubble";
    row.innerHTML = `
      <div class="msg-bubble">
        <div class="d-flex align-items-center gap-2 small text-secondary">
          <div class="spinner-border spinner-border-sm text-success" role="status"></div>
          <span>Searching your study materials...</span>
        </div>
      </div>`;
    el.chatMessagesContainer.appendChild(row);
    el.chatMessagesContainer.scrollTop = el.chatMessagesContainer.scrollHeight;
  }

  function removeLoadingBubble() {
    const node = document.getElementById("loadingBubble");
    if (node) node.remove();
  }

  async function sendQuestion(questionText) {
    const q = questionText.trim();
    if (!q || state.isSending) return;

    state.isSending = true;
    el.sendBtn.disabled = true;
    el.chatInput.value = "";
    el.chatInput.style.height = "auto";

    appendMessage("user", q, state.mode);
    appendLoadingBubble();

    try {
      const activeIds =
        state.documents.length > 0 ? Array.from(state.activeDocIds) : null;

      const data = await apiFetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          mode: state.mode,
          session_id: state.sessionId,
          active_doc_ids: activeIds,
        }),
      });

      removeLoadingBubble();
      state.sessionId = data.session_id;
      el.activeChatTitle.textContent = data.session_title || "StudyMate AI Session";
      appendMessage("assistant", data.answer, data.mode, data.citations || []);
      renderCitations(data.citations || []);
      await refreshHistory();
    } catch (err) {
      removeLoadingBubble();
      showToast(err.message, "error");
    } finally {
      state.isSending = false;
      el.sendBtn.disabled = false;
      el.chatInput.focus();
    }
  }

  async function loadSession(sessionId) {
    try {
      const data = await apiFetch(`/history?session_id=${encodeURIComponent(sessionId)}`);
      state.sessionId = data.session_id;
      el.activeChatTitle.textContent = data.title || "Study Session";
      el.chatMessagesContainer.querySelectorAll(".msg-row").forEach((n) => n.remove());

      const msgs = data.messages || [];
      if (msgs.length === 0) {
        el.welcomeHero.classList.remove("d-none");
        renderCitations([]);
      } else {
        el.welcomeHero.classList.add("d-none");
        let lastCitations = [];
        msgs.forEach((m) => {
          appendMessage(m.role, m.content, m.mode || "ask", m.citations || []);
          if (m.role === "assistant") lastCitations = m.citations || [];
        });
        renderCitations(lastCitations);
      }
      await refreshHistory();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function startNewChat() {
    state.sessionId = null;
    el.activeChatTitle.textContent = "StudyMate AI Assistant";
    el.chatMessagesContainer.querySelectorAll(".msg-row").forEach((n) => n.remove());
    if (el.welcomeHero) el.welcomeHero.classList.remove("d-none");
    renderCitations([]);
    refreshHistory();
  }

  function closeDrawers() {
    el.leftSidebar.classList.remove("open");
    el.rightSidebar.classList.remove("open");
    el.mobileBackdrop.classList.add("d-none");
  }

  function bindEvents() {
    el.navItems.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.nav;
        el.navItems.forEach((b) => b.classList.toggle("active", b === btn));
        Object.entries(el.navSections).forEach(([key, sec]) => {
          sec.classList.toggle("d-none", key !== target);
        });
      });
    });

    el.modePills.forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });

    el.newChatBtn.addEventListener("click", startNewChat);

    el.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendQuestion(el.chatInput.value);
    });

    el.chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendQuestion(el.chatInput.value);
      }
    });

    el.chatInput.addEventListener("input", () => {
      el.chatInput.style.height = "auto";
      el.chatInput.style.height = Math.min(el.chatInput.scrollHeight, 150) + "px";
    });

    document.querySelectorAll(".prompt-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        if (chip.dataset.mode) setMode(chip.dataset.mode);
        el.chatInput.value = chip.dataset.prompt || "";
        el.chatInput.focus();
      });
    });

    el.browseFilesBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      el.fileInput.click();
    });
    el.sidebarUploadTrigger.addEventListener("click", () => el.fileInput.click());
    el.uploadDropzone.addEventListener("click", () => el.fileInput.click());
    el.fileInput.addEventListener("change", () => handleFilesUpload(el.fileInput.files));

    el.uploadDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      el.uploadDropzone.classList.add("drag-over");
    });
    el.uploadDropzone.addEventListener("dragleave", () => {
      el.uploadDropzone.classList.remove("drag-over");
    });
    el.uploadDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      el.uploadDropzone.classList.remove("drag-over");
      handleFilesUpload(e.dataTransfer.files);
    });

    el.toggleAllDocsBtn.addEventListener("click", () => {
      const allSelected = state.documents.length > 0 && state.activeDocIds.size === state.documents.length;
      if (allSelected) {
        state.activeDocIds.clear();
      } else {
        state.documents.forEach((d) => state.activeDocIds.add(d.id));
      }
      renderDocuments();
      updateScopeIndicators();
    });

    el.kbSelectAllDocsBtn.addEventListener("click", () => {
      state.documents.forEach((d) => state.activeDocIds.add(d.id));
      renderDocuments();
      updateScopeIndicators();
      showToast("All uploaded study materials activated.", "success");
    });

    el.rightDocsList.addEventListener("click", async (e) => {
      const cb = e.target.closest(".doc-toggle-cb");
      if (cb) {
        const id = cb.dataset.docId;
        if (cb.checked) state.activeDocIds.add(id);
        else state.activeDocIds.delete(id);
        renderDocuments();
        updateScopeIndicators();
        return;
      }

      const previewBtn = e.target.closest(".doc-preview-btn");
      if (previewBtn) {
        const id = previewBtn.dataset.docId;
        try {
          const doc = await apiFetch(`/documents/${encodeURIComponent(id)}/preview`);
          el.docPreviewTitle.textContent = doc.filename;
          el.docPreviewMeta.textContent = `${doc.file_type} • ${doc.page_count} pages • ${doc.chunk_count} chunks`;
          el.docPreviewSections.innerHTML = (doc.sections || [])
            .map((s) => `<span class="badge bg-dark border border-success border-opacity-50 me-1 mb-1">${escapeHtml(s)}</span>`)
            .join("");
          el.docPreviewText.textContent = doc.preview_text || "";
          new bootstrap.Modal(document.getElementById("docPreviewModal")).show();
        } catch (err) {
          showToast(err.message, "error");
        }
        return;
      }

      const delBtn = e.target.closest(".doc-delete-btn");
      if (delBtn) {
        const id = delBtn.dataset.docId;
        try {
          await apiFetch(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
          showToast("Study document removed.", "info");
          await refreshDocuments();
        } catch (err) {
          showToast(err.message, "error");
        }
      }
    });

    el.chatHistoryList.addEventListener("click", async (e) => {
      const delBtn = e.target.closest(".history-delete-btn");
      if (delBtn) {
        e.stopPropagation();
        const sid = delBtn.dataset.sessionId;
        try {
          await apiFetch(`/history/${encodeURIComponent(sid)}`, { method: "DELETE" });
          if (state.sessionId === sid) startNewChat();
          else await refreshHistory();
        } catch (err) {
          showToast(err.message, "error");
        }
        return;
      }

      const item = e.target.closest(".history-item");
      if (item) {
        loadSession(item.dataset.sessionId);
        closeDrawers();
      }
    });

    el.chatMessagesContainer.addEventListener("click", (e) => {
      const badge = e.target.closest(".citation-badge[data-source-index]");
      if (!badge) return;
      const idx = badge.dataset.sourceIndex;
      const card = document.getElementById(`citation_card_${idx}`);
      if (card) {
        document.querySelectorAll(".citation-card.highlight").forEach((c) => c.classList.remove("highlight"));
        card.classList.add("highlight");
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });

    el.openSummarizeModalBtn.addEventListener("click", () => {
      new bootstrap.Modal(document.getElementById("summarizeModal")).show();
    });
    el.openCompareModalBtn.addEventListener("click", () => {
      new bootstrap.Modal(document.getElementById("compareModal")).show();
    });

    el.summarizeForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const modal = bootstrap.Modal.getInstance(document.getElementById("summarizeModal"));
      if (modal) modal.hide();

      const docId = el.summarizeDocSelect.value || null;
      const topic = el.summarizeTopicInput.value.trim() || null;
      const label = topic ? `Summarize: ${topic}` : "Summarize study materials";

      appendMessage("user", label, "summarize");
      appendLoadingBubble();
      try {
        const data = await apiFetch("/summarize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            doc_id: docId,
            chapter_or_topic: topic,
            active_doc_ids: Array.from(state.activeDocIds),
            session_id: state.sessionId,
          }),
        });
        removeLoadingBubble();
        state.sessionId = data.session_id;
        el.activeChatTitle.textContent = data.session_title || "Study Summary";
        appendMessage("assistant", data.answer, "summarize", data.citations || []);
        renderCitations(data.citations || []);
        await refreshHistory();
      } catch (err) {
        removeLoadingBubble();
        showToast(err.message, "error");
      }
    });

    el.compareForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const modal = bootstrap.Modal.getInstance(document.getElementById("compareModal"));
      if (modal) modal.hide();

      const topicA = el.compareTopicA.value.trim();
      const topicB = el.compareTopicB.value.trim();
      if (!topicA || !topicB) return;

      appendMessage("user", `Compare '${topicA}' vs '${topicB}'`, "compare");
      appendLoadingBubble();
      try {
        const data = await apiFetch("/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            topic_a: topicA,
            topic_b: topicB,
            session_id: state.sessionId,
          }),
        });
        removeLoadingBubble();
        state.sessionId = data.session_id;
        el.activeChatTitle.textContent = data.session_title || "Topic Comparison";
        appendMessage("assistant", data.answer, "compare", data.citations || []);
        renderCitations(data.citations || []);
        await refreshHistory();
      } catch (err) {
        removeLoadingBubble();
        showToast(err.message, "error");
      }
    });

    el.openLeftSidebarBtn.addEventListener("click", () => {
      el.leftSidebar.classList.add("open");
      el.mobileBackdrop.classList.remove("d-none");
    });
    el.openRightSidebarBtn.addEventListener("click", () => {
      el.rightSidebar.classList.add("open");
      el.mobileBackdrop.classList.remove("d-none");
    });
    el.closeLeftSidebarBtn.addEventListener("click", closeDrawers);
    el.closeRightSidebarBtn.addEventListener("click", closeDrawers);
    el.mobileBackdrop.addEventListener("click", closeDrawers);
  }

  async function init() {
    bindEvents();
    await Promise.all([refreshHealth(), refreshDocuments(), refreshHistory()]);
  }

  init();
})();
