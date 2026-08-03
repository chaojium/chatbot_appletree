const state = {
  states: [],
  selectedStates: new Set(),
  highlightTerms: [],
  pendingClarification: null,
};

const TOPIC_HIGHLIGHT_PROFILES = [
  {
    triggers: ["vapor intrusion", "vapour intrusion", "soil vapor", "soil gas", "indoor air"],
    terms: ["vapor intrusion", "vapour intrusion", "soil vapor", "soil gas", "indoor air", "VI"],
  },
  { triggers: ["technical assistance", "technical assist"], terms: ["technical assistance", "technical assist", "TA", "TAs"] },
  { triggers: ["health education", "heat"], terms: ["health education", "HEAT"] },
  { triggers: ["soilshop", "soil shop"], terms: ["soilSHOP", "soil shop"] },
  { triggers: ["health consultation", "public health assessment", "pha"], terms: ["health consultation", "letter health consultation", "public health assessment", "HC", "LHC", "PHA"] },
  { triggers: ["cspece", "choose safe places", "early care and education"], terms: ["CSPECE", "Choose Safe Places", "early care and education"] },
  { triggers: ["people reached", "people educated"], terms: ["people reached", "people educated"] },
  { triggers: ["success story"], terms: ["success story", "success stories"] },
];

const statusText = document.querySelector("#statusText");
const stateFilters = document.querySelector("#stateFilters");
const messages = document.querySelector("#messages");
const citationList = document.querySelector("#citationList");
const form = document.querySelector("#chatForm");
const input = document.querySelector("#questionInput");
const clearButton = document.querySelector("#clearButton");
const composerStatus = document.querySelector("#composerStatus");
const thinkingBanner = document.querySelector("#thinkingBanner");
const modelRunningBar = document.querySelector("#modelRunningBar");
const uploadForm = document.querySelector("#uploadForm");
const pdfUpload = document.querySelector("#pdfUpload");
const uploadButton = document.querySelector("#uploadButton");
const uploadStatus = document.querySelector("#uploadStatus");

async function loadStatus() {
  const response = await fetch("/api/status");
  const payload = await response.json();
  state.states = payload.states || [];
  if (stateFilters) {
    renderStates();
  }

  if (!payload.indexed) {
    statusText.textContent = "No index found. Run scripts/ingest_pdfs.py first.";
    return;
  }
  const manifest = payload.manifest || {};
  const llmMode = payload.llm && payload.llm.configured ? `LLM: ${payload.llm.model}` : "LLM: local fallback";
  const vectorBackend = payload.vector_backend || "not loaded";
  statusText.textContent = `${manifest.file_count || 0} PDFs, ${manifest.document_count || 0} indexed chunks, ${state.states.length} states - Vector: ${vectorBackend} - ${llmMode}`;
  return;
  statusText.textContent = `${manifest.file_count || 0} PDFs, ${manifest.document_count || 0} indexed chunks, ${state.states.length} states · ${llmMode}`;
}

function renderStates() {
  if (!stateFilters) {
    return;
  }
  stateFilters.innerHTML = "";
  state.states.forEach((code) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "state-option";
    button.textContent = code;
    button.classList.toggle("selected", state.selectedStates.has(code));
    button.addEventListener("click", () => {
      if (state.selectedStates.has(code)) {
        state.selectedStates.delete(code);
      } else {
        state.selectedStates.add(code);
      }
      button.classList.toggle("selected", state.selectedStates.has(code));
    });
    stateFilters.appendChild(button);
  });
}

function addMessage(role, text, citations = [], highlightTerms = []) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : "Analyst";
  const body = document.createElement("div");
  body.className = "message-body";
  renderMessageContent(body, text, citations, highlightTerms);
  article.append(label, body);
  messages.appendChild(article);
  scrollMessageIntoView(article);
  return article;
}

function updateMessage(article, text, citations = [], highlightTerms = []) {
  const body = article.querySelector(".message-body");
  if (!body) {
    return;
  }
  body.innerHTML = "";
  renderMessageContent(body, text, citations, highlightTerms);
  scrollMessageIntoView(article);
}

function scrollMessageIntoView(article) {
  messages.scrollTop = messages.scrollHeight;
  article.scrollIntoView({ block: "end", inline: "nearest" });
}

function showPendingAssistantMessage() {
  const existing = document.querySelector("#pendingAssistantMessage");
  if (existing) {
    messages.appendChild(existing);
    scrollMessageIntoView(existing);
    return existing;
  }

  const article = addMessage("assistant", "Thinking...");
  article.id = "pendingAssistantMessage";
  article.classList.add("thinking-placeholder");
  // Force layout so the browser paints the placeholder before the network request.
  article.getBoundingClientRect();
  return article;
}

function finishPendingAssistantMessage(article, text, citations = [], highlightTerms = []) {
  article.classList.remove("thinking-placeholder");
  article.removeAttribute("id");
  updateMessage(article, text, citations, highlightTerms);
}

function setThinking(isThinking) {
  if (modelRunningBar) {
    modelRunningBar.classList.toggle("visible", isThinking);
  }
  if (composerStatus) {
    composerStatus.textContent = "";
    composerStatus.classList.toggle("visible", isThinking);
  }
}

function waitForPaint() {
  return new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(resolve));
  });
}

function renderMessageContent(container, text, citations = [], highlightTerms = []) {
  text = stripMarkdownLinks(text);
  const lines = text.split(/\r?\n/);
  const citationMap = buildCitationMap(citations);
  let index = 0;
  let paragraph = [];

  function flushParagraph() {
    if (!paragraph.length) {
      return;
    }
    const block = document.createElement("p");
    renderMessageText(block, paragraph.join("\n"), citationMap, highlightTerms);
    container.appendChild(block);
    paragraph = [];
  }

  while (index < lines.length) {
    if (isMarkdownTableStart(lines, index)) {
      flushParagraph();
      const tableLines = [];
      while (index < lines.length && lines[index].trim().startsWith("|")) {
        tableLines.push(lines[index]);
        index += 1;
      }
      container.appendChild(renderMarkdownTable(tableLines, citationMap, highlightTerms));
      continue;
    }

    if (!lines[index].trim()) {
      flushParagraph();
      index += 1;
      continue;
    }

    paragraph.push(lines[index]);
    index += 1;
  }

  flushParagraph();
  renderMessageEvidence(container, citations, highlightTerms);
}

function renderMessageEvidence(container, citations = [], highlightTerms = []) {
  if (!citations || citations.length === 0) {
    return;
  }

  const details = document.createElement("details");
  details.className = "message-evidence";

  const summary = document.createElement("summary");
  summary.textContent = `Evidence used (${citations.length})`;
  details.appendChild(summary);

  const list = document.createElement("ol");
  citations.forEach((citation) => {
    const item = document.createElement("li");
    const title = document.createElement(citation.is_metadata ? "span" : "a");
    title.className = "message-evidence-title";
    if (!citation.is_metadata) {
      title.href = `/api/pdf/${encodeURIComponent(citation.source_file)}#page=${citation.page}`;
      title.target = "_blank";
      title.rel = "noopener";
    }
    const location = citation.is_metadata ? "metadata" : `page ${citation.page}`;
    title.textContent = `${citation.source_file} - ${location} - ${formatEvidenceType(citation.evidence_type || "pdf_text")}`;

    const snippet = document.createElement("div");
    snippet.className = "message-evidence-snippet";
    appendHighlightedText(snippet, citation.snippet || "", highlightTerms);

    item.append(title, snippet);
    list.appendChild(item);
  });
  details.appendChild(list);
  container.appendChild(details);
}

function stripMarkdownLinks(text) {
  return text.replace(/\[([^\]]+)\]\(([^)]+)\)/g, "$1");
}

function isMarkdownTableStart(lines, index) {
  return (
    index + 1 < lines.length &&
    lines[index].trim().startsWith("|") &&
    /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(lines[index + 1])
  );
}

function renderMarkdownTable(lines, citationMap = new Map(), highlightTerms = []) {
  const wrapper = document.createElement("div");
  wrapper.className = "table-wrap";
  const table = document.createElement("table");
  table.className = "answer-table";

  const headers = splitMarkdownRow(lines[0]);
  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  headers.forEach((header) => {
    const th = document.createElement("th");
    renderMessageText(th, cleanMarkdownCell(header), citationMap, highlightTerms);
    headerRow.appendChild(th);
  });
  thead.appendChild(headerRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  lines.slice(2).forEach((line) => {
    const values = splitMarkdownRow(line);
    const row = document.createElement("tr");
    values.forEach((value) => {
      const td = document.createElement("td");
      const cleanedValue = cleanMarkdownCell(value);
      if (/⚠|review required|human review/i.test(cleanedValue)) {
        td.classList.add("review-flag-cell");
      }
      renderMessageText(td, cleanedValue, citationMap, highlightTerms);
      row.appendChild(td);
    });
    tbody.appendChild(row);
  });
  table.appendChild(tbody);
  wrapper.appendChild(table);
  return wrapper;
}

function splitMarkdownRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function cleanMarkdownCell(text) {
  return text.replace(/\*\*/g, "");
}

function renderMessageText(container, text, citationMap = new Map(), highlightTerms = []) {
  const sourcePattern = citationMap.sourcePattern;
  if (!sourcePattern) {
    appendHighlightedText(container, text, highlightTerms);
    return;
  }
  const citationPattern = new RegExp(`\\[?(${sourcePattern}),\\s*pages?\\s+([0-9,\\sand-]+)\\]?`, "gi");
  let lastIndex = 0;
  let match;

  while ((match = citationPattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      appendHighlightedText(container, text.slice(lastIndex, match.index), highlightTerms);
    }

    const sourceFile = match[1].trim();
    const pages = extractCitationPages(match[2]);
    const linkedAny = renderCitationLinks(container, sourceFile, pages, citationMap);
    if (!linkedAny) {
      container.appendChild(document.createTextNode(match[0]));
    }

    lastIndex = citationPattern.lastIndex;
  }

  if (lastIndex < text.length) {
    appendHighlightedText(container, text.slice(lastIndex), highlightTerms);
  }
}

function highlightTermsForQuestion(question) {
  const lower = question.toLowerCase();
  const terms = [];
  TOPIC_HIGHLIGHT_PROFILES.forEach((profile) => {
    if (profile.triggers.some((trigger) => lower.includes(trigger))) {
      terms.push(...profile.terms);
    }
  });
  return Array.from(new Set(terms.map((term) => term.trim()).filter(Boolean)));
}

function appendHighlightedText(container, text, highlightTerms = []) {
  const terms = highlightTerms
    .filter((term) => term && term.length >= 2)
    .sort((left, right) => right.length - left.length);
  if (!terms.length) {
    container.appendChild(document.createTextNode(text));
    return;
  }
  const pattern = new RegExp(`\\b(${terms.map(escapeRegExp).join("|")})\\b`, "gi");
  let lastIndex = 0;
  let match;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      container.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const mark = document.createElement("mark");
    mark.className = "topic-highlight";
    mark.textContent = match[0];
    container.appendChild(mark);
    lastIndex = pattern.lastIndex;
  }
  if (lastIndex < text.length) {
    container.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

function extractCitationPages(text) {
  return Array.from(new Set((text.match(/\d+/g) || []).map((value) => value.trim())));
}

function renderCitationLinks(container, sourceFile, pages, citationMap) {
  let linkedAny = false;
  pages.forEach((page, index) => {
    const evidenceNumber = citationMap.get(citationKey(sourceFile, page));
    if (!evidenceNumber) {
      return;
    }
    if (linkedAny) {
      container.appendChild(document.createTextNode(", "));
    }
    const link = document.createElement("a");
    link.className = "source-link";
    link.href = `/api/pdf/${encodeURIComponent(sourceFile)}#page=${page}`;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = `[${evidenceNumber}]`;
    link.title = `Open ${sourceFile} to page ${page}`;
    container.appendChild(link);
    linkedAny = true;
  });
  return linkedAny;
}

function buildCitationMap(citations) {
  const map = new Map();
  const sourceFiles = [];
  citations.forEach((citation, index) => {
    map.set(citationKey(citation.source_file, citation.page), index + 1);
    if (!sourceFiles.includes(citation.source_file)) {
      sourceFiles.push(citation.source_file);
    }
  });
  map.sourcePattern = sourceFiles
    .sort((left, right) => right.length - left.length)
    .map(escapeRegExp)
    .join("|");
  return map;
}

function citationKey(sourceFile, page) {
  return `${sourceFile}::${page}`;
}

function formatEvidenceType(value) {
  if (value === "pdf_text") {
    return "PDF text";
  }
  if (value === "ocr") {
    return "OCR";
  }
  if (value === "vision") {
    return "Vision";
  }
  if (value === "metadata") {
    return "Metadata";
  }
  if (value === "pdf_metadata") {
    return "PDF metadata";
  }
  return value || "Evidence";
}

function escapeRegExp(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function renderCitations(citations, highlightTerms = []) {
  citationList.innerHTML = "";
  if (!citations || citations.length === 0) {
    citationList.innerHTML = '<div class="empty-state">No supporting citations returned.</div>';
    return;
  }

  citations.forEach((citation, index) => {
    const item = document.createElement("article");
    item.className = "citation";

    const container = citation.is_metadata ? document.createElement("div") : document.createElement("a");
    container.className = "citation-link";
    if (!citation.is_metadata) {
      container.href = `/api/pdf/${encodeURIComponent(citation.source_file)}#page=${citation.page}`;
      container.target = "_blank";
      container.rel = "noopener";
      container.title = `Open ${citation.source_file} to page ${citation.page}`;
    }

    const number = document.createElement("div");
    number.className = "citation-number";
    number.textContent = index + 1;

    const title = document.createElement("div");
    title.className = "citation-title";
    const location = citation.is_metadata ? "metadata" : `page ${citation.page}`;
    title.innerHTML = `<span>${citation.state} - ${location} - ${formatEvidenceType(
      citation.evidence_type || "pdf_text"
    )}</span><span>${citation.source_file}</span>`;

    const snippet = document.createElement("p");
    appendHighlightedText(snippet, citation.snippet || "", highlightTerms);

    container.append(number, title, snippet);
    item.append(container);
    citationList.appendChild(item);
  });
}

async function ask(question) {
  let selectedStates = Array.from(state.selectedStates);
  let requestQuestion = question;
  const pendingClarification = state.pendingClarification;
  if (pendingClarification && isAffirmativeClarificationReply(question)) {
    requestQuestion = pendingClarification.originalQuestion;
    const suggestedStates = pendingClarification.suggestedStates || [];
    if (suggestedStates.length > 0) {
      // Suggested clarification states apply only to the question being
      // confirmed. Do not persist them as UI filters, because that would
      // silently narrow unrelated follow-up questions.
      selectedStates = suggestedStates;
    }
    state.pendingClarification = null;
  } else if (pendingClarification) {
    // A substantive follow-up replaces the pending confirmation. State names
    // typed in the new question will be resolved normally by the backend.
    state.pendingClarification = null;
  }
  state.highlightTerms = highlightTermsForQuestion(requestQuestion);
  const userMessage = addMessage("user", question);
  userMessage.classList.add("waiting-for-response");
  input.value = "";
  const submit = form.querySelector("button");
  const originalSubmitText = submit.textContent;
  submit.disabled = true;
  submit.textContent = originalSubmitText;
  form.classList.add("busy");
  setThinking(true);
  const thinkingMessage = showPendingAssistantMessage();
  await waitForPaint();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: requestQuestion, states: selectedStates }),
    });
    if (!response.ok) {
      throw new Error(await response.text());
    }
    const payload = await response.json();
    if (payload.answer_mode === "clarification_required" && payload.clarification) {
      state.pendingClarification = {
        originalQuestion:
          payload.clarification.original_question || requestQuestion,
        expectedCount: payload.clarification.expected_count || null,
        suggestedStates: payload.clarification.suggested_states || [],
      };
    } else {
      state.pendingClarification = null;
    }
    renderCitations(payload.citations || [], state.highlightTerms);
    finishPendingAssistantMessage(thinkingMessage, payload.answer || "not found", payload.citations || [], state.highlightTerms);
    addReportExportAction(thinkingMessage, {
      question: requestQuestion,
      answer: payload.answer || "",
      citations: payload.citations || [],
      answerMode: payload.answer_mode || "",
    });
    userMessage.classList.remove("waiting-for-response");
  } catch (error) {
    finishPendingAssistantMessage(thinkingMessage, `Request failed: ${error.message}`);
    userMessage.classList.remove("waiting-for-response");
  } finally {
    submit.disabled = false;
    submit.textContent = originalSubmitText;
    form.classList.remove("busy");
    setThinking(false);
    input.focus();
  }
}

function isAffirmativeClarificationReply(text = "") {
  return /^(?:yes|yes please|correct|that(?:'s| is) correct|use those|use those four|those four|confirm|confirmed|ok|okay)[.!]?$/i.test(
    text.trim()
  );
}

function addReportExportAction(article, report) {
  if (
    !report.answer ||
    report.answer.trim() === "not found" ||
    report.answerMode === "clarification_required"
  ) {
    return;
  }
  const body = article.querySelector(".message-body");
  if (!body) {
    return;
  }
  const actions = document.createElement("div");
  actions.className = "message-actions";

  const button = document.createElement("button");
  button.type = "button";
  button.className = "ghost-button export-report-button";
  button.textContent = isReportAnswer(report.answer) ? "Export Word Report" : "Export Word";
  button.addEventListener("click", () => exportReport(report, button));

  actions.appendChild(button);
  body.appendChild(actions);
}

function isReportAnswer(answer = "") {
  return (
    answer.includes("APPLETREE Annual Performance Report Findings") &&
    answer.includes("## Summary of Activities by Category") &&
    answer.includes("## Table: Extracted Values Only")
  );
}

async function exportReport(report, button) {
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = "Exporting...";
  try {
    const response = await fetch("/api/export-report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: report.question,
        answer: report.answer,
        citations: report.citations,
      }),
    });
    if (!response.ok) {
      throw new Error(await response.text());
    }
    const blob = await response.blob();
    const disposition = response.headers.get("Content-Disposition") || "";
    const filename = filenameFromContentDisposition(disposition) || "appletree_apr_report.docx";
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    button.textContent = "Downloaded";
    setTimeout(() => {
      button.textContent = originalText;
      button.disabled = false;
    }, 1200);
  } catch (error) {
    button.textContent = "Export failed";
    setTimeout(() => {
      button.textContent = originalText;
      button.disabled = false;
    }, 2000);
  }
}

function filenameFromContentDisposition(disposition) {
  const match = disposition.match(/filename="?([^";]+)"?/i);
  return match ? match[1] : "";
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (question) {
    ask(question);
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll(".prompt").forEach((button) => {
  button.addEventListener("click", () => {
    let prompt = button.dataset.prompt || "";
    const selected = Array.from(state.selectedStates);
    if (selected.length) {
      prompt = prompt.replace("the selected state", selected.join(", "));
    }
    input.value = prompt;
    input.focus();
  });
});

clearButton.addEventListener("click", () => {
  state.pendingClarification = null;
  messages.innerHTML = "";
  citationList.innerHTML = '<div class="empty-state">Citations will appear after a search.</div>';
  addMessage(
    "assistant",
    "Ask a question about APPLETREE APR activities. Include a state abbreviation when you want the answer scoped to one APR."
  );
});

if (uploadForm && pdfUpload && uploadButton) {
  pdfUpload.addEventListener("change", () => {
    if (!uploadStatus) {
      return;
    }
    const count = pdfUpload.files ? pdfUpload.files.length : 0;
    uploadStatus.textContent = count ? `${count} selected` : "";
  });

  uploadForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const files = Array.from(pdfUpload.files || []);
    if (!files.length) {
      if (uploadStatus) {
        uploadStatus.textContent = "Choose PDFs first";
      }
      return;
    }

    const formData = new FormData();
    files.forEach((file) => formData.append("pdfs", file));
    uploadButton.disabled = true;
    if (uploadStatus) {
      uploadStatus.textContent = "Uploading...";
    }

    try {
      const response = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        throw new Error(await response.text());
      }
      const payload = await response.json();
      const uploaded = payload.uploaded || [];
      const skipped = payload.skipped || [];
      pdfUpload.value = "";
      if (uploadStatus) {
        uploadStatus.textContent = uploaded.length ? `${uploaded.length} uploaded` : "No PDFs uploaded";
      }
      await loadStatus();
      const skippedNote = skipped.length ? ` ${skipped.length} skipped.` : "";
      addMessage(
        "assistant",
        `Uploaded ${uploaded.length} PDF${uploaded.length === 1 ? "" : "s"} and rebuilt the knowledge index.${skippedNote}`
      );
    } catch (error) {
      if (uploadStatus) {
        uploadStatus.textContent = "Upload failed";
      }
      addMessage("assistant", `Upload failed: ${error.message}`);
    } finally {
      uploadButton.disabled = false;
    }
  });
}

loadStatus().catch((error) => {
  statusText.textContent = `Could not load index status: ${error.message}`;
});

citationList.addEventListener("click", (event) => {
  const card = event.target.closest(".citation");
  if (!card) {
    return;
  }
  const spans = card.querySelectorAll(".citation-title span");
  if (spans.length < 2) {
    return;
  }
  const pageMatch = spans[0].textContent.match(/page\s+(\d+)/i);
  const sourceFile = spans[1].textContent.trim();
  if (!pageMatch || !sourceFile) {
    return;
  }
  const url = `/api/pdf/${encodeURIComponent(sourceFile)}#page=${pageMatch[1]}`;
  window.open(url, "_blank", "noopener");
});
