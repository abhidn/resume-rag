const API = "";

const messagesEl = document.getElementById("messages");
const chatForm = document.getElementById("chatForm");
const promptInput = document.getElementById("promptInput");
const sendBtn = document.getElementById("sendBtn");
const fileInput = document.getElementById("fileInput");
const uploadStatus = document.getElementById("uploadStatus");
const sourceList = document.getElementById("sourceList");
const resetBtn = document.getElementById("resetBtn");
const llmStatus = document.getElementById("llmStatus");

// Conversation history sent to the LLM for context.
const history = [];

// ---------- Health / status ----------
async function refreshHealth() {
  try {
    const res = await fetch(`${API}/api/health`);
    const data = await res.json();

    const parts = [];
    parts.push(
      data.llm_available ? `LLM ${data.llm_model}` : `pull ${data.llm_model}`
    );
    parts.push(
      data.embedding_available
        ? `emb ${data.embedding_model}`
        : `pull ${data.embedding_model}`
    );
    const ready = data.llm_available && data.embedding_available;
    llmStatus.textContent = (ready ? "online · " : "setup · ") + parts.join(" · ");
    llmStatus.className = "pill " + (ready ? "online" : "offline");

    renderSources(data.indexed_resumes || []);
  } catch {
    llmStatus.textContent = "Backend offline";
    llmStatus.className = "pill offline";
  }
}

function renderSources(sources) {
  sourceList.innerHTML = "";
  sources.forEach((s) => {
    const li = document.createElement("li");
    li.textContent = s;
    li.title = s;
    sourceList.appendChild(li);
  });
}

// ---------- Upload ----------
fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0];
  if (!file) return;

  uploadStatus.textContent = `Uploading & indexing ${file.name}…`;
  uploadStatus.className = "upload-status loading";

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch(`${API}/api/upload`, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    uploadStatus.textContent = `Indexed ${data.chunks_indexed} chunks from ${data.filename}`;
    uploadStatus.className = "upload-status ok";
    refreshHealth();
  } catch (err) {
    uploadStatus.textContent = err.message;
    uploadStatus.className = "upload-status err";
  } finally {
    fileInput.value = "";
  }
});

// ---------- Reset ----------
resetBtn.addEventListener("click", async () => {
  if (!confirm("Remove all indexed resumes?")) return;
  await fetch(`${API}/api/reset`, { method: "DELETE" });
  history.length = 0;
  refreshHealth();
});

// ---------- Chat ----------
function addMessage(role, content) {
  const empty = messagesEl.querySelector(".empty-state");
  if (empty) empty.remove();

  const msg = document.createElement("div");
  msg.className = `msg ${role}`;
  msg.innerHTML = `
    <div class="avatar">${role === "user" ? "You" : "AI"}</div>
    <div class="body"><div class="content"></div></div>`;
  msg.querySelector(".content").textContent = content;
  messagesEl.appendChild(msg);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return msg;
}

function addTyping() {
  const empty = messagesEl.querySelector(".empty-state");
  if (empty) empty.remove();

  const msg = document.createElement("div");
  msg.className = "msg bot";
  msg.innerHTML = `
    <div class="avatar">AI</div>
    <div class="body"><div class="content typing">
      <span></span><span></span><span></span>
    </div></div>`;
  messagesEl.appendChild(msg);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return msg;
}

function renderSourcesBox(msgEl, sources) {
  if (!sources || !sources.length) return;
  const box = document.createElement("details");
  box.className = "sources-box";
  const items = sources
    .map(
      (s) =>
        `<div class="source-chunk"><b>${s.source}</b> — ${escapeHtml(s.snippet)}…</div>`
    )
    .join("");
  box.innerHTML = `<summary>${sources.length} sources</summary>${items}`;
  msgEl.querySelector(".body").appendChild(box);
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = promptInput.value.trim();
  if (!text) return;

  addMessage("user", text);
  promptInput.value = "";
  promptInput.style.height = "auto";
  sendBtn.disabled = true;

  const typing = addTyping();

  try {
    const res = await fetch(`${API}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history }),
    });
    const data = await res.json();
    typing.remove();

    if (!res.ok) {
      addMessage("bot", `⚠️ ${data.detail || "Something went wrong."}`);
      return;
    }

    const botMsg = addMessage("bot", data.answer);
    renderSourcesBox(botMsg, data.sources);

    history.push({ role: "user", content: text });
    history.push({ role: "assistant", content: data.answer });
    // Keep the context window small.
    while (history.length > 8) history.shift();
  } catch (err) {
    typing.remove();
    addMessage("bot", `⚠️ ${err.message}`);
  } finally {
    sendBtn.disabled = false;
    promptInput.focus();
  }
});

// Auto-grow textarea + Enter to send (Shift+Enter for newline).
promptInput.addEventListener("input", () => {
  promptInput.style.height = "auto";
  promptInput.style.height = promptInput.scrollHeight + "px";
});
promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

refreshHealth();
setInterval(refreshHealth, 15000);
