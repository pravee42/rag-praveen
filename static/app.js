const API_BASE = "http://127.0.0.1:8000/api";

// --- State Check ---
document.addEventListener('DOMContentLoaded', () => {
    fetchChunks();
    window.messageContexts = {}; // Store contexts by message ID


    // Auto-resize textarea
    const tx = document.getElementById('userInput');
    tx.setAttribute('style', 'height:' + (tx.scrollHeight) + 'px;overflow-y:hidden;');
    tx.addEventListener("input", OnInput, false);

    function OnInput() {
        this.style.height = 'auto';
        this.style.height = (this.scrollHeight) + 'px';
    }

    // Enter key to send
    tx.addEventListener("keydown", function (e) {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
});

// --- Actions ---

async function uploadFile() {
    const fileInput = document.getElementById('fileDesc');
    const file = fileInput.files[0];
    const statusEl = document.getElementById('uploadStatus');
    const btn = document.getElementById('uploadBtn');

    if (!file) {
        statusEl.textContent = "Please select a file!";
        statusEl.className = "text-xs text-center mt-1 h-4 text-red-400";
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
        statusEl.textContent = "Uploading & Processing...";
        statusEl.className = "text-xs text-center mt-1 h-4 text-blue-400";
        btn.disabled = true;

        const res = await fetch(`${API_BASE}/upload`, {
            method: 'POST',
            body: formData
        });

        if (!res.ok) throw new Error("Upload failed");

        const data = await res.json();
        statusEl.textContent = `Success! Added ${data.chunks_added} chunks.`;
        statusEl.className = "text-xs text-center mt-1 h-4 text-green-400";
        fileInput.value = ""; // clear input
        fetchChunks();
    } catch (err) {
        statusEl.textContent = "Error uploading file.";
        statusEl.className = "text-xs text-center mt-1 h-4 text-red-400";
        console.error(err);
    } finally {
        btn.disabled = false;
        setTimeout(() => statusEl.textContent = "", 3000);
    }
}

async function crawlUrl() {
    const urlInput = document.getElementById('urlInput');
    const url = urlInput.value.trim();
    const statusEl = document.getElementById('crawlStatus');
    const btn = document.getElementById('crawlBtn');

    if (!url) return;

    try {
        statusEl.textContent = "Crawling...";
        statusEl.className = "text-xs text-center mt-1 h-4 text-blue-400";
        btn.disabled = true;

        const res = await fetch(`${API_BASE}/crawl`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url: url })
        });

        if (!res.ok) throw new Error("Crawl failed");

        const data = await res.json();
        statusEl.textContent = `Success! Added ${data.chunks_added} chunks.`;
        statusEl.className = "text-xs text-center mt-1 h-4 text-green-400";
        urlInput.value = "";
        fetchChunks();
    } catch (err) {
        statusEl.textContent = "Error crawling URL.";
        statusEl.className = "text-xs text-center mt-1 h-4 text-red-400";
        console.error(err);
    } finally {
        btn.disabled = false;
        setTimeout(() => statusEl.textContent = "", 3000);
    }
}

async function sendMessage() {
    const inputEl = document.getElementById('userInput');
    const message = inputEl.value.trim();
    if (!message) return;

    // UI Updates
    inputEl.value = "";
    inputEl.style.height = "auto";
    appendMessage("user", message);
    showTypingIndicator();

    try {
        const res = await fetch(`${API_BASE}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: message })
        });

        if (!res.ok) throw new Error("Chat failed");

        const data = await res.json();
        removeTypingIndicator();

        // Store context for this message
        const msgId = Date.now();
        window.messageContexts[msgId] = data.context || [];

        appendMessage("assistant", data.answer, data.sources, msgId);

    } catch (err) {
        removeTypingIndicator();
        appendMessage("assistant", "Sorry, I encountered an error processing your request.");
        console.error(err);
    }
}

async function resetKB() {
    if (!confirm("Are you sure you want to clear the entire knowledge base?")) return;
    try {
        await fetch(`${API_BASE}/reset`, { method: 'DELETE' });
        fetchChunks();
        // Optionally clear chat
    } catch (e) {
        console.error(e);
    }
}

// --- UI Helpers ---

function appendMessage(role, text, sources = [], msgId = null) {
    const history = document.getElementById('chatHistory');
    const isUser = role === "user";

    // Markdown parsing for assistant
    const contentHtml = isUser ? text : marked.parse(text);

    let sourcesHtml = "";
    if (sources && sources.length > 0) {
        sourcesHtml = `<div class="mt-3 pt-3 border-t border-gray-100">
            <p class="text-xs font-semibold text-gray-500 mb-2">Sources:</p>
            <div class="flex flex-wrap gap-2">
                ${sources.map(s => {
            const icon = s.type === "url" || s.type === "web_search" ? '<i class="fa-solid fa-link"></i>' : '<i class="fa-solid fa-file-lines"></i>';
            const link = s.type === "web_search" ? s.source : "#";
            const clickAction = s.type === "web_search" ? "" : `onclick="openSourceModal('${s.name}', ${msgId}); return false;"`;
            // Truncate source name if too long
            const disp = s.name.length > 30 ? s.name.substring(0, 27) + "..." : s.name;
            return `<a href="${link}" ${s.type === "web_search" ? 'target="_blank"' : ''} ${clickAction} class="text-xs flex items-center gap-1 bg-gray-100 hover:bg-gray-200 text-gray-600 px-2 py-1 rounded transition cursor-pointer">
                        ${icon} ${disp}
                    </a>`;
        }).join('')}
            </div>
        </div>`;
    }

    const html = `
        <div class="flex items-start gap-4 ${isUser ? 'flex-row-reverse' : ''} animate-fade-in-up">
            <div class="w-8 h-8 rounded-full ${isUser ? 'bg-gray-700' : 'bg-indigo-600'} flex items-center justify-center flex-shrink-0">
                <i class="fa-solid ${isUser ? 'fa-user' : 'fa-robot'} text-white text-xs"></i>
            </div>
            <div class="${isUser ? 'bg-gray-800 text-white' : 'bg-white shadow-sm border border-gray-100'} p-4 rounded-2xl ${isUser ? 'rounded-tr-none' : 'rounded-tl-none'} max-w-3xl">
                <div class="${isUser ? '' : 'markdown-body text-gray-800 text-sm'}">
                    ${contentHtml}
                </div>
                ${sourcesHtml}
            </div>
        </div>
    `;

    // Create a temp container to append
    const tempDiv = document.createElement('div');
    tempDiv.innerHTML = html;
    history.appendChild(tempDiv.firstElementChild);

    // Scroll to bottom
    const mainArea = history; // The scrollable container
    mainArea.scrollTop = mainArea.scrollHeight;
}

function showTypingIndicator() {
    const history = document.getElementById('chatHistory');
    const html = `
        <div id="typingIndicator" class="flex items-start gap-4">
            <div class="w-8 h-8 rounded-full bg-indigo-600 flex items-center justify-center flex-shrink-0">
                <i class="fa-solid fa-robot text-white text-xs"></i>
            </div>
            <div class="bg-white p-4 rounded-2xl rounded-tl-none shadow-sm border border-gray-100">
                <div class="flex gap-1">
                    <div class="w-2 h-2 bg-indigo-400 rounded-full animate-bounce"></div>
                    <div class="w-2 h-2 bg-indigo-400 rounded-full animate-bounce delay-100"></div>
                    <div class="w-2 h-2 bg-indigo-400 rounded-full animate-bounce delay-200"></div>
                </div>
            </div>
        </div>
    `;
    const tempDiv = document.createElement('div');
    tempDiv.innerHTML = html;
    history.appendChild(tempDiv.firstElementChild);
    history.scrollTop = history.scrollHeight;
}

function removeTypingIndicator() {
    const el = document.getElementById('typingIndicator');
    if (el) el.remove();
}

async function fetchChunks() {
    try {
        const res = await fetch(`${API_BASE}/chunks`);
        const chunks = await res.json();
        const list = document.getElementById('chunksList');

        if (chunks.length === 0) {
            list.innerHTML = '<p class="text-xs text-slate-500 text-center italic">No documents indexed yet.</p>';
            return;
        }

        // Group by source
        const sources = {};
        chunks.forEach(c => {
            if (!sources[c.source]) sources[c.source] = 0;
            sources[c.source]++;
        });

        list.innerHTML = Object.keys(sources).map(src => `
            <div class="bg-slate-700/50 p-2 rounded border border-slate-600 flex justify-between items-center group cursor-pointer hover:bg-slate-700 transition" onclick="viewChunksForSource('${src}')">
                <div class="flex items-center gap-2 overflow-hidden">
                    <i class="fa-regular fa-file-lines text-indigo-400 text-xs"></i>
                    <span class="text-xs text-slate-300 truncate w-32" title="${src}">${src}</span>
                </div>
                <span class="text-[10px] bg-slate-600 text-slate-300 px-1.5 py-0.5 rounded-full">${sources[src]} chunks</span>
            </div>
        `).join('');

        window.allChunks = chunks; // Store for modal filtering
    } catch (e) {
        console.error("Error fetching chunks:", e);
    }
}

// Modal Logic
window.viewChunksForSource = function (sourceName, highlightTexts = []) {
    const modal = document.getElementById('chunkModal');
    const content = document.getElementById('chunkModalContent');
    modal.classList.remove('hidden');
    modal.classList.add('flex');

    const relevantChunks = window.allChunks.filter(c => c.source === sourceName);

    content.innerHTML = relevantChunks.map((c, i) => {
        const isHighlighted = highlightTexts.includes(c.text);
        const styleClass = isHighlighted ? "border-indigo-500 bg-indigo-50 ring-2 ring-indigo-200" : "border-gray-200 bg-white";
        return `
        <div id="chunk-${i}" class="${styleClass} p-3 rounded border shadow-sm text-xs text-gray-700 h-48 overflow-y-auto transition-all duration-500">
            <div class="font-bold text-indigo-600 mb-1 flex justify-between">
                <span>Chunk #${i + 1}</span>
                ${isHighlighted ? '<span class="text-xs bg-indigo-600 text-white px-1.5 rounded">Used</span>' : ''}
            </div>
            ${c.text}
        </div>
    `}).join('');

    // Scroll to first highlighted
    if (highlightTexts.length > 0) {
        setTimeout(() => {
            const first = content.querySelector('.bg-indigo-50');
            if (first) first.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }, 100);
    }
}

window.openSourceModal = function (sourceName, msgId) {
    const context = window.messageContexts[msgId] || [];
    // Filter context to get chunks only for this source
    const highlightTexts = context
        .filter(c => c.source === sourceName)
        .map(c => c.text);

    window.viewChunksForSource(sourceName, highlightTexts);
}

window.closeModal = function () {
    const modal = document.getElementById('chunkModal');
    modal.classList.add('hidden');
    modal.classList.remove('flex');
}
