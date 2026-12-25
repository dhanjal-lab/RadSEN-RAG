// RadSEN-RAG Portal Master Logic v9.1 - Final Dataset & Button UI
const API_BASE = `http://${window.location.hostname || 'localhost'}:8000`;
const AUTH_HEADERS = { 'Authorization': 'Bearer test-token', 'Content-Type': 'application/json' };
const AUTH_HEADERS_GET = { 'Authorization': 'Bearer test-token' };

// 1. GLOBAL EXPORTS
window.setQuery = (text) => {
    const input = document.getElementById('user-query');
    const form = document.getElementById('rag-form');
    if (input && form) {
        input.value = text;
        form.dispatchEvent(new Event('submit'));
    }
};

window.openDatasetTab = (e, id) => {
    // Hide all contents
    document.querySelectorAll(".dataset-tab-content").forEach(c => {
        c.style.display = "none";
        c.classList.remove("active");
    });
    // Deactivate all links
    document.querySelectorAll(".tab-link").forEach(l => l.classList.remove("active"));
    
    // Show target
    const target = document.getElementById(id);
    if(target) {
        target.style.display = "block";
        target.classList.add("active");
    }
    // Highlight button
    if (e && e.currentTarget) e.currentTarget.classList.add("active");
};

// 2. MAIN LOGIC
document.addEventListener('DOMContentLoaded', () => {
    
    // CHAT HISTORY
    const historyList = document.getElementById('history-list');
    const refreshHistory = () => {
        if (!historyList) return;
        let history = JSON.parse(localStorage.getItem('radsen_rag_chat_history') || '[]');
        historyList.innerHTML = '';
        history.forEach(q => {
            const a = document.createElement('a');
            a.href = "#";
            a.className = "history-item";
            a.addEventListener('click', (e) => { e.preventDefault(); setQuery(q); });
            a.innerHTML = `<i class="fa-regular fa-message" style="margin-right:8px; opacity:0.6;"></i> ${DOMPurify.sanitize(q)}`;
            historyList.appendChild(a);
        });
    };

    const saveToHistory = (query) => {
        let history = JSON.parse(localStorage.getItem('radsen_rag_chat_history') || '[]');
        if (!history.includes(query)) {
            history.unshift(query);
            localStorage.setItem('radsen_rag_chat_history', JSON.stringify(history.slice(0, 15)));
            refreshHistory();
        }
    };
    refreshHistory();

    // ASSISTANT (Chat logic remains robust)
    const chatForm = document.getElementById('rag-form');
    if (chatForm) {
        chatForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const input = document.getElementById('user-query');
            const query = input.value.trim();
            if (!query) return;
            saveToHistory(query);
            
            const chatWindow = document.getElementById('chat-window');
            const userDiv = document.createElement('div');
            userDiv.className = 'message user-message';
            // Safe assignment using DOMPurify
            userDiv.innerHTML = `<div class="message-content">${DOMPurify.sanitize(query)}</div>`;
            chatWindow.appendChild(userDiv);
            input.value = '';
            chatWindow.scrollTop = chatWindow.scrollHeight;

            const botDiv = document.createElement('div');
            botDiv.className = 'message bot-message';
            botDiv.innerHTML = `<div class="avatar bot-avatar"><i class="fa-solid fa-robot"></i></div><div class="message-content"><em>Analyzing...</em></div>`;
            chatWindow.appendChild(botDiv);
            const content = botDiv.querySelector('.message-content');

            try {
                const response = await fetch(`${API_BASE}/api/ask/stream`, {
                    method: 'POST',
                    headers: AUTH_HEADERS,
                    body: JSON.stringify({ query: query })
                });
                
                if (!response.ok) {
                    let errMsg = "An error occurred";
                    try {
                        const errData = await response.json();
                        if (errData.detail) errMsg = errData.detail;
                    } catch(e) {}
                    content.innerHTML = `<span style='color:red;'>Error ${response.status}: ${DOMPurify.sanitize(errMsg)}</span>`;
                    const sa = document.getElementById('status-area');
                    if(sa) sa.classList.add('hidden');
                    return;
                }
                
                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let fullText = '', streamBuffer = '', sources = [];

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    streamBuffer += decoder.decode(value, { stream: true });
                    let lines = streamBuffer.split('\n');
                    streamBuffer = lines.pop();
                    for (let line of lines) {
                        if (!line.trim()) continue;
                        try {
                            const msg = JSON.parse(line);
                            if (msg.type === "status") {
                                const st = document.getElementById('status-text');
                                if(st) st.innerText = DOMPurify.sanitize(msg.content.replace(/_/g, ' '));
                                const sa = document.getElementById('status-area');
                                if(sa) sa.classList.remove('hidden');
                            } else if (msg.type === "error") {
                                content.innerHTML = `<span style='color:red;'>${DOMPurify.sanitize(msg.content)}</span>`;
                                // Explicitly close the status indicator when we error out
                                const sa = document.getElementById('status-area');
                                if(sa) sa.classList.add('hidden');
                                break;
                            } else if (msg.type === "metadata") {
                                // Accept metadata exactly once to prevent client-side overwrite bugs
                                if (sources.length === 0) {
                                    sources = msg.sources;
                                }
                            } else if (msg.type === "text") {
                                fullText += msg.content;
                            }
                        } catch (e) {
                            // If a chunk gets split (incomplete JSON), just append it for now (handled implicitly by our streamBuffer)
                        }
                    }
                    // Render the accumulated fullText
                    if (fullText.length > 0) {
                        if (window.marked && window.DOMPurify) {
                            let parsedHtml = marked.parse(fullText.replace(/\[Source (\d+)\]/g, '<span class="citation-link">Source $1</span>'));
                            content.innerHTML = DOMPurify.sanitize(parsedHtml);
                        } else {
                            content.innerText = fullText;
                        }
                        chatWindow.scrollTop = chatWindow.scrollHeight;
                    }
                }
                const sa = document.getElementById('status-area');
                if(sa) sa.classList.add('hidden');
                if (sources.length > 0) {
                    const srcBox = document.createElement('div');
                    srcBox.className = 'biblio-box';
                    srcBox.style.marginTop = "1.5rem"; srcBox.style.padding = "1rem";
                    srcBox.style.background = "#f8fafc"; srcBox.style.borderRadius = "8px"; srcBox.style.border = "1px solid var(--border)";
                    srcBox.innerHTML = "<div style='font-size:0.75rem; font-weight:800; color:var(--primary); margin-bottom:0.8rem; text-transform:uppercase;'>Verified Evidence (Bibliography)</div>";
                    sources.forEach((s, idx) => {
                        const chip = document.createElement('div'); chip.style.marginBottom = "8px";
                        const span = document.createElement('span');
                        span.className = "sample-chip";
                        span.style.fontWeight = "800"; span.style.cursor = "pointer"; span.style.fontSize = "0.8rem";
                        span.textContent = `Source ${idx+1} (PMID: ${s.pmid})`;
                        span.dataset.pmid = s.pmid;
                        span.dataset.text = s.text;
                        span.addEventListener('click', e => alert(`PMID ${e.currentTarget.dataset.pmid} Evidence:\n\n${e.currentTarget.dataset.text}`));
                        chip.appendChild(span);
                        srcBox.appendChild(chip);
                    });
                    content.appendChild(srcBox);
                }
            } catch (err) { content.innerText = "Connection lost."; }
        });
    }

    // DATASETS
    const datasetsGridContainer = document.getElementById('dataset-tabs-content');
    if (datasetsGridContainer) {
        fetch(`${API_BASE}/api/assets`, { headers: AUTH_HEADERS_GET })
            .then(res => res.json())
            .then(data => {
                const grids = {
                    all: document.querySelector('#all-list .card-grid'),
                    fewshot: document.querySelector('#fewshot-list .card-grid'),
                    zeroshot: document.querySelector('#zeroshot-list .card-grid'),
                    baseline: document.querySelector('#baseline-list .card-grid'),
                    goldens: document.querySelector('#goldens-list .card-grid')
                };

                Object.values(grids).forEach(g => { if(g) g.innerHTML = ''; });

                const createCard = (name, label, icon) => {
                    const displayName = name.replace('.csv', '').replace('.json', '').replace(/_/g, ' ');
                    const safeName = encodeURIComponent(name);
                    
                    const card = document.createElement('div');
                    card.className = "dataset-card";
                    
                    const innerDiv = document.createElement('div');
                    
                    const iconDiv = document.createElement('div');
                    iconDiv.className = "dataset-icon";
                    iconDiv.innerHTML = `<i class="fa-solid ${icon}"></i>`;
                    innerDiv.appendChild(iconDiv);
                    
                    const titleDiv = document.createElement('div');
                    titleDiv.className = "dataset-title";
                    titleDiv.title = displayName;
                    titleDiv.textContent = displayName;
                    innerDiv.appendChild(titleDiv);
                    
                    const metaDiv = document.createElement('div');
                    metaDiv.className = "dataset-meta";
                    metaDiv.textContent = label;
                    innerDiv.appendChild(metaDiv);
                    
                    card.appendChild(innerDiv);
                    
                    const btn = document.createElement('button');
                    btn.className = "primary-btn";
                    btn.style.marginTop = "1.5rem";
                    btn.style.width = "100%";
                    btn.style.display = "block";
                    btn.innerHTML = `Open Analysis <i class="fa-solid fa-chart-simple" style="margin-left:8px; font-size:0.8rem; opacity:0.8;"></i>`;
                    btn.addEventListener('click', () => window.location.href = `visualize.html?file=${safeName}`);
                    
                    card.appendChild(btn);
                    return card;
                };

                if (data.categorized_sheets) {
                    const cats = data.categorized_sheets;
                    if (cats.fewshot) cats.fewshot.forEach(s => {
                        if(grids.fewshot) grids.fewshot.appendChild(createCard(s.name, "Few-Shot Strategy", "fa-file-csv"));
                        if(grids.all) grids.all.appendChild(createCard(s.name, "Few-Shot Strategy", "fa-file-csv"));
                    });
                    if (cats.zeroshot) cats.zeroshot.forEach(s => {
                        if(grids.zeroshot) grids.zeroshot.appendChild(createCard(s.name, "Zero-Shot Strategy", "fa-file-csv"));
                        if(grids.all) grids.all.appendChild(createCard(s.name, "Zero-Shot Strategy", "fa-file-csv"));
                    });
                    if (cats.baselines) cats.baselines.forEach(s => {
                        if(grids.baseline) grids.baseline.appendChild(createCard(s.name, "Baseline Model", "fa-file-csv"));
                        if(grids.all) grids.all.appendChild(createCard(s.name, "Baseline Model", "fa-file-csv"));
                    });
                    if (cats.goldens) cats.goldens.forEach(g => {
                        if(grids.goldens) grids.goldens.appendChild(createCard(g.name, "Verified Expert Set", "fa-star"));
                        if(grids.all) grids.all.appendChild(createCard(g.name, "Verified Expert Set", "fa-star"));
                    });
                }
            });
    }
});