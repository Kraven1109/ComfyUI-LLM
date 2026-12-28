import { app } from "/scripts/app.js";

// Multi-pass block-protected markdown parser
// Aligned with llm_proxy/engine/think_filter.py and patterns.py patterns.
function renderMarkdown(md) {
    if (!md) return "";

    // ----------------------------------------------------------------
    // Pass 0: Normalize line endings
    // ----------------------------------------------------------------
    let s = md.replace(/\r\n/g, "\n").replace(/\r/g, "\n");

    // ----------------------------------------------------------------
    // Pass 1: Collapsible Thinking Accordion
    // Catches: <think>, <thinking>, <thought>, <|channel>thought...<channel|>
    // (open/unclosed blocks are also collapsed)
    // ----------------------------------------------------------------
    const _thinkClosedRe = /(?:<think(?:ing)?>|<thought>|<\|channel>thought)([\s\S]*?)(?:<\/think(?:ing)?>|<\/thought>|<channel\|>)/gi;
    const _thinkOpenRe   = /(?:<think(?:ing)?>|<thought>|<\|channel>thought)([\s\S]*)$/i;

    function _wrapThinkAccordion(innerText) {
        const escaped = innerText.trim()
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/\n/g, "<br/>");
        return (
            `<details class="llm-think-accordion">` +
            `<summary class="llm-think-summary">🧠 Reasoning / Thinking Trace <span class="llm-think-hint">(click to expand)</span></summary>` +
            `<div class="llm-think-body">${escaped}</div>` +
            `</details>`
        );
    }

    s = s.replace(_thinkClosedRe, (_, inner) => _wrapThinkAccordion(inner));
    // Unclosed: grab to end of string, replace with accordion + clear tail
    s = s.replace(_thinkOpenRe, (_, inner) => _wrapThinkAccordion(inner));

    // ----------------------------------------------------------------
    // Pass 2–3: Store code blocks and tables in protected placeholders
    // to prevent <br/> injection inside <pre> or <table> elements.
    // ----------------------------------------------------------------
    const _blocks = [];

    function _storeBlock(html) {
        const idx = _blocks.length;
        _blocks.push(html);
        return `\x00LLMBLOCK${idx}\x00`;
    }

    // Protect fenced code blocks (```lang\n...\n```)
    s = s.replace(/```([a-zA-Z0-9_\-+]*)\n([\s\S]*?)```/g, (_, lang, code) => {
        const escaped = code.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
        const header = lang
            ? `<div class="llm-code-header"><span class="llm-code-lang">${lang}</span></div>`
            : "";
        return _storeBlock(
            `<pre class="llm-code-block">${header}<code class="language-${lang || "text"}">${escaped}</code></pre>`
        );
    });

    // Protect GFM tables
    s = s.replace(/((?:^\s*\|[^\n]+\|\s*(?:\n|$))+)/gm, (tableBlock) => {
        const rows = tableBlock.trim().split("\n").filter(l => l.trim().startsWith("|"));
        if (rows.length < 2) return tableBlock;

        const isSep = (l) => /^\|(?:\s*:?-+:?\s*\|)+$/.test(l.trim());
        let html = '<div class="llm-table-wrapper"><table class="llm-table">';
        let inBody = false;

        for (let i = 0; i < rows.length; i++) {
            const row = rows[i].trim();
            if (isSep(row)) { inBody = true; continue; }
            const rawCells = row.split("|").slice(1, -1);
            const cells = rawCells.map(c => {
                let v = c.trim().replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
                v = v.replace(/\*\*([^\*\n]+)\*\*/g, "<strong>$1</strong>");
                v = v.replace(/`([^`\n]+)`/g, '<code class="llm-inline-code">$1</code>');
                return v;
            });

            if (i === 0 && rows.length > 1 && isSep(rows[1])) {
                html += `<thead><tr>${cells.map(c => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
            } else {
                if (!inBody) { html += "<tbody>"; inBody = true; }
                html += `<tr>${cells.map(c => `<td>${c}</td>`).join("")}</tr>`;
            }
        }
        if (inBody) html += "</tbody>";
        html += "</table></div>";
        return _storeBlock(html);
    });

    // ----------------------------------------------------------------
    // Pass 4: Safe HTML entity escape for remaining raw text
    // (protects tokens like <Picture 1>, <tag>, <custom> from breaking DOM)
    // Only escape segments NOT inside our protected placeholders.
    // ----------------------------------------------------------------
    const _parts = s.split(/(\x00LLMBLOCK\d+\x00|<details[\s\S]*?<\/details>)/g);
    s = _parts.map((part, idx) => {
        if (part.startsWith("\x00LLMBLOCK") || part.startsWith("<details")) return part;
        // Escape stray angle brackets that are not already &lt;/&gt; entities
        return part
            .replace(/&(?!amp;|lt;|gt;|quot;|#\d+;)/g, "&amp;")
            .replace(/<(?!\/?(?:strong|em|code|pre|br|hr|h[1-6]|ul|ol|li|blockquote|div|details|summary|table|thead|tbody|tr|th|td|a|span)\b)[^>]{0,80}>/g,
                m => m.replace(/</g, "&lt;").replace(/>/g, "&gt;"));
    }).join("");

    // ----------------------------------------------------------------
    // Pass 5: Inline typography (headers, bold, italic, code, blockquotes, lists, spacers)
    // ----------------------------------------------------------------
    // Headers
    s = s.replace(/^### (.*$)/gm, '<h3 class="llm-h3">$1</h3>');
    s = s.replace(/^## (.*$)/gm,  '<h2 class="llm-h2">$1</h2>');
    s = s.replace(/^# (.*$)/gm,   '<h1 class="llm-h1">$1</h1>');

    // Horizontal Rule
    s = s.replace(/^(?:---|\*\*\*|___)\s*$/gm, '<hr class="llm-hr" />');

    // Blockquotes
    s = s.replace(/^&gt;\s*(.*$)/gm, '<blockquote class="llm-quote">$1</blockquote>');

    // Bold & Italic
    s = s.replace(/\*\*([^\*\n]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/__([^_\n]+)__/g,      '<strong>$1</strong>');
    s = s.replace(/\*([^\*\n]+)\*/g,     '<em>$1</em>');
    s = s.replace(/_([^_\n]+)_/g,        '<em>$1</em>');

    // Inline code (after entity escaping, backtick content is safe)
    s = s.replace(/`([^`\n]+)`/g, '<code class="llm-inline-code">$1</code>');

    // Unordered Lists
    s = s.replace(/^\s*[-*+]\s+([^\n]+)/gm, '<li class="llm-li">$1</li>');
    s = s.replace(/((?:<li class="llm-li">.*?<\/li>\s*)+)/gims, '<ul class="llm-ul">$1</ul>');

    // Paragraphs / Line Breaks (only in text portions, not inside blocks)
    s = s.replace(/\n\n+/g, '<div class="llm-spacer"></div>');
    s = s.replace(/\n/g, '<br/>');

    // ----------------------------------------------------------------
    // Pass 6: Restore protected blocks (zero <br/> inside tables/code)
    // ----------------------------------------------------------------
    _blocks.forEach((block, idx) => {
        s = s.replace(`\x00LLMBLOCK${idx}\x00`, block);
    });

    return s;
}

// Injected CSS Stylesheet
const PREVIEW_STYLE_ID = "comfyui-llama-preview-styles";
if (!document.getElementById(PREVIEW_STYLE_ID)) {
    const style = document.createElement("style");
    style.id = PREVIEW_STYLE_ID;
    style.innerHTML = `
        .llm-preview-container {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            color: #d1d5db;
            font-size: 12px;
            line-height: 1.5;
            height: 100%;
            min-height: 0;
            display: flex;
            flex-direction: column;
            box-sizing: border-box;
            background: #111827;
            border-radius: 6px;
            padding: 8px 10px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            width: 100%;
            overflow: hidden;
        }
        .llm-preview-content {
            width: 100%;
            box-sizing: border-box;
        }
        .llm-h1 { font-size: 15px; font-weight: 700; color: #60a5fa; margin: 6px 0 4px; border-bottom: 1px solid rgba(255,255,255,0.1); padding-bottom: 2px; }
        .llm-h2 { font-size: 13.5px; font-weight: 600; color: #93c5fd; margin: 5px 0 3px; }
        .llm-h3 { font-size: 12px; font-weight: 600; color: #bfdbfe; margin: 4px 0 2px; }
        .llm-hr { border: none; border-top: 1px solid rgba(255,255,255,0.12); margin: 8px 0; }
        .llm-quote { border-left: 3px solid #3b82f6; margin: 4px 0; padding-left: 8px; color: #9ca3af; font-style: italic; background: rgba(59,130,246,0.05); }
        .llm-inline-code { font-family: "SFMono-Regular", Consolas, Menlo, monospace; background: rgba(255,255,255,0.1); color: #f472b6; padding: 1px 4px; border-radius: 3px; font-size: 11px; }
        .llm-code-block { background: #030712; border: 1px solid rgba(255,255,255,0.1); border-radius: 4px; padding: 8px; margin: 6px 0; font-family: monospace; font-size: 11px; color: #34d399; white-space: pre-wrap; word-break: break-word; overflow-wrap: break-word; }
        .llm-code-block code { white-space: pre-wrap; word-break: break-word; overflow-wrap: break-word; }
        .llm-ul { margin: 4px 0; padding-left: 18px; }
        .llm-li { margin-bottom: 2px; }
        .llm-spacer { height: 6px; }
        .llm-table-wrapper { width: 100%; overflow-x: auto; margin: 6px 0; border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 4px; }
        .llm-table { width: 100%; border-collapse: collapse; font-size: 11px; text-align: left; }
        .llm-table th { background: rgba(59, 130, 246, 0.15); color: #93c5fd; font-weight: 600; padding: 6px 8px; border-bottom: 1px solid rgba(255, 255, 255, 0.15); }
        .llm-table td { padding: 5px 8px; border-bottom: 1px solid rgba(255, 255, 255, 0.06); color: #e5e7eb; }
        .llm-table tr:last-child td { border-bottom: none; }
        .llm-table tr:nth-child(even) { background: rgba(255, 255, 255, 0.02); }
        .llm-table tr:hover { background: rgba(255, 255, 255, 0.04); }
        .llm-code-header { background: rgba(255,255,255,0.04); border-bottom: 1px solid rgba(255,255,255,0.08); padding: 2px 8px; margin: -8px -8px 6px -8px; border-radius: 4px 4px 0 0; }
        .llm-code-lang { font-size: 9px; font-family: monospace; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; }
        .llm-think-accordion { border: 1px solid rgba(251, 191, 36, 0.2); border-radius: 4px; margin: 4px 0 8px; background: rgba(251, 191, 36, 0.04); }
        .llm-think-summary { font-size: 10.5px; font-weight: 600; color: #fbbf24; padding: 5px 8px; cursor: pointer; user-select: none; list-style: none; display: flex; align-items: center; gap: 4px; }
        .llm-think-summary::-webkit-details-marker { display: none; }
        .llm-think-summary::before { content: "▶"; font-size: 8px; transition: transform 0.18s; }
        details[open] .llm-think-summary::before { transform: rotate(90deg); }
        .llm-think-hint { font-size: 9px; font-weight: 400; color: #92400e; }
        .llm-think-body { padding: 6px 10px 8px; border-top: 1px solid rgba(251, 191, 36, 0.15); font-size: 11px; color: #9ca3af; line-height: 1.5; }
        .llm-raw-textarea {
            width: 100%;
            height: 100%;
            min-height: 0;
            box-sizing: border-box;
            background: transparent;
            color: #e0e0e0;
            border: none;
            outline: none;
            resize: none;
            overflow-y: auto;
            font-family: "SFMono-Regular", Consolas, "Courier New", monospace;
            font-size: 12px;
            line-height: 1.5;
        }
    `;
    document.head.appendChild(style);
}

function updatePreviewContent(node, text = "") {
    const nextText = text || "";
    const refs = node._previewRefs;
    if (node._previewText === nextText && refs && node._previewRenderedText === nextText) {
        return;
    }
    node._previewText = nextText;
    if (!refs) return;
    refs.mdEl.innerHTML = renderMarkdown(nextText);
    if (refs.rawTextarea.value !== nextText) {
        refs.rawTextarea.value = nextText;
    }
    refs.charCount.textContent = `${nextText.length} chars`;
    node._previewRenderedText = nextText;
}

function createPreviewUI(node, text = "") {
    // Hide any legacy/residual text widgets from canvas
    if (node.widgets) {
        for (const w of node.widgets) {
            if (w.name !== "llm_preview") {
                w.hidden = true;
                w.type = "llamaHidden";
                w.computeSize = () => [0, -4];
                if (w.element) { w.element.hidden = true; w.element.style.display = "none"; }
                if (w.inputEl) { w.inputEl.hidden = true; w.inputEl.style.display = "none"; }
            }
        }
    }

    if (node._previewContainer && node._previewRefs) {
        updatePreviewContent(node, text);
        return;
    }

    const container = document.createElement("div");
    container.className = "llm-preview-container";
    node._previewContainer = container;

    const MIN_PREVIEW_WIDTH = 220;
    const MIN_PREVIEW_HEIGHT = 120;

    node.textWidget = node.addDOMWidget("llm_preview", "preview", container, {
        getValue() { return node._previewText || ""; },
        setValue(v) { updatePreviewContent(node, v || ""); },
        getMinHeight() { return MIN_PREVIEW_HEIGHT; },
    });

    // Remove fixed computeSize so LiteGraph uses computeLayoutSize() (growable widget branch),
    // letting the preview container stretch/shrink with the outer node without growing on clicks.
    delete node.textWidget.computeSize;
    node.textWidget.computeLayoutSize = () => ({
        minWidth: MIN_PREVIEW_WIDTH,
        minHeight: MIN_PREVIEW_HEIGHT,
    });

    // Action Header Row (Right-aligned MD/RAW toggle & Clear button)
    const headerRow = document.createElement("div");
    headerRow.style.cssText = `
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 6px;
        margin-bottom: 4px;
        flex-shrink: 0;
        width: 100%;
    `;

    let isMarkdown = true;
    const mdToggle = document.createElement("button");
    mdToggle.textContent = "MD";
    mdToggle.title = "Toggle: Markdown / Raw text (Editable)";
    mdToggle.style.cssText = `
        padding: 2px 8px;
        font-size: 10px;
        cursor: pointer;
        background: rgba(144, 202, 249, 0.18);
        border: 1px solid rgba(144, 202, 249, 0.4);
        border-radius: 3px;
        color: #90caf9;
        font-family: monospace;
        font-weight: bold;
    `;

    const clearBtn = document.createElement("button");
    clearBtn.textContent = "🗑️ Clear";
    clearBtn.title = "Clear preview content";
    clearBtn.style.cssText = `
        padding: 2px 6px;
        font-size: 10px;
        cursor: pointer;
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 3px;
        color: #fca5a5;
        font-weight: 500;
    `;

    headerRow.appendChild(mdToggle);
    headerRow.appendChild(clearBtn);
    container.appendChild(headerRow);

    // Scrollable Content Wrapper
    const textWrapper = document.createElement("div");
    textWrapper.style.cssText = `
        flex: 1 1 0%;
        width: 100%;
        box-sizing: border-box;
        overflow-y: auto;
        overflow-x: hidden;
        min-height: 0;
    `;

    const mdEl = document.createElement("div");
    mdEl.className = "llm-preview-content";
    mdEl.style.cssText = `
        width: 100%;
        box-sizing: border-box;
    `;
    textWrapper.appendChild(mdEl);

    const rawTextarea = document.createElement("textarea");
    rawTextarea.className = "llm-raw-textarea";
    rawTextarea.style.display = "none";
    textWrapper.appendChild(rawTextarea);

    container.appendChild(textWrapper);

    // Footer Row (Char Count + Copy Button)
    const footer = document.createElement("div");
    footer.style.cssText = `
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-top: 4px;
        padding-top: 3px;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        flex-shrink: 0;
        width: 100%;
    `;

    const charCount = document.createElement("span");
    charCount.style.cssText = `
        font-size: 10px;
        color: #78909c;
        font-family: monospace;
    `;
    footer.appendChild(charCount);

    const copyBtn = document.createElement("button");
    copyBtn.textContent = "📋 Copy Raw";
    copyBtn.style.cssText = `
        padding: 3px 9px;
        font-size: 11px;
        cursor: pointer;
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 3px;
        color: #e0e0e0;
        font-weight: 500;
    `;
    copyBtn.onclick = () => {
        navigator.clipboard.writeText(node._previewText || "").then(() => {
            copyBtn.textContent = "✓ Copied Raw Text!";
            setTimeout(() => { copyBtn.textContent = "📋 Copy Raw"; }, 1500);
        });
    };
    footer.appendChild(copyBtn);
    container.appendChild(footer);

    node._previewRefs = { mdEl, rawTextarea, charCount };
    updatePreviewContent(node, text);

    // Interactive Event Listeners
    rawTextarea.addEventListener("input", (e) => {
        const newText = e.target.value;
        node._previewText = newText;
        charCount.textContent = `${newText.length} chars`;
        mdEl.innerHTML = renderMarkdown(newText);
    });

    mdToggle.onclick = () => {
        isMarkdown = !isMarkdown;
        if (isMarkdown) {
            mdEl.style.display = "";
            rawTextarea.style.display = "none";
            mdToggle.textContent = "MD";
            mdToggle.style.background = "rgba(144, 202, 249, 0.18)";
            mdToggle.style.color = "#90caf9";
        } else {
            mdEl.style.display = "none";
            rawTextarea.style.display = "block";
            rawTextarea.value = node._previewText || "";
            mdToggle.textContent = "RAW";
            mdToggle.style.background = "rgba(255,255,255,0.08)";
            mdToggle.style.color = "#b0bec5";
        }
    };

    clearBtn.onclick = () => {
        updatePreviewContent(node, "");
        node.setDirtyCanvas(true, true);
    };

    node.setDirtyCanvas(true, true);
}

const PREVIEW_TEXT_NODES = new Set(["ComfyLLMPreviewText", "ComfyLLamaPreviewText"]);

app.registerExtension({
    name: "Comfy.ComfyLLM.PreviewText",
    async setup(appInstance) {
        // ComfyUI v1.x drops early WebSocket `executed` events on cached/0.01s or partial runs
        // that arrive before POST /prompt resolves `queuedJobs[prompt_id]`. Listen directly on `api`.
        const apiObj = appInstance?.api || app?.api;
        if (apiObj && !apiObj._llmPreviewHooked) {
            apiObj._llmPreviewHooked = true;
            apiObj.addEventListener("executed", ({ detail }) => {
                if (!detail || !detail.output || !Array.isArray(detail.output.text) || detail.output.text.length === 0) {
                    return;
                }
                const graph = appInstance?.graph || app?.graph;
                if (!graph) return;
                if (detail.workflow_id && graph.id && detail.workflow_id !== graph.id) {
                    return;
                }
                const rawId = detail.display_node ?? detail.node;
                const node = graph.getNodeById?.(rawId) || graph.getNodeById?.(Number(rawId));
                if (node && (PREVIEW_TEXT_NODES.has(node.type) || PREVIEW_TEXT_NODES.has(node.comfyClass))) {
                    createPreviewUI(node, detail.output.text[0]);
                }
            });
        }
    },
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (PREVIEW_TEXT_NODES.has(nodeData.name)) {
            const origIsWidgetVisible = nodeType.prototype.isWidgetVisible;
            nodeType.prototype.isWidgetVisible = function(w) {
                if (w && (w.name !== "llm_preview" || w.type === "llamaHidden" || w.type === "llmHidden" || w.hidden)) {
                    return false;
                }
                if (origIsWidgetVisible) return origIsWidgetVisible.call(this, w);
                return !w.hidden;
            };

            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                if (origOnNodeCreated) origOnNodeCreated.apply(this, arguments);
                createPreviewUI(this, "");
                if (!this.size || this.size[0] < 240 || this.size[1] < 180) {
                    this.setSize([
                        Math.max(this.size?.[0] || 0, 380),
                        Math.max(this.size?.[1] || 0, 260),
                    ]);
                }
            };

            nodeType.prototype.onExecuted = function(message) {
                if (message && message.text && message.text.length > 0) {
                    createPreviewUI(this, message.text[0]);
                }
            };

            const origOnResize = nodeType.prototype.onResize;
            nodeType.prototype.onResize = function(size) {
                if (origOnResize) origOnResize.call(this, size);
            };

            const origOnSerialize = nodeType.prototype.onSerialize;
            nodeType.prototype.onSerialize = function(o) {
                if (origOnSerialize) origOnSerialize.call(this, o);
                if (this._previewText !== undefined) {
                    o._previewText = this._previewText;
                }
            };

            const origOnConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function(o) {
                if (origOnConfigure) origOnConfigure.call(this, o);
                let textToRestore = (o && o._previewText !== undefined) ? o._previewText : "";
                if (!textToRestore && o && o.widgets_values && o.widgets_values.length > 0) {
                    textToRestore = o.widgets_values[0] || "";
                }
                if (!textToRestore && this.widgets) {
                    const w = this.widgets.find(w => w.name === "cached_text" || w.name === "llm_preview");
                    if (w && w.value) textToRestore = w.value;
                }
                createPreviewUI(this, textToRestore);
            };
        }
    },
    async afterConfigureGraph() {
        if (app.graph && app.graph._nodes) {
            for (const n of app.graph._nodes) {
                if (PREVIEW_TEXT_NODES.has(n.type) || PREVIEW_TEXT_NODES.has(n.comfyClass)) {
                    let text = n._previewText || "";
                    if (!text && n.widgets_values && n.widgets_values.length > 0) {
                        text = n.widgets_values[0] || "";
                    }
                    if (!text && n.widgets) {
                        const w = n.widgets.find(w => w.name === "cached_text" || w.name === "llm_preview");
                        if (w && w.value) text = w.value;
                    }
                    createPreviewUI(n, text);
                }
            }
        }
    }
});
