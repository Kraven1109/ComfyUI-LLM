import { app } from "../../scripts/app.js";

console.log("[ComfyLLM] Dynamic UI Extension loaded");

const SERVER_CONFIG_NODES = new Set(["ComfyLLMServerConfig", "ComfyLLamaServerConfig"]);
const PROFILE_RUNNER_NODES = new Set(["ComfyLLMProfileRunner", "ComfyLLamaProfileRunner"]);
const BATCH_SPLITTER_NODES = new Set(["ComfyLLMBatchPromptSplitter"]);

/**
 * Universal 3-Layer Widget Toggle Standard for ComfyUI v1.x (ComfyNode) & Legacy LiteGraph
 */
function setWidgetVisibility(node, widget, show) {
    if (!widget) return;

    if (!widget._llmOrig) {
        widget._llmOrig = {
            type: widget.type,
            computeSize: widget.computeSize
        };
    }

    const pairedInput = Array.isArray(node?.inputs)
        ? node.inputs.find(inp => inp && (inp.name === widget.name || inp.widget?.name === widget.name))
        : null;

    if (show) {
        // Restore type BEFORE hidden: ComfyUI v1.x set type() syncs _visibility from _rawOptions.hidden,
        // and set hidden(false) skips updating _rawOptions.hidden while type is still a legacy hidden type.
        widget.type = widget._llmOrig.type;
        widget.hidden = false;
        widget.computeSize = widget._llmOrig.computeSize;
        if (pairedInput && Array.isArray(pairedInput.pos) && pairedInput.pos[0] < -10000) {
            delete pairedInput.pos;
        }
    } else {
        widget.hidden = true;
        widget.type = "llmHidden";
        widget.computeSize = () => [0, -4];
        widget.y = undefined;
        widget.last_y = undefined;
        // Move unlinked hidden widget input slots off-canvas so LiteGraph getNodeInputOnPos()
        // cannot hit stale coordinates and block visible slots below (e.g. seed, override_port).
        if (pairedInput && pairedInput.link == null) {
            pairedInput.pos = [-99999, -99999];
        }
    }

    if (widget.element) {
        widget.element.hidden = !show;
        widget.element.style.display = show ? "" : "none";
    }
}

app.registerExtension({
    name: "Comfy.ComfyLLM.DynamicUI",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (SERVER_CONFIG_NODES.has(nodeData.name)) {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                setupServerConfigUI(this);
                return r;
            };

            const origOnConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
                setupServerConfigUI(this);
                return r;
            };
        }
        if (PROFILE_RUNNER_NODES.has(nodeData.name)) {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                setupProfileRunnerSamplingUI(this);
                return r;
            };

            const origOnConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
                setupProfileRunnerSamplingUI(this);
                return r;
            };
        }
        if (BATCH_SPLITTER_NODES.has(nodeData.name)) {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                setupBatchSplitterUI(this);
                return r;
            };

            const origOnConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
                setupBatchSplitterUI(this);
                return r;
            };
        }
    }
});

function setupProfileRunnerSamplingUI(node) {
    if (!node || !node.widgets) return;

    const toggleWidget = node.widgets.find(w => w.name === "override_sampling");
    const samplingNames = [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "repetition_penalty",
    ];
    const samplingWidgets = samplingNames
        .map(name => node.widgets.find(w => w.name === name))
        .filter(Boolean);

    function updateSamplingVisibility() {
        const show = Boolean(toggleWidget && toggleWidget.value);
        for (const w of samplingWidgets) {
            setWidgetVisibility(node, w, show);
        }
        if (typeof node.setSize === "function" && typeof node.computeSize === "function") {
            const size = node.computeSize();
            size[0] = Math.max(size[0], node.size[0] || 400);
            node.setSize(size);
        }
        if (node.graph && node.graph.setDirtyCanvas) {
            node.graph.setDirtyCanvas(true, true);
        }
    }

    if (toggleWidget && !toggleWidget._llmCallbackBound) {
        toggleWidget._llmCallbackBound = true;
        const origCallback = toggleWidget.callback;
        toggleWidget.callback = function () {
            if (origCallback) origCallback.apply(this, arguments);
            updateSamplingVisibility();
        };
    }

    updateSamplingVisibility();
    setTimeout(updateSamplingVisibility, 50);
}

function setupServerConfigUI(node) {
    if (!node || !node.widgets) return;

    const specTypeWidget = node.widgets.find(w => w.name === "spec_type");
    const specDraftNMaxWidget = node.widgets.find(w => w.name === "spec_draft_n_max");

    function updateVisibility() {
        const specVal = specTypeWidget ? String(specTypeWidget.value) : "none";
        const hasSpec = specVal && specVal !== "none";

        setWidgetVisibility(node, specDraftNMaxWidget, hasSpec);

        if (typeof node.setSize === "function" && typeof node.computeSize === "function") {
            const size = node.computeSize();
            size[0] = Math.max(size[0], node.size[0] || 320);
            node.setSize(size);
        }
        if (node.graph && node.graph.setDirtyCanvas) {
            node.graph.setDirtyCanvas(true, true);
        }
    }

    if (specTypeWidget && !specTypeWidget._llmCallbackBound) {
        specTypeWidget._llmCallbackBound = true;
        const origCallback = specTypeWidget.callback;
        specTypeWidget.callback = function () {
            if (origCallback) origCallback.apply(this, arguments);
            updateVisibility();
        };
    }

    updateVisibility();
    setTimeout(updateVisibility, 50);
}

function setupBatchSplitterUI(node) {
    if (!node || !node.widgets) return;

    const modeWidget = node.widgets.find(w => w.name === "mode");
    const indexWidget = node.widgets.find(w => w.name === "index");
    const controlWidget = indexWidget
        ? node.widgets.find(
              (w, idx) =>
                  w &&
                  (w.name === "control_after_generate" || w.name === "index_control_after_generate") &&
                  idx === node.widgets.indexOf(indexWidget) + 1
          )
        : null;

    function updateSplitterVisibility() {
        const modeVal = modeWidget ? String(modeWidget.value || "") : "";
        const showIndex = modeVal.startsWith("single");

        setWidgetVisibility(node, indexWidget, showIndex);
        if (controlWidget) {
            setWidgetVisibility(node, controlWidget, showIndex);
        }

        if (typeof node.setSize === "function" && typeof node.computeSize === "function") {
            const size = node.computeSize();
            size[0] = Math.max(size[0], node.size[0] || 320);
            node.setSize(size);
        }
        if (node.graph && node.graph.setDirtyCanvas) {
            node.graph.setDirtyCanvas(true, true);
        }
    }

    if (modeWidget && !modeWidget._llmCallbackBound) {
        modeWidget._llmCallbackBound = true;
        const origCallback = modeWidget.callback;
        modeWidget.callback = function () {
            if (origCallback) origCallback.apply(this, arguments);
            updateSplitterVisibility();
        };
    }

    updateSplitterVisibility();
    setTimeout(updateSplitterVisibility, 50);
}
