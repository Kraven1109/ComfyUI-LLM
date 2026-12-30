# 🧠 ComfyUI-LLM

Multi-engine LLM & Vision-Language node suite for ComfyUI supporting **Basalt**, **Strata**, **NInfer**, **`llama.cpp` (GGUF)**, **OpenAI / Ollama / vLLM** endpoints, **Hugging Face Transformers (local)**, and **Hugging Face Inference Providers (serverless)** — unified with a TOML-driven **Prompt Architect**, **Reference-Pointer Grounding**, **1-Click Sequential Batch Prompting**, **Web Deep Research**, **Live Markdown Canvas Preview**, and **JSONL Prompt Tracing**.

---

## 🌟 Key Highlights

- **🚀 Standalone Multi-Engine Profile Runner (`ComfyLLMProfileRunner`)**:
  - Driven by `configs/profiles.jsonc` (`spawn_server` headless CLI engines with `one_shot` / `reuse_if_online` / `keep_alive` + automatic pre-spawn VRAM offload, or direct `openai_endpoint`).
  - Adaptive context sizing (`ctx_size=0`), hybrid KV offload detection, and safe `reasoning_effort="auto"` budget mapping.
- **🧩 Orthogonal Prompt Architect & Reference-Pointer Grounding (`configs/system_prompts.toml`)**:
  - Built-in model presets for MiniMax H3 (Base / Ref2VA / Image), Qwen Image 2512 / Edit, Krea 2 / Edit / BFS, Flux 1/2, WAN 2.1/2.2, LTX-Video, Z-Image Turbo, MOSS-Image, ERNIE-Image, Ideogram 4, SDXL/Pony, and Reverse Caption.
  - KV-cache-safe Reference-Pointer & Intent-Delta grounding (`ref_image_mode`: `auto`, `target_sees_refs`, `vlm_inspiration_only`, `off`) prevents VLM re-captioning drift while keeping pure T2I workflows safe.
- **🔀 1-Click Sequential Batch Prompting (`ComfyLLMBatchPromptSplitter`)**:
  - Splits numbered `1 -> N` prompt batches from a single LLM run and dispatches items `#2..#N` sequentially (`auto_queue`) without rebooting the LLM or spiking VRAM/RAM.
  - Partial-execution aware: clicking Run on an upstream preview node runs only the preview branch without firing downstream video/image auto-queue jobs, and subsequent full runs continue seamlessly without stale-cache skips.
- **🦙 One-Shot GGUF Server (`gguf_server.py`) & Local HF Transformers (`hf_inference.py`)**:
  - Speculative decoding (`draft-mtp`, `draft-dflash`), quantized KV cache (`q4_0`), Jinja2 chat templates, and 4-bit/8-bit `bitsandbytes` VL inference.
- **🌐 Real-Time Web Deep Research (`web_knowledge.py`)**:
  - Multi-provider web search (Tavily, Exa, Brave, Serper, DuckDuckGo) + Jina Reader Markdown extraction injected into `<reference_docs>` without breaking system-prompt KV-cache prefixes.
- **🔍 Structured JSONL Debug & Prompt Telemetry (`trace_logger.py`)**:
  - Opt-in via `configs/config.jsonc` (`debug_log.enabled`) or `COMFY_LLM_DEBUG_LOG=1`; logs model/profile config, raw vs. compiled prompts, deduped system prompts, optional 384px reference thumbnails, thinking traces, server `usage`/`timings`, KV-cache hit ratio, and quality signals. Inspect & export replay datasets with `scripts/inspect_traces.py`.
- **📊 Interactive GFM Markdown & Thinking Trace Preview (`node_utils.py` + `web/comfyui/preview_text.js`)**:
  - Canvas-rendered Markdown tables, syntax highlighting, collapsible thinking traces, `MD / RAW` toggle, and one-click copy.

---

## 📦 Node Catalog (`🧠 ComfyUI-LLM`)

| Display Name | Node ID | Module | Description |
|---|---|---|---|
| **🚀 LLM Profile Runner** | `ComfyLLMProfileRunner` | `profile_runner.py` | Multi-engine profile runner (`spawn_server` / `openai_endpoint`) with VRAM management and Prompt Architect. |
| **🌐 Universal LLM API Client** | `ComfyLLMAPIClient` | `api_client.py` | Direct OpenAI-compatible client (local servers, OpenRouter, DeepSeek, Groq, Custom). |
| **📦 GGUF Model Loader** | `GGUFLoader` | `gguf_loader.py` | Scans `ComfyUI/models/` for `.gguf` weights, `mmproj` vision projectors, and speculative draft models. |
| **⚙️ GGUF Server Config** | `ComfyLLMServerConfig` | `gguf_server.py` | Configures `llama-server` offload, Q4 KV cache, speculative decoding, and sampling parameters. |
| **🦙 GGUF Server Inference** | `ComfyLLMServer` | `gguf_server.py` | One-shot `llama-server` GGUF text/vision inference with automatic VRAM cleanup. |
| **🖼️ LLM Image Batch (Multi-Ref / Keyframe)** | `ComfyLLMImageBatch` | `node_utils.py` | Combines up to 5 arbitrary-resolution images into an ordered reference/keyframe list. |
| **🧩 LLM Portrait Sheet Builder (2x2 / 3x2)** | `ComfyLLMReferenceSheetBuilder` | `portrait_sheet.py` | Composes labeled multi-angle portrait reference contact sheets for character consistency. |
| **📝 LLM Text Input** | `ComfyLLMTextInput` | `node_utils.py` | Multi-line text input utility node. |
| **🔗 LLM Text Concat** | `ComfyLLMTextConcat` | `node_utils.py` | Concatenates up to 5 text inputs with a custom delimiter. |
| **🔀 LLM Batch Prompt Splitter (1 -> N Sequential)** | `ComfyLLMBatchPromptSplitter` | `batch_prompts.py` | Splits numbered prompt batches with `auto_queue` 1-by-1 dispatch, single-index selection, and partial-execution safe preview. |
| **👁️ LLM Preview Text** | `ComfyLLMPreviewText` | `node_utils.py` | Live canvas Markdown, GFM table, and thinking-trace preview with raw copy. |
| **💾 LLM Save Text** | `ComfyLLMSaveText` | `node_utils.py` | Saves text safely inside `ComfyUI/output/` with path-traversal protection and timestamps. |
| **🌐 LLM Web Deep Research** | `ComfyLLMWebKnowledge` | `web_knowledge.py` | Multi-provider search + parallel full-article Markdown extraction. |
| **🔗 LLM Direct URL Reader** | `ComfyLLMWebFetch` | `web_knowledge.py` | Fetches any single webpage URL as clean Markdown. |
| **🤗 HF Inference Providers (Serverless)** | `HFServerlessInference` | `hf_serverless.py` | Zero-VRAM cloud router (`router.huggingface.co`) across HF inference providers. |
| **🤗 HF Local Model Loader / Unloader** | `HFModelLoader` / `HFModelUnloader` | `hf_model_loader.py` | Loads/unloads local HuggingFace Transformers models with 4-bit/8-bit quantization. |
| **🤗 HF Vision-Language / Text Generation** | `HFVLInference` / `HFTextInference` | `hf_inference.py` | Local Transformers multimodal and text-only inference. |

---

## 🚀 Setup & Trace Inspection

```bash
# 1. Clone into ComfyUI/custom_nodes
cd ComfyUI/custom_nodes
git clone https://github.com/Kraven1109/ComfyUI-LLM.git

# 2. Install core dependencies
pip install -r ComfyUI-LLM/requirements.txt

# 3. Copy local config templates (gitignored)
cd ComfyUI-LLM
cp configs/config.example.jsonc configs/config.jsonc
cp configs/profiles.example.jsonc configs/profiles.jsonc
# Optional local prompt overrides:
cp configs/system_prompts.local.example.toml configs/system_prompts.local.toml

# 4. Inspect debug traces (when debug_log.enabled = true or COMFY_LLM_DEBUG_LOG=1)
python scripts/inspect_traces.py --stats
python scripts/inspect_traces.py --flagged
```

---

## 🧪 Testing & Quality Checks

```bash
# Full quality gate (ruff lint + format check + pyright + unittest)
./run.sh quality
# or run unit tests directly:
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 📄 License
MIT License. Free for personal and commercial use.
