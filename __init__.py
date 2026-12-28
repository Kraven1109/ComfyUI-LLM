"""ComfyUI-LLM — Multi-engine LLM & Vision-Language integration for ComfyUI.

Supports standalone multi-engine profiles (Basalt, Strata, NInfer, llama.cpp, vLLM, Ollama,
OpenAI-compatible endpoints), one-shot GGUF servers, Hugging Face Transformers & Serverless
Inference Providers, structured prompt presets, web deep research, and JSONL prompt tracing.
"""

from __future__ import annotations

from typing import Any

try:
    from .api_client import ComfyLLMAPIClient
    from .batch_prompts import ComfyLLMBatchPromptSplitter
    from .gguf_loader import GGUFLoader
    from .gguf_server import ComfyLLMServer, ComfyLLMServerConfig
    from .hf_inference import HFTextInference, HFVLInference
    from .hf_model_loader import HFModelLoader, HFModelUnloader
    from .hf_serverless import HFServerlessInference
    from .llm_common import NODE_CATEGORY
    from .node_utils import (
        ComfyLLMImageBatch,
        ComfyLLMPreviewText,
        ComfyLLMSaveText,
        ComfyLLMTextConcat,
        ComfyLLMTextInput,
    )
    from .portrait_sheet import ComfyLLMReferenceSheetBuilder
    from .profile_runner import ComfyLLMProfileRunner
    from .web_knowledge import ComfyLLMWebFetch, ComfyLLMWebKnowledge
except (ImportError, ValueError):
    from api_client import ComfyLLMAPIClient
    from batch_prompts import ComfyLLMBatchPromptSplitter
    from gguf_loader import GGUFLoader
    from gguf_server import ComfyLLMServer, ComfyLLMServerConfig
    from hf_inference import HFTextInference, HFVLInference
    from hf_model_loader import HFModelLoader, HFModelUnloader
    from hf_serverless import HFServerlessInference
    from llm_common import NODE_CATEGORY
    from node_utils import (
        ComfyLLMImageBatch,
        ComfyLLMPreviewText,
        ComfyLLMSaveText,
        ComfyLLMTextConcat,
        ComfyLLMTextInput,
    )
    from portrait_sheet import ComfyLLMReferenceSheetBuilder
    from profile_runner import ComfyLLMProfileRunner
    from web_knowledge import ComfyLLMWebFetch, ComfyLLMWebKnowledge


def _make_legacy_alias(alias_name: str, target_cls: type[Any]) -> type[Any]:
    """Creates a thin ``DEPRECATED = True`` subclass so legacy workflows run without duplicating search entries."""
    return type(
        alias_name,
        (target_cls,),
        {
            "DEPRECATED": True,
            "CATEGORY": f"{NODE_CATEGORY}/Legacy",
        },
    )


PRIMARY_NODE_CLASS_MAPPINGS: dict[str, type[Any]] = {
    # ── Standalone Multi-Engine Profile Runner & Universal API Client ──
    "ComfyLLMProfileRunner": ComfyLLMProfileRunner,
    "ComfyLLMAPIClient": ComfyLLMAPIClient,
    # ── Local GGUF / llama.cpp One-Shot Runtime ──
    "GGUFLoader": GGUFLoader,
    "ComfyLLMServerConfig": ComfyLLMServerConfig,
    "ComfyLLMServer": ComfyLLMServer,
    # ── Engine-Agnostic Utilities ──
    "ComfyLLMImageBatch": ComfyLLMImageBatch,
    "ComfyLLMReferenceSheetBuilder": ComfyLLMReferenceSheetBuilder,
    "ComfyLLMTextInput": ComfyLLMTextInput,
    "ComfyLLMTextConcat": ComfyLLMTextConcat,
    "ComfyLLMBatchPromptSplitter": ComfyLLMBatchPromptSplitter,
    "ComfyLLMPreviewText": ComfyLLMPreviewText,
    "ComfyLLMSaveText": ComfyLLMSaveText,
    # ── Web Deep Research & Grounding ──
    "ComfyLLMWebKnowledge": ComfyLLMWebKnowledge,
    "ComfyLLMWebFetch": ComfyLLMWebFetch,
    # ── Hugging Face Inference Providers (Serverless) ──
    "HFServerlessInference": HFServerlessInference,
    # ── Local Hugging Face Transformers Execution ──
    "HFModelLoader": HFModelLoader,
    "HFModelUnloader": HFModelUnloader,
    "HFVLInference": HFVLInference,
    "HFTextInference": HFTextInference,
}

PRIMARY_NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {
    "ComfyLLMProfileRunner": "🚀 LLM Profile Runner",
    "ComfyLLMAPIClient": "🌐 Universal LLM API Client",
    "GGUFLoader": "📦 GGUF Model Loader",
    "ComfyLLMServerConfig": "⚙️ GGUF Server Config",
    "ComfyLLMServer": "🦙 GGUF Server Inference",
    "ComfyLLMImageBatch": "🖼️ LLM Image Batch (Multi-Ref / Keyframe)",
    "ComfyLLMReferenceSheetBuilder": "🧩 LLM Portrait Sheet Builder (2x2 / 3x2)",
    "ComfyLLMTextInput": "📝 LLM Text Input",
    "ComfyLLMTextConcat": "🔗 LLM Text Concat",
    "ComfyLLMBatchPromptSplitter": "🔀 LLM Batch Prompt Splitter (1 -> N Sequential)",
    "ComfyLLMPreviewText": "👁️ LLM Preview Text",
    "ComfyLLMSaveText": "💾 LLM Save Text",
    "ComfyLLMWebKnowledge": "🌐 LLM Web Deep Research (Auto Search & Read)",
    "ComfyLLMWebFetch": "🔗 LLM Direct URL Reader (Single Page)",
    "HFServerlessInference": "🤗 HF Inference Providers (Serverless)",
    "HFModelLoader": "🤗 HF Local Model Loader",
    "HFModelUnloader": "🗑️ HF Model Unloader",
    "HFVLInference": "🤗 HF Vision-Language Inference",
    "HFTextInference": "🤗 HF Text Generation",
}

# Backward-compatible aliases (marked DEPRECATED = True so old ComfyLLama* workflows load cleanly without search clutter)
LEGACY_NODE_ALIASES: dict[str, str] = {
    "ComfyLLamaProfileRunner": "ComfyLLMProfileRunner",
    "ComfyLLamaAPIClient": "ComfyLLMAPIClient",
    "ComfyLLamaServerConfig": "ComfyLLMServerConfig",
    "ComfyLLamaServer": "ComfyLLMServer",
    "ComfyLLamaImageBatch": "ComfyLLMImageBatch",
    "ComfyLLamaTextInput": "ComfyLLMTextInput",
    "ComfyLLamaTextConcat": "ComfyLLMTextConcat",
    "ComfyLLamaPreviewText": "ComfyLLMPreviewText",
    "ComfyLLamaSaveText": "ComfyLLMSaveText",
    "ComfyLLamaWebKnowledge": "ComfyLLMWebKnowledge",
    "ComfyLLamaWebFetch": "ComfyLLMWebFetch",
    "ComfyLLamaHFInference": "HFServerlessInference",
}

NODE_CLASS_MAPPINGS: dict[str, type[Any]] = dict(PRIMARY_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = dict(PRIMARY_NODE_DISPLAY_NAME_MAPPINGS)

for _legacy_id, _target_id in LEGACY_NODE_ALIASES.items():
    NODE_CLASS_MAPPINGS[_legacy_id] = _make_legacy_alias(_legacy_id, PRIMARY_NODE_CLASS_MAPPINGS[_target_id])
    NODE_DISPLAY_NAME_MAPPINGS[_legacy_id] = f"{PRIMARY_NODE_DISPLAY_NAME_MAPPINGS[_target_id]} (Legacy)"

# WEB_DIRECTORY is auto-loaded by ComfyUI frontend
WEB_DIRECTORY = "./web/comfyui"

__all__ = [
    "LEGACY_NODE_ALIASES",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "PRIMARY_NODE_CLASS_MAPPINGS",
    "PRIMARY_NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
