"""
Universal Persistent API Client for ComfyUI-LLM

Connects ComfyUI workflows directly to persistent local servers (llama-server, Basalt, Strata,
NInfer, Ollama, vLLM, LM Studio, TabbyAPI, KoboldCpp) or Cloud Providers (OpenRouter, DeepSeek,
Groq, Custom) using the standard OpenAI /v1/chat/completions protocol.

Supports multimodal images (single or multi-keyframe batch), stream parsing,
reasoning/thinking extraction, and automatic persistent secret caching.
"""

from __future__ import annotations

import time

try:
    from .llm_common import (
        NODE_CATEGORY,
        USER_AGENT,
        build_chat_messages,
        post_chat_completion,
    )
    from .llm_common import extract_thinking_and_text as _extract_thinking_and_text  # noqa: F401
    from .llm_common import tensor_to_base64_urls as _tensor_to_base64
    from .prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )
    from .secrets_manager import get_secret, save_secret
    from .trace_logger import append_trace_to_spec_info, record_inference_trace
except (ImportError, ValueError):
    from llm_common import (
        NODE_CATEGORY,
        USER_AGENT,
        build_chat_messages,
        post_chat_completion,
    )
    from llm_common import extract_thinking_and_text as _extract_thinking_and_text  # noqa: F401
    from llm_common import tensor_to_base64_urls as _tensor_to_base64
    from prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )
    from secrets_manager import get_secret, save_secret
    from trace_logger import append_trace_to_spec_info, record_inference_trace

# Presets mapping (Standard Base URLs)
ENDPOINT_PRESETS = {
    "Local llm-launcher / llama-server (127.0.0.1:8080)": "http://127.0.0.1:8080/v1",
    "Local llama-server (127.0.0.1:8080)": "http://127.0.0.1:8080/v1",
    "Ollama (127.0.0.1:11434)": "http://127.0.0.1:11434/v1",
    "vLLM (127.0.0.1:8000)": "http://127.0.0.1:8000/v1",
    "LM Studio (127.0.0.1:1234)": "http://127.0.0.1:1234/v1",
    "TabbyAPI (127.0.0.1:5000)": "http://127.0.0.1:5000/v1",
    "KoboldCpp (127.0.0.1:5001)": "http://127.0.0.1:5001/v1",
    "OpenRouter": "https://openrouter.ai/api/v1",
    "DeepSeek": "https://api.deepseek.com/v1",
    "Groq": "https://api.groq.com/openai/v1",
    "Custom Endpoint": "",
}


class ComfyLLMAPIClient:
    """
    Standard OpenAI-compatible API Client Node for ComfyUI.
    Routes queries to persistent local LLM servers or cloud endpoints.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "endpoint_preset": (
                    list(ENDPOINT_PRESETS.keys()),
                    {
                        "default": "Local llama-server (127.0.0.1:8080)",
                        "tooltip": "Select an endpoint preset or choose 'Custom Endpoint'.",
                    },
                ),
                "custom_base_url": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Custom base URL (e.g. 'http://127.0.0.1:8088/v1' or 'https://api.openai.com/v1'). Active when endpoint_preset is 'Custom Endpoint'.",
                    },
                ),
                "model_name": (
                    "STRING",
                    {
                        "default": "auto",
                        "multiline": False,
                        "tooltip": "Model identifier. Set to 'auto' or 'default' for single-model servers like local llama-server, or specify model ID (e.g. 'deepseek-chat', 'llama-3.3-70b-versatile').",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "User prompt or structured instruction from Prompt Builder.",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "default": "You are a helpful and expert AI assistant.",
                        "multiline": True,
                        "tooltip": "System prompt setting assistant persona and operational rules.",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.6,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Sampling temperature.",
                    },
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": 4096,
                        "min": 64,
                        "max": 32768,
                        "step": 64,
                        "tooltip": "Maximum tokens to generate.",
                    },
                ),
                "timeout_seconds": (
                    "INT",
                    {
                        "default": 60,
                        "min": 5,
                        "max": 600,
                        "step": 5,
                        "tooltip": "Network timeout in seconds.",
                    },
                ),
                "max_retries": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 5,
                        "step": 1,
                        "tooltip": "Number of retries with exponential backoff on network failures or 429/503 errors.",
                    },
                ),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "Optional keyframe image or multi-keyframe batch for multimodal vision models.",
                    },
                ),
                "api_key_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional API Key override. Automatically cached locally in ComfyUI settings when entered once!",
                    },
                ),
                "thinking_tag": (
                    "STRING",
                    {
                        "default": "think",
                        "multiline": False,
                        "tooltip": "XML tag used to extract reasoning/thinking traces (default: 'think').",
                    },
                ),
                **get_prompt_preset_optional_inputs(),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "thinking", "spec_info")
    FUNCTION = "send_request"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Universal Persistent Server & Cloud API Client using OpenAI /v1/chat/completions, "
        "with built-in TOML prompt presets, web_context injection, and auto secret caching."
    )

    def send_request(
        self,
        endpoint_preset: str,
        custom_base_url: str,
        model_name: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: int,
        max_retries: int,
        image=None,
        api_key_override: str = "",
        thinking_tag: str = "think",
        prompt_preset: str = MANUAL_PRESET_LABEL,
        output_format: str = "",
        web_context: str | None = None,
        ref_image_mode: str = REF_MODE_AUTO,
    ) -> tuple[str, str, str]:
        image_urls = _tensor_to_base64(image) if image is not None else []
        resolved_prompt, resolved_sys, spec_info = resolve_prompt_for_execution(
            prompt=prompt,
            system_prompt=system_prompt,
            prompt_preset=prompt_preset,
            output_format=output_format,
            web_context=web_context,
            has_images=bool(image_urls),
            image_count=len(image_urls),
            ref_image_mode=ref_image_mode,
        )

        # 1. Resolve Base URL
        if endpoint_preset == "Custom Endpoint":
            base_url = custom_base_url.strip()
            if not base_url:
                return ("Error: Custom base URL is empty. Please enter a valid URL.", "", spec_info)
        else:
            base_url = ENDPOINT_PRESETS.get(endpoint_preset, "http://127.0.0.1:8080/v1")

        base_url = base_url.rstrip("/")
        chat_endpoint = f"{base_url}/chat/completions" if not base_url.endswith("/chat/completions") else base_url

        # 2. Resolve API Key with auto-caching
        override = api_key_override.strip()
        if override:
            save_secret("last_api_key", override)
            if "openrouter" in endpoint_preset.lower():
                save_secret("openrouter_api_key", override)
            elif "deepseek" in endpoint_preset.lower():
                save_secret("deepseek_api_key", override)
            elif "groq" in endpoint_preset.lower():
                save_secret("groq_api_key", override)
            api_key = override
        else:
            # Check secret cache / env
            if "openrouter" in endpoint_preset.lower():
                api_key = get_secret("openrouter_api_key") or get_secret("last_api_key")
            elif "deepseek" in endpoint_preset.lower():
                api_key = get_secret("deepseek_api_key") or get_secret("last_api_key")
            elif "groq" in endpoint_preset.lower():
                api_key = get_secret("groq_api_key") or get_secret("last_api_key")
            else:
                api_key = get_secret("last_api_key") or get_secret("openai_api_key")

        # 3. Build messages payload
        if not resolved_prompt and not image_urls:
            return ("Error: Both prompt and image inputs are empty.", "", spec_info)
        messages = build_chat_messages(resolved_prompt, system_prompt=resolved_sys, image_urls=image_urls)

        # Resolve model name
        req_model = model_name.strip()
        if req_model in ("auto", ""):
            req_model = "default"

        payload = {
            "model": req_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        # 4. Prepare HTTP Request
        headers = {
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if "openrouter" in base_url.lower():
            headers["HTTP-Referer"] = "https://github.com/Kraven1109/ComfyUI-LLM"
            headers["X-Title"] = "ComfyUI-LLM"

        # 5. Execute HTTP Request with Exponential Backoff
        resp_meta: dict[str, object] = {}
        t_start = time.perf_counter()
        out_text, out_thinking = post_chat_completion(
            chat_endpoint,
            payload,
            headers=headers,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            thinking_tag=thinking_tag,
            log_prefix="[API-Client]",
            out_meta=resp_meta,
        )
        trace_ref = record_inference_trace(
            node_type="ComfyLLMAPIClient",
            engine={
                "endpoint_preset": endpoint_preset,
                "endpoint": chat_endpoint,
                "model_id": req_model,
            },
            config={
                "prompt_preset": prompt_preset,
                "output_format": output_format,
                "ref_image_mode": ref_image_mode,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "max_retries": int(max_retries),
            },
            raw_prompt=prompt,
            raw_system_prompt=system_prompt,
            resolved_prompt=resolved_prompt,
            resolved_system_prompt=resolved_sys,
            spec_info=spec_info,
            output_text=out_text,
            thinking_text=out_thinking,
            latency_s=time.perf_counter() - t_start,
            web_context=web_context,
            image_urls=image_urls,
            response_meta=resp_meta,
        )
        return (out_text, out_thinking, append_trace_to_spec_info(spec_info, trace_ref))
