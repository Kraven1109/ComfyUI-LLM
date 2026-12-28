"""
HuggingFace Inference Providers Client for ComfyUI-LLM

Connects to Hugging Face's OpenAI-compatible router (router.huggingface.co)
which routes requests to top third-party providers (Together, Groq, SambaNova,
Fireworks, Fal.ai, etc.) or Hugging Face inference backends.

Zero local model download, zero local GPU VRAM.
Integrates live Top 20 trending serverless models with official HF pipeline_tag
modality indicators (👁️ [Vision] for Image-Text-to-Text / 💬 [Text] for Text Generation)
and automatic persistent local token caching.
"""

import json
import re
import time
import urllib.request

try:
    from .llm_common import NODE_CATEGORY, extract_thinking_and_text, tensor_to_base64_urls
    from .prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )
    from .secrets_manager import get_secret, save_secret
    from .trace_logger import append_trace_to_spec_info, record_inference_trace
except (ImportError, ValueError):
    from llm_common import NODE_CATEGORY, extract_thinking_and_text, tensor_to_base64_urls
    from prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )
    from secrets_manager import get_secret, save_secret
    from trace_logger import append_trace_to_spec_info, record_inference_trace

try:
    from huggingface_hub import InferenceClient

    _HF_HUB_AVAILABLE = True
except ImportError:
    InferenceClient = None
    _HF_HUB_AVAILABLE = False


# Official Hugging Face Multimodal / Vision pipeline tags
VISION_PIPELINE_TAGS = {
    "image-text-to-text",
    "visual-question-answering",
    "document-question-answering",
    "image-to-text",
    "image-text-to-video",
    "image-text-to-image",
    "video-text-to-text",
    "any-to-any",
}

AUDIO_PIPELINE_TAGS = {
    "audio-text-to-text",
    "automatic-speech-recognition",
    "text-to-speech",
    "text-to-audio",
    "audio-to-audio",
}


def _clean_model_id(raw_model: str) -> str:
    """Strips visual indicators like 👁️, 💬, 🎙️, [Vision], [Text] to extract the exact repo ID."""
    clean = raw_model.strip()
    clean = re.sub(r"^[👁️💬🎙️\s]+", "", clean)
    clean = re.sub(r"\s+\[(Vision|Text|Audio|Multimodal|Image-Text)\]$", "", clean, flags=re.IGNORECASE)
    return clean.strip()


_extract_thinking_and_text = extract_thinking_and_text
_tensor_to_base64 = tensor_to_base64_urls


def get_live_trending_models_with_indicators(limit: int = 20) -> list[str]:
    """
    Fetches real-time Top 20 trending Serverless models from Hugging Face Router
    and queries official HF pipeline_tags (image-text-to-text -> 👁️ [Vision], text-generation -> 💬 [Text]).
    """
    curated_models = [
        ("Qwen/Qwen3.8-2.4T-A95B", "text-generation"),
        ("meta-models/Muse-Glimmer-30B", "image-text-to-text"),
        ("deepseek-ai/DeepSeek-V4-Pro-0813", "text-generation"),
        ("deepseek-ai/DeepSeek-V4-Flash-0731", "text-generation"),
        ("moonshotai/Kimi-K3", "image-text-to-text"),
        ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "text-generation"),
        ("zai-org/GLM-5.2", "text-generation"),
        ("google/gemma-4-31B-it", "image-text-to-text"),
        ("deepseek-ai/DeepSeek-V4-Pro", "text-generation"),
        ("Qwen/Qwen3.6-35B-A3B", "image-text-to-text"),
        ("Qwen/Qwen3.6-27B", "image-text-to-text"),
        ("deepseek-ai/DeepSeek-V4-Flash", "text-generation"),
        ("google/gemma-4-26B-A4B-it", "image-text-to-text"),
        ("meta-llama/Llama-3.1-8B-Instruct", "text-generation"),
        ("deepseek-ai/DeepSeek-V3", "text-generation"),
        ("deepseek-ai/DeepSeek-R1", "text-generation"),
        ("meta-llama/Llama-3.3-70B-Instruct", "text-generation"),
        ("Qwen/Qwen2.5-72B-Instruct", "text-generation"),
        ("mistralai/Mistral-Large-Instruct-2411", "text-generation"),
        ("Qwen/Qwen3.5-9B", "image-text-to-text"),
    ]

    token = get_secret("hf_token")

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request("https://router.huggingface.co/v1/models", headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            live_ids = [item.get("id") for item in data.get("data", []) if item.get("id")]
            if live_ids:
                formatted_list = []
                curated_dict = dict(curated_models)
                for m in live_ids[:limit]:
                    ptag = curated_dict.get(m)
                    if not ptag:
                        m_lower = m.lower()
                        is_vis = any(
                            k in m_lower for k in ("vision", "vl", "glimmer", "kimi", "gemma-4", "qwen3.6", "image")
                        )
                        ptag = "image-text-to-text" if is_vis else "text-generation"

                    if ptag in VISION_PIPELINE_TAGS:
                        indicator = "👁️"
                        suffix = "[Vision]"
                    elif ptag in AUDIO_PIPELINE_TAGS:
                        indicator = "🎙️"
                        suffix = "[Audio]"
                    else:
                        indicator = "💬"
                        suffix = "[Text]"

                    formatted_list.append(f"{indicator} {m} {suffix}")
                return formatted_list
    except Exception:
        pass

    # Return formatted curated list
    formatted_fallback = []
    for m, ptag in curated_models[:limit]:
        if ptag in VISION_PIPELINE_TAGS:
            indicator = "👁️"
            suffix = "[Vision]"
        elif ptag in AUDIO_PIPELINE_TAGS:
            indicator = "🎙️"
            suffix = "[Audio]"
        else:
            indicator = "💬"
            suffix = "[Text]"
        formatted_fallback.append(f"{indicator} {m} {suffix}")

    return formatted_fallback


# Pre-fetch trending models with indicators on module load
TRENDING_MODELS = get_live_trending_models_with_indicators(limit=20)
MODEL_DROPDOWN_CHOICES = ["custom"] + TRENDING_MODELS


class HFServerlessInference:
    """
    Inference Providers Client for Hugging Face Hub.
    Features Top 20 Live Trending models with official HF modality indicators
    (👁️ [Vision] for Image-Text-to-Text, 💬 [Text] for Text Generation),
    custom repository support, automatic token caching, and zero local VRAM.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_id": (
                    MODEL_DROPDOWN_CHOICES,
                    {
                        "default": TRENDING_MODELS[0] if TRENDING_MODELS else "custom",
                        "tooltip": "Choose from Top 20 Live Trending Serverless models (👁️ Vision / 💬 Text based on official HF pipeline_tags) or select 'custom' to enter any repository. Hint: Browse all live models at https://huggingface.co/models?inference_provider=all",
                    },
                ),
                "custom_model_id": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Custom Hugging Face model repository (active when model_id is 'custom').",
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
                "provider": (
                    ["auto", "hf-inference", "together", "groq", "sambanova", "fal-ai", "fireworks", "custom"],
                    {
                        "default": "auto",
                        "tooltip": "Inference Provider routing. 'auto' selects the fastest available provider.",
                    },
                ),
                "custom_provider": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Custom provider name (active when provider is 'custom').",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.6,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Sampling temperature. Lower is more deterministic, higher is more creative.",
                    },
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": 2048,
                        "min": 64,
                        "max": 16384,
                        "step": 64,
                        "tooltip": "Maximum tokens to generate (for thinking models like Kimi-K3 / DeepSeek-R1, use >= 2048).",
                    },
                ),
                "top_p": (
                    "FLOAT",
                    {
                        "default": 0.95,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Nucleus sampling probability threshold.",
                    },
                ),
                "timeout_seconds": (
                    "INT",
                    {
                        "default": 60,
                        "min": 10,
                        "max": 300,
                        "step": 5,
                        "tooltip": "Network timeout limit in seconds.",
                    },
                ),
                "max_retries": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 5,
                        "step": 1,
                        "tooltip": "Maximum retries with exponential backoff on 429 (rate limit) or 503 (service unavailable).",
                    },
                ),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "Optional keyframe image or multi-keyframe batch for multimodal vision models (marked with 👁️ [Vision]).",
                    },
                ),
                "hf_token": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional Hugging Face Token override. Automatically cached locally in ComfyUI settings when entered once!",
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
    FUNCTION = "run_inference"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Runs inference via Hugging Face Inference Providers gateway with Top 20 Live Trending models (👁️ Vision / 💬 Text), auto token caching, and zero local VRAM."

    def run_inference(
        self,
        model_id: str,
        custom_model_id: str,
        prompt: str,
        system_prompt: str,
        provider: str,
        custom_provider: str,
        temperature: float,
        max_tokens: int,
        top_p: float,
        timeout_seconds: int,
        max_retries: int,
        image=None,
        hf_token: str = "",
        thinking_tag: str = "think",
        prompt_preset: str = MANUAL_PRESET_LABEL,
        output_format: str = "",
        web_context: str = "",
        ref_image_mode: str = REF_MODE_AUTO,
    ) -> tuple[str, str, str]:
        # 1. Resolve effective model ID (strip visual indicators if selected from dropdown)
        if model_id == "custom":
            effective_model = custom_model_id.strip()
        else:
            effective_model = _clean_model_id(model_id)

        if not effective_model:
            return (
                "Error: Model ID is empty. Please select a model from the list or enter a valid Hugging Face repo.",
                "",
                "",
            )

        # 2. Resolve effective provider
        effective_provider = custom_provider.strip() if provider == "custom" else provider.strip()
        if effective_provider == "auto":
            effective_provider = None  # None tells InferenceClient to route automatically

        # 3. Resolve API Token with auto-caching
        token_input = hf_token.strip()
        if token_input:
            save_secret("hf_token", token_input)
            token = token_input
        else:
            token = get_secret("hf_token")

        image_urls = tensor_to_base64_urls(image) if image is not None else []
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

        # 4. Construct messages payload
        user_content = []
        for img_url in image_urls:
            user_content.append({"type": "image_url", "image_url": {"url": img_url}})

        if resolved_prompt:
            user_content.append({"type": "text", "text": resolved_prompt})
        elif not user_content:
            return ("Error: Both prompt and image inputs are empty.", "", spec_info)

        messages = []
        if resolved_sys:
            messages.append({"role": "system", "content": resolved_sys})
        messages.append(
            {"role": "user", "content": user_content if len(user_content) > 1 or image is not None else resolved_prompt}
        )

        # 5. Execute via InferenceClient
        if not _HF_HUB_AVAILABLE or InferenceClient is None:
            return (
                "Error: 'huggingface_hub' is not installed in the environment. Please run 'pip install huggingface_hub'.",
                "",
                spec_info,
            )

        client_kwargs = {"token": token if token else None, "timeout": timeout_seconds}
        if effective_provider:
            client_kwargs["provider"] = effective_provider

        client = InferenceClient(**client_kwargs)

        last_error = None
        t_start = time.perf_counter()
        for attempt in range(max_retries + 1):
            try:
                print(
                    f"[HF-Inference] Querying model '{effective_model}' (provider: {effective_provider or 'auto'}, attempt {attempt + 1}/{max_retries + 1})..."
                )
                completion = client.chat.completions.create(
                    model=effective_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                )

                choice = completion.choices[0]
                msg = choice.message
                raw_response = getattr(msg, "content", "") or ""

                # Extract native reasoning fields from modern 2026 models (e.g. Muse, Kimi-K3, Qwen3.8)
                native_reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""

                # Extract <think> tags from content if present
                cleaned_text, thinking_trace = _extract_thinking_and_text(
                    raw_response, custom_tag=thinking_tag.strip() or "think"
                )

                # Combine native reasoning and extracted thinking
                full_thinking = (
                    native_reasoning
                    if not thinking_trace
                    else (f"{native_reasoning}\n\n{thinking_trace}" if native_reasoning else thinking_trace)
                )

                # If content was None (e.g. all max_tokens spent on reasoning), notify gracefully
                if not cleaned_text and full_thinking:
                    cleaned_text = (
                        "[Model spent entire token budget on reasoning. Increase max_tokens for full response.]"
                    )

                resp_meta: dict[str, object] = {"attempts": attempt + 1}
                usage_obj = getattr(completion, "usage", None)
                if usage_obj is not None:
                    usage_dict: dict[str, int] = {}
                    for attr in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        val = getattr(usage_obj, attr, None)
                        if isinstance(val, int):
                            usage_dict[attr] = val
                    if usage_dict:
                        resp_meta["usage"] = usage_dict

                trace_ref = record_inference_trace(
                    node_type="HFServerlessInference",
                    engine={
                        "model_id": effective_model,
                        "provider": effective_provider or "auto",
                        "endpoint": "https://router.huggingface.co",
                    },
                    config={
                        "prompt_preset": prompt_preset,
                        "output_format": output_format,
                        "ref_image_mode": ref_image_mode,
                        "temperature": float(temperature),
                        "top_p": float(top_p),
                        "max_tokens": int(max_tokens),
                    },
                    raw_prompt=prompt,
                    raw_system_prompt=system_prompt,
                    resolved_prompt=resolved_prompt,
                    resolved_system_prompt=resolved_sys,
                    spec_info=spec_info,
                    output_text=cleaned_text,
                    thinking_text=full_thinking,
                    latency_s=time.perf_counter() - t_start,
                    web_context=web_context,
                    image_urls=image_urls,
                    response_meta=resp_meta,
                )
                return (cleaned_text, full_thinking, append_trace_to_spec_info(spec_info, trace_ref))

            except Exception as e:
                last_error = e
                err_str = str(e)
                # Check for rate-limiting or server busy errors to retry
                is_transient = any(
                    code in err_str for code in ["429", "503", "504", "RateLimit", "overloaded", "sleeping"]
                )
                if attempt < max_retries and is_transient:
                    backoff_delay = (2**attempt) * 2
                    print(f"[HF-Inference] Transient error ({err_str[:120]}). Retrying in {backoff_delay}s...")
                    time.sleep(backoff_delay)
                else:
                    break

        err_msg = f"Error during Hugging Face Inference: {last_error}"
        trace_ref = record_inference_trace(
            node_type="HFServerlessInference",
            engine={
                "model_id": effective_model,
                "provider": effective_provider or "auto",
                "endpoint": "https://router.huggingface.co",
            },
            config={
                "prompt_preset": prompt_preset,
                "output_format": output_format,
                "ref_image_mode": ref_image_mode,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_tokens": int(max_tokens),
            },
            raw_prompt=prompt,
            raw_system_prompt=system_prompt,
            resolved_prompt=resolved_prompt,
            resolved_system_prompt=resolved_sys,
            spec_info=spec_info,
            output_text=err_msg,
            thinking_text="",
            latency_s=time.perf_counter() - t_start,
            web_context=web_context,
            image_urls=image_urls,
        )
        return (err_msg, "", append_trace_to_spec_info(spec_info, trace_ref))
