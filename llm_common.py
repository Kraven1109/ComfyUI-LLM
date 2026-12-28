"""Shared OpenAI chat-completions, multimodal encoding, thinking extraction, and VRAM utilities."""

from __future__ import annotations

import base64
import gc
import io
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np
from PIL import Image

APP_NAME = "ComfyUI-LLM"
NODE_CATEGORY = "🧠 ComfyUI-LLM"
USER_AGENT = "ComfyUI-LLM/1.0"

# Multi-variant thinking tag patterns — aligned with llm_proxy/engine/think_filter.py
_THINK_BLOCK_RE = re.compile(
    r"(?:<think(?:ing)?>|<thought>|<\|channel>thought|<\|thought\|>)(.*?)"
    r"(?:</think(?:ing)?>|</thought>|<channel\|>|</\|thought\|>)",
    re.DOTALL | re.IGNORECASE,
)
_THINK_OPEN_RE = re.compile(
    r"(?:<think(?:ing)?>|<thought>|<\|channel>thought|<\|thought\|>)(.*)",
    re.DOTALL | re.IGNORECASE,
)


def extract_thinking_and_text(raw_text: str, custom_tag: str = "think") -> tuple[str, str]:
    """Extracts reasoning/thinking traces and returns ``(cleaned_text, thinking_trace)``."""
    if not raw_text:
        return ("", "")

    thinks: list[str] = []

    for match in _THINK_BLOCK_RE.finditer(raw_text):
        content = match.group(1).strip()
        if content:
            thinks.append(content)

    tag = (custom_tag or "").strip()
    if tag and tag.lower() not in ("think", "thinking", "thought"):
        custom_re = re.compile(
            rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>",
            re.DOTALL | re.IGNORECASE,
        )
        for match in custom_re.finditer(raw_text):
            content = match.group(1).strip()
            if content and content not in thinks:
                thinks.append(content)
        raw_text = custom_re.sub("", raw_text)

    remainder = _THINK_BLOCK_RE.sub("", raw_text)

    unclosed = _THINK_OPEN_RE.search(remainder)
    if unclosed:
        content = unclosed.group(1).strip()
        if content:
            thinks.append(content)
        remainder = _THINK_OPEN_RE.sub("", remainder)

    cleaned_text = remainder.strip()
    thinking_trace = "\n\n---\n\n".join(thinks)

    if not cleaned_text and thinking_trace:
        cleaned_text = "[Model spent entire token budget on reasoning. Increase max_tokens for full response.]"

    return (cleaned_text, thinking_trace)


def tensor_to_pil_list(image_tensor: Any) -> list[Image.Image]:
    """Converts a PyTorch image tensor, 4D batch, or arbitrary-size list/tuple to RGB PIL Images."""
    if image_tensor is None:
        return []

    if isinstance(image_tensor, (list, tuple)):
        images: list[Image.Image] = []
        for item in image_tensor:
            images.extend(tensor_to_pil_list(item))
        return images

    if not hasattr(image_tensor, "shape"):
        return []

    if len(image_tensor.shape) == 3:
        image_tensor = image_tensor.unsqueeze(0)

    out: list[Image.Image] = []
    for i in range(image_tensor.shape[0]):
        img_np = 255.0 * image_tensor[i].cpu().numpy()
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        img_pil = Image.fromarray(img_np)
        if img_pil.mode != "RGB":
            img_pil = img_pil.convert("RGB")
        out.append(img_pil)
    return out


def tensor_to_base64_urls(image_tensor: Any, quality: int = 90) -> list[str]:
    """Converts a PyTorch image tensor, batch, or list/tuple of tensors to JPEG data URIs."""
    encoded_images: list[str] = []
    for img_pil in tensor_to_pil_list(image_tensor):
        buffer = io.BytesIO()
        img_pil.save(buffer, format="JPEG", quality=quality)
        img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
        encoded_images.append(f"data:image/jpeg;base64,{img_str}")
    return encoded_images


def build_chat_messages(
    prompt: str,
    system_prompt: str = "",
    image_urls: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Builds standard OpenAI ``messages`` array with optional system turn and multimodal images."""
    messages: list[dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    urls = image_urls or []
    if urls:
        user_content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": img_url}} for img_url in urls]
        if prompt:
            user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})
    else:
        messages.append({"role": "user", "content": prompt})

    return messages


def parse_chat_completion(
    res_json: dict[str, Any],
    thinking_tag: str = "think",
) -> tuple[str, str]:
    """Parses OpenAI ``/v1/chat/completions`` JSON into ``(cleaned_text, thinking_trace)``."""
    choices = res_json.get("choices", [])
    if not choices:
        return (f"Error: Empty choices returned from API: {json.dumps(res_json)[:300]}", "")

    msg = choices[0].get("message", {})
    raw_content = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content") or msg.get("reasoning") or ""

    cleaned_text, extracted_thinking = extract_thinking_and_text(
        str(raw_content), custom_tag=(thinking_tag or "think").strip() or "think"
    )
    if reasoning_content and extracted_thinking:
        full_thinking = f"{str(reasoning_content).strip()}\n\n{extracted_thinking}"
    else:
        full_thinking = str(reasoning_content).strip() or extracted_thinking

    out_text = cleaned_text if cleaned_text else str(raw_content).strip()
    if not out_text and full_thinking:
        out_text = (
            "[Model spent entire token budget on reasoning. Increase max_tokens or set reasoning_effort='low'/'none'.]"
        )
    return (out_text, full_thinking)


# Session cache mapping (endpoint::profile) -> extra reasoning fields rejected by that target
_UNSUPPORTED_EXTRA_FIELDS: dict[str, set[str]] = {}


def get_gpu_vram_gb() -> tuple[float, float]:
    """Returns ``(free_vram_gb, total_vram_gb)`` for the active CUDA device, else ``(0.0, 0.0)``."""
    try:
        import torch

        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
            gib = float(1024**3)
            return (round(free_bytes / gib, 2), round(total_bytes / gib, 2))
    except Exception:
        pass
    try:
        import comfy.model_management as mm  # type: ignore[import-not-found]

        dev = mm.get_torch_device()
        total_bytes = mm.get_total_memory(dev)
        if total_bytes:
            gib = float(1024**3)
            return (0.0, round(float(total_bytes) / gib, 2))
    except Exception:
        pass
    return (0.0, 0.0)


def extract_response_meta(res_json: dict[str, Any]) -> dict[str, Any]:
    """Extracts normalized token usage, KV-cache hits, finish_reason, and timings from OpenAI/llama.cpp JSON."""
    meta: dict[str, Any] = {}
    if not isinstance(res_json, dict):
        return meta

    model_resp = res_json.get("model")
    if isinstance(model_resp, str) and model_resp.strip():
        meta["response_model"] = model_resp.strip()

    choices = res_json.get("choices")
    if isinstance(choices, list) and choices:
        finish = choices[0].get("finish_reason")
        if finish is not None:
            meta["finish_reason"] = str(finish)

    usage = res_json.get("usage")
    if isinstance(usage, dict):
        norm_usage: dict[str, Any] = {}
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = usage.get(k)
            if isinstance(val, (int, float)):
                norm_usage[k] = int(val)
        prompt_details = usage.get("prompt_tokens_details")
        if isinstance(prompt_details, dict) and isinstance(prompt_details.get("cached_tokens"), (int, float)):
            norm_usage["cached_tokens"] = int(prompt_details["cached_tokens"])
        elif isinstance(usage.get("cached_tokens"), (int, float)):
            norm_usage["cached_tokens"] = int(usage["cached_tokens"])
        comp_details = usage.get("completion_tokens_details")
        if isinstance(comp_details, dict) and isinstance(comp_details.get("reasoning_tokens"), (int, float)):
            norm_usage["reasoning_tokens"] = int(comp_details["reasoning_tokens"])
        elif isinstance(usage.get("reasoning_tokens"), (int, float)):
            norm_usage["reasoning_tokens"] = int(usage["reasoning_tokens"])
        if norm_usage:
            meta["usage"] = norm_usage

    timings = res_json.get("timings")
    if isinstance(timings, dict):
        norm_timings: dict[str, Any] = {}
        for k in ("cache_n", "prompt_n", "predicted_n"):
            val = timings.get(k)
            if isinstance(val, (int, float)):
                norm_timings[k] = int(val)
        for k in ("prompt_ms", "predicted_ms", "prompt_per_second", "predicted_per_second"):
            val = timings.get(k)
            if isinstance(val, (int, float)):
                norm_timings[k] = round(float(val), 2)
        if norm_timings:
            meta["timings"] = norm_timings
            # Backfill cached_tokens if server only reported timings.cache_n
            if "cache_n" in norm_timings:
                meta.setdefault("usage", {}).setdefault("cached_tokens", norm_timings["cache_n"])

    return meta


def post_chat_completion_with_meta(
    chat_endpoint: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_seconds: int = 120,
    max_retries: int = 1,
    thinking_tag: str = "think",
    log_prefix: str = "[ComfyLLM]",
    budget_cache_key: str = "",
) -> tuple[str, str, dict[str, Any]]:
    """Executes POST ``/v1/chat/completions`` and returns ``(cleaned_text, thinking, response_meta)``."""
    req_headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    send_payload = dict(payload)
    resolved_key = budget_cache_key or f"{chat_endpoint}::{send_payload.get('model', 'default')}"
    for blocked_field in _UNSUPPORTED_EXTRA_FIELDS.get(resolved_key, ()):
        send_payload.pop(blocked_field, None)

    data = json.dumps(send_payload).encode("utf-8")
    last_error: Exception | None = None
    stripped_for_cache: set[str] = set()
    attempt = 0

    while attempt <= max_retries:
        try:
            print(
                f"{log_prefix} POST -> {chat_endpoint} "
                f"(model: {send_payload.get('model', 'default')}, attempt {attempt + 1}/{max_retries + 1})..."
            )
            t0 = time.perf_counter()
            req = urllib.request.Request(chat_endpoint, data=data, headers=req_headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
                res_json = json.loads(response.read().decode("utf-8"))
            elapsed_s = round(time.perf_counter() - t0, 3)
            if stripped_for_cache:
                _UNSUPPORTED_EXTRA_FIELDS.setdefault(resolved_key, set()).update(stripped_for_cache)
                print(f"{log_prefix} Cached '{resolved_key}' unsupported fields: {sorted(stripped_for_cache)}.")
            text_out, think_out = parse_chat_completion(res_json, thinking_tag=thinking_tag)
            meta = extract_response_meta(res_json)
            meta["http_latency_s"] = elapsed_s
            meta["attempts"] = attempt + 1
            if stripped_for_cache:
                meta["dropped_fields"] = sorted(stripped_for_cache)
            return (text_out, think_out, meta)
        except urllib.error.HTTPError as he:
            last_error = he
            err_body = he.read().decode("utf-8", errors="replace")
            print(f"{log_prefix} HTTP Error {he.code}: {err_body[:160]}")
            if he.code in (400, 422):
                err_lower = err_body.lower()
                drop_field: str | None = None
                if "reasoning_effort" in send_payload and "reasoning_effort" in err_lower:
                    drop_field = "reasoning_effort"
                elif "reasoning_budget_tokens" in send_payload:
                    drop_field = "reasoning_budget_tokens"
                elif "reasoning_effort" in send_payload:
                    drop_field = "reasoning_effort"

                if drop_field is not None:
                    print(f"{log_prefix} Endpoint rejected '{drop_field}' (HTTP {he.code}); retrying without it...")
                    send_payload.pop(drop_field, None)
                    stripped_for_cache.add(drop_field)
                    data = json.dumps(send_payload).encode("utf-8")
                    continue
            if he.code in (429, 502, 503, 504) and attempt < max_retries:
                delay = (2**attempt) * 2
                attempt += 1
                time.sleep(delay)
                continue
            return (f"HTTP Error {he.code}: {err_body}", "", {"http_status": he.code, "attempts": attempt + 1})
        except Exception as exc:
            last_error = exc
            print(f"{log_prefix} Network error: {exc}")
            if attempt < max_retries:
                delay = (2**attempt) * 2
                attempt += 1
                time.sleep(delay)
            else:
                break

    return (f"Error connecting to API ({chat_endpoint}): {last_error}", "", {"attempts": attempt + 1})


def post_chat_completion(
    chat_endpoint: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_seconds: int = 120,
    max_retries: int = 1,
    thinking_tag: str = "think",
    log_prefix: str = "[ComfyLLM]",
    budget_cache_key: str = "",
    out_meta: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Executes POST ``/v1/chat/completions`` with auto-fallback for extra reasoning fields & retry backoff."""
    text_out, think_out, meta = post_chat_completion_with_meta(
        chat_endpoint,
        payload,
        headers=headers,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        thinking_tag=thinking_tag,
        log_prefix=log_prefix,
        budget_cache_key=budget_cache_key,
    )
    if out_meta is not None and meta:
        out_meta.update(meta)
    return (text_out, think_out)


def strip_jsonc(text: str) -> str:
    """Strips ``//`` line comments, ``/* */`` block comments, and trailing commas outside strings."""
    pattern = re.compile(r'("(?:\\.|[^"\\])*")|(/\*[\s\S]*?\*/|//[^\r\n]*)')
    no_comments = pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", text)
    return re.sub(r",(\s*[}\]])", r"\1", no_comments)


def unload_comfy_vram(*, unload_models: bool = True) -> None:
    """Flushes ComfyUI loaded models (when enabled) and GPU/Python memory caches."""
    if unload_models:
        try:
            import comfy.model_management as mm  # type: ignore[import-not-found]

            mm.unload_all_models()
            mm.soft_empty_cache()
        except Exception:
            pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        import comfy.model_management as mm  # type: ignore[import-not-found]

        mm.soft_empty_cache()
    except Exception:
        pass


def release_comfy_vram() -> None:
    """Best-effort host/GPU cache flush after terminating an external LLM server."""
    unload_comfy_vram(unload_models=False)


def check_comfy_interrupted() -> None:
    """Propagates ComfyUI user Cancel interruptions when running inside ComfyUI."""
    try:
        import comfy.model_management as mm  # type: ignore[import-not-found]

        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass
