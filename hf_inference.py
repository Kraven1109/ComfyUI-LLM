"""
HuggingFace Vision-Language Inference for ComfyUI-LLM

Runs inference using HuggingFace VL models (Qwen2-VL, Step3-VL, Phi-4, etc.)
Smart caching: Keep model in VRAM across runs, only unload when changing models.
"""

import gc
import os
import tempfile
import threading
import time
from typing import Any

import torch
from PIL import Image

try:
    from .llm_common import NODE_CATEGORY, extract_thinking_and_text, tensor_to_pil_list
    from .trace_logger import append_trace_to_spec_info, record_inference_trace
except (ImportError, ValueError):
    from llm_common import NODE_CATEGORY, extract_thinking_and_text, tensor_to_pil_list
    from trace_logger import append_trace_to_spec_info, record_inference_trace

try:
    from .prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )
except (ImportError, ValueError):
    from prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )

try:
    import folder_paths  # type: ignore[import-not-found]
except ImportError:

    class _MockFolderPaths:
        models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "models"))
        output_directory = os.path.abspath(os.path.join(os.path.dirname(__file__), "output"))

    folder_paths = _MockFolderPaths()


# Global model cache for smart persistence with thread synchronization
_HF_CACHE_LOCK = threading.Lock()

_HF_MODEL_CACHE: dict[str, Any] = {
    "model": None,
    "processor": None,
    "cache_key": None,
}


def _make_hf_cache_key(model_info: dict) -> str:
    """Generates a compound cache key considering model_id, quantization, and dtype."""
    m_id = str(model_info.get("model_id", "unknown"))
    quant = str(model_info.get("quantization", "none"))
    dtype = str(model_info.get("dtype", "auto"))
    return f"{m_id}::{quant}::{dtype}"


def _get_cached_model(model_info, processor_info):
    """Get model from cache or from input dict. Thread-safe."""
    global _HF_MODEL_CACHE
    cache_key = _make_hf_cache_key(model_info)

    with _HF_CACHE_LOCK:
        if _HF_MODEL_CACHE["model"] is not None and _HF_MODEL_CACHE["cache_key"] == cache_key:
            print(f"[HFInference] Reusing cached model: {cache_key}")
            return _HF_MODEL_CACHE["model"], _HF_MODEL_CACHE["processor"]

        if "model" in model_info and model_info["model"] is not None:
            hf_model = model_info["model"]
            hf_processor = processor_info.get("processor")

            _HF_MODEL_CACHE["model"] = hf_model
            _HF_MODEL_CACHE["processor"] = hf_processor
            _HF_MODEL_CACHE["cache_key"] = cache_key
            print(f"[HFInference] Cached model: {cache_key}")

            return hf_model, hf_processor

    return None, None


def _unload_cached_model():
    """Unload model from global cache to free VRAM. Thread-safe."""
    global _HF_MODEL_CACHE

    with _HF_CACHE_LOCK:
        if _HF_MODEL_CACHE["model"] is not None:
            key = _HF_MODEL_CACHE["cache_key"]
            print(f"[HFInference] Unloading cached model: {key}")

            _HF_MODEL_CACHE["model"] = None
            _HF_MODEL_CACHE["processor"] = None
            _HF_MODEL_CACHE["cache_key"] = None

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print("[HFInference] Model unloaded, VRAM freed")
            return True
    return False


class HFVLInference:
    """Run inference with HuggingFace Vision-Language models.

    Supports multimodal input (images + text) for vision-language models.
    Uses smart caching: model stays in VRAM across runs until explicitly unloaded.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("HF_MODEL", {"tooltip": "HuggingFace model from HFModelLoader"}),
                "processor": ("HF_PROCESSOR", {"tooltip": "Processor from HFModelLoader"}),
                "prompt": (
                    "STRING",
                    {
                        "default": "Describe this image in detail.",
                        "multiline": True,
                        "tooltip": "User prompt for the model",
                    },
                ),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Image input (ComfyUI IMAGE tensor)"}),
                "system_prompt": (
                    "STRING",
                    {
                        "default": "You are a helpful assistant.",
                        "multiline": True,
                        "tooltip": "System prompt to set model behavior",
                    },
                ),
                "max_new_tokens": (
                    "INT",
                    {"default": 1024, "min": 1, "max": 8192, "tooltip": "Maximum number of tokens to generate"},
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.7,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Sampling temperature. 0 = deterministic, higher = more creative",
                    },
                ),
                "top_p": (
                    "FLOAT",
                    {
                        "default": 0.95,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Nucleus sampling threshold (recommended: 0.95 for VL models)",
                    },
                ),
                "min_p": (
                    "FLOAT",
                    {
                        "default": 0.05,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Min-p sampling. Scales based on top token probability. More intelligent than top_p.",
                    },
                ),
                "top_k": (
                    "INT",
                    {
                        "default": 20,
                        "min": 0,
                        "tooltip": "Top-k sampling. 0 = disabled. Recommended: 20 for VL models.",
                    },
                ),
                "repetition_penalty": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Penalty for repeating tokens. 1.0 = no penalty. Keep at 1.0 for JSON generation!",
                    },
                ),
                "do_sample": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Use sampling. False = greedy decoding (deterministic, recommended for VL tasks)",
                    },
                ),
                "strip_thinking": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Strip thinking/reasoning tags from output. Some models include <think>...</think> reasoning.",
                    },
                ),
                "text_input": ("STRING", {"forceInput": True, "tooltip": "Additional text input from other nodes"}),
                "auto_unload": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Auto-unload model after inference to free VRAM. Recommended for one-shot workflows.",
                    },
                ),
                **get_prompt_preset_optional_inputs(),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "spec_info")
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = """Vision-Language inference with HuggingFace models.

🔗 **Inputs:**
• model/processor: From HFModelLoader
• prompt: Your text prompt
• image: Optional image for VL models

⚡ **Generation params:**
• temperature: Creativity (0=deterministic)
• top_p/top_k: Sampling diversity
• max_new_tokens: Output length limit

💡 **Tips:**
• For image description: Connect image + describe prompt
• For text-only: Leave image disconnected
• Use do_sample=False for deterministic output"""

    def _tensor_to_pils(self, image_tensor) -> list[Image.Image]:
        """Convert single tensor, 4D batch, or arbitrary-size ComfyLLMImageBatch list to RGB PIL images."""
        return tensor_to_pil_list(image_tensor)

    def _tensor_to_pil(self, image_tensor) -> Image.Image:
        """Convert first image in tensor/batch to PIL Image."""
        pils = self._tensor_to_pils(image_tensor)
        if not pils:
            raise ValueError("Empty image tensor supplied to HFVLInference.")
        return pils[0]

    def _strip_thinking_tags(self, text: str) -> str:
        """Strip reasoning tags and unclosed thinking traces using shared llm_common extractor."""
        clean_text, _thinking = extract_thinking_and_text(text)
        return clean_text if clean_text else str(text).strip()

    def generate(
        self,
        model,
        processor,
        prompt,
        image=None,
        system_prompt="You are a helpful assistant.",
        max_new_tokens=1024,
        temperature=0.7,
        top_p=0.95,
        min_p=0.05,
        top_k=20,
        repetition_penalty=1.0,
        do_sample=False,
        strip_thinking=True,
        text_input=None,
        auto_unload=True,
        prompt_preset=MANUAL_PRESET_LABEL,
        output_format="",
        web_context="",
        ref_image_mode=REF_MODE_AUTO,
    ):
        # Get model from cache or input (handles ComfyUI dict reuse)
        hf_model, hf_processor = _get_cached_model(model, processor)

        if hf_model is None or hf_processor is None:
            return ("Error: Invalid model. Please connect HFModelLoader output or re-run the loader node.", "")

        model_id = model.get("model_id", _HF_MODEL_CACHE.get("model_id", "unknown"))

        # Combine prompts
        raw_combined_prompt = prompt
        if text_input:
            if raw_combined_prompt:
                raw_combined_prompt = f"{raw_combined_prompt}\n{text_input}"
            else:
                raw_combined_prompt = text_input

        # Prepare one or many images upfront so prompt_architect receives exact image_count
        pil_images = self._tensor_to_pils(image) if image is not None else []
        final_prompt, resolved_system_prompt, spec_info = resolve_prompt_for_execution(
            prompt=raw_combined_prompt or "",
            system_prompt=system_prompt,
            prompt_preset=prompt_preset,
            output_format=output_format,
            web_context=web_context,
            has_images=bool(pil_images),
            image_count=len(pil_images),
            ref_image_mode=ref_image_mode,
        )

        temp_image_paths: list[str] = []
        t_start = time.perf_counter()
        try:
            print(f"[HFInference] Running inference with {model_id}")

            # Check if this is a Step3-VL or Huihui model (needs special file-path handling)
            is_step3_model = "step3" in model_id.lower() or "huihui" in model_id.lower()

            if pil_images:
                print(f"[HFInference] Loaded {len(pil_images)} image(s): {[im.size for im in pil_images]}")
                if is_step3_model:
                    for pil_img in pil_images:
                        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
                            temp_path = temp_file.name
                        pil_img.save(temp_path)
                        temp_image_paths.append(temp_path)

            # Prepare messages in chat format
            messages = []

            # Note: Step3-VL doesn't use system prompt in the same way
            if resolved_system_prompt and not is_step3_model:
                messages.append({"role": "system", "content": resolved_system_prompt})

            # Prepare user message content
            user_content = []
            if pil_images:
                if is_step3_model and temp_image_paths:
                    for img_path in temp_image_paths:
                        user_content.append({"type": "image", "image": img_path})
                else:
                    for pil_img in pil_images:
                        user_content.append({"type": "image", "image": pil_img})

            # Add text
            user_content.append({"type": "text", "text": final_prompt})

            messages.append({"role": "user", "content": user_content})

            # Apply chat template
            print("[HFInference] Applying chat template...")

            # For models that use apply_chat_template (Qwen, Llava, Huihui, etc.)
            if hasattr(hf_processor, "apply_chat_template"):
                try:
                    # Try tokenize=True first (for models like Huihui/Step3-VL)
                    try:
                        inputs = hf_processor.apply_chat_template(
                            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
                        )
                        print("[HFInference] Using direct tokenization (tokenize=True)")
                    except (TypeError, AttributeError):
                        # Fallback to tokenize=False for models that don't support it
                        text = hf_processor.apply_chat_template(
                            messages,
                            add_generation_prompt=True,
                            tokenize=False,
                        )
                        if pil_images:
                            inputs = hf_processor(
                                text=[text],
                                images=pil_images,
                                return_tensors="pt",
                                padding=True,
                            )
                        else:
                            inputs = hf_processor(
                                text=[text],
                                return_tensors="pt",
                                padding=True,
                            )
                        print("[HFInference] Using two-step processing (tokenize=False)")

                except Exception as e:
                    print(f"[HFInference] apply_chat_template failed: {e}, using fallback")
                    if pil_images:
                        inputs = hf_processor(
                            text=final_prompt,
                            images=pil_images,
                            return_tensors="pt",
                        )
                    else:
                        inputs = hf_processor(
                            text=final_prompt,
                            return_tensors="pt",
                        )
            else:
                # Fallback for models without chat template (custom models)
                print("[HFInference] Using direct text processing (no chat template)")
                if pil_images:
                    try:
                        inputs = hf_processor(
                            text=final_prompt,
                            images=pil_images,
                            return_tensors="pt",
                        )
                    except Exception:
                        inputs = hf_processor(
                            final_prompt,
                            pil_images,
                            return_tensors="pt",
                        )
                else:
                    inputs = hf_processor(
                        text=final_prompt,
                        return_tensors="pt",
                    )

            # Move to device
            device = hf_model.device if hasattr(hf_model, "device") else "cuda"
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

            # Generation config - following model card recommendations
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
            }

            # Set pad and eos token ids
            if hasattr(hf_processor, "tokenizer"):
                gen_kwargs["pad_token_id"] = hf_processor.tokenizer.pad_token_id
                gen_kwargs["eos_token_id"] = hf_processor.tokenizer.eos_token_id

            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                gen_kwargs["min_p"] = min_p
                if top_k > 0:
                    gen_kwargs["top_k"] = top_k
                if repetition_penalty != 1.0:
                    gen_kwargs["repetition_penalty"] = repetition_penalty

            # Generate
            print("[HFInference] Generating...")
            with torch.inference_mode():
                outputs = hf_model.generate(**inputs, **gen_kwargs)

            # Decode - skip input tokens
            input_len = inputs.get("input_ids", inputs.get("input_token_ids", [[]])).shape[1]
            generated_ids = outputs[:, input_len:]

            # Decode
            if hasattr(hf_processor, "batch_decode"):
                result = hf_processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )[0]
            else:
                result = hf_processor.tokenizer.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )[0]

            # Strip thinking/reasoning tags if requested
            thinking_trace = ""
            if strip_thinking:
                clean_res, thinking_trace = extract_thinking_and_text(result)
                result = clean_res if clean_res else str(result).strip()

            out_final = result.strip()
            print(f"[HFInference] Generated {len(out_final)} characters")
            trace_ref = record_inference_trace(
                node_type="HFVLInference",
                engine={"model_id": str(model_id), "backend": "transformers"},
                config={
                    "prompt_preset": prompt_preset,
                    "output_format": output_format,
                    "ref_image_mode": ref_image_mode,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": bool(do_sample),
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "min_p": float(min_p),
                    "top_k": int(top_k),
                    "repetition_penalty": float(repetition_penalty),
                },
                raw_prompt=str(raw_combined_prompt or ""),
                raw_system_prompt=str(system_prompt or ""),
                resolved_prompt=final_prompt,
                resolved_system_prompt=resolved_system_prompt,
                spec_info=spec_info,
                output_text=out_final,
                thinking_text=thinking_trace,
                latency_s=time.perf_counter() - t_start,
                web_context=web_context,
                pil_images=pil_images,
                response_meta={
                    "usage": {
                        "prompt_tokens": int(input_len),
                        "completion_tokens": int(generated_ids.shape[1]),
                    }
                },
            )
            return (out_final, append_trace_to_spec_info(spec_info, trace_ref))

        except Exception as e:
            import traceback

            traceback.print_exc()
            err_msg = f"Error during inference: {str(e)}"
            trace_ref = record_inference_trace(
                node_type="HFVLInference",
                engine={"model_id": str(model_id), "backend": "transformers"},
                config={
                    "prompt_preset": prompt_preset,
                    "output_format": output_format,
                    "ref_image_mode": ref_image_mode,
                    "max_new_tokens": int(max_new_tokens),
                },
                raw_prompt=str(raw_combined_prompt or ""),
                raw_system_prompt=str(system_prompt or ""),
                resolved_prompt=final_prompt,
                resolved_system_prompt=resolved_system_prompt,
                spec_info=spec_info,
                output_text=err_msg,
                thinking_text="",
                latency_s=time.perf_counter() - t_start,
                web_context=web_context,
                pil_images=pil_images,
            )
            return (err_msg, append_trace_to_spec_info(spec_info, trace_ref))

        finally:
            # Clean up temp image files if created
            for temp_path in temp_image_paths:
                try:
                    os.unlink(temp_path)
                    print(f"[HFInference] Cleaned up temp image: {temp_path}")
                except Exception:
                    pass

            # Auto-unload model to free VRAM (one-shot approach)
            if auto_unload:
                _unload_cached_model()


class HFTextInference:
    """Run text-only inference with HuggingFace models.

    Simplified node for text-only generation without image input.
    Uses the same models but skips vision processing for faster text generation.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("HF_MODEL", {}),
                "processor": ("HF_PROCESSOR", {}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "system_prompt": ("STRING", {"default": "You are a helpful assistant.", "multiline": True}),
                "max_new_tokens": ("INT", {"default": 512, "min": 1, "max": 4096}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.1}),
                "text_input": ("STRING", {"forceInput": True}),
                **get_prompt_preset_optional_inputs(),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "spec_info")
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Text-only inference with HuggingFace models. Faster than VL node when no image is needed."

    def generate(
        self,
        model,
        processor,
        prompt,
        system_prompt="You are a helpful assistant.",
        max_new_tokens=512,
        temperature=0.7,
        text_input=None,
        prompt_preset=MANUAL_PRESET_LABEL,
        output_format="",
        web_context="",
        ref_image_mode=REF_MODE_AUTO,
    ):
        # Reuse HFVLInference logic without image
        vl = HFVLInference()
        return vl.generate(
            model=model,
            processor=processor,
            prompt=prompt,
            image=None,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            text_input=text_input,
            prompt_preset=prompt_preset,
            output_format=output_format,
            web_context=web_context,
            ref_image_mode=ref_image_mode,
        )
