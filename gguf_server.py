"""One-shot GGUF llama-server runtime and configuration nodes for ComfyUI-LLM."""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

import requests

try:
    from .llm_common import (
        NODE_CATEGORY,
        build_chat_messages,
        check_comfy_interrupted,
        extract_response_meta,
        extract_thinking_and_text,
        parse_chat_completion,
        release_comfy_vram,
        tensor_to_base64_urls,
    )
    from .prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )
    from .trace_logger import append_trace_to_spec_info, record_inference_trace
except (ImportError, ValueError):
    from llm_common import (
        NODE_CATEGORY,
        build_chat_messages,
        check_comfy_interrupted,
        extract_response_meta,
        extract_thinking_and_text,
        parse_chat_completion,
        release_comfy_vram,
        tensor_to_base64_urls,
    )
    from prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )
    from trace_logger import append_trace_to_spec_info, record_inference_trace


def _llama_server_binary(custom_folder: str = "") -> str:
    """Locates the ``llama-server`` executable across config folder, env vars, and PATH."""
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"

    if custom_folder and os.path.isdir(custom_folder):
        candidate = os.path.join(custom_folder, exe_name)
        if os.path.isfile(candidate):
            return candidate

    env_path = os.environ.get("LLAMA_CPP_PATH") or os.environ.get("LLAMACPP_PATH")
    if env_path and os.path.isdir(env_path):
        candidate = os.path.join(env_path, exe_name)
        if os.path.isfile(candidate):
            return candidate

    found = shutil.which(exe_name)
    return found if found else exe_name


def _extract_thinking_and_response(text: str) -> tuple[str, str]:
    """Splits generated text into ``(thinking_trace, clean_response)`` via shared ``llm_common``."""
    clean_response, thinking_trace = extract_thinking_and_text(text)
    return thinking_trace, clean_response


class ComfyLLMServerConfig:
    """Hardware, KV cache, speculative decoding, and sampling configuration for ``llama-server``."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "llama_cpp_folder": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Folder containing llama-server executable. Leave empty to use system PATH or LLAMA_CPP_PATH env var.",
                    },
                ),
                "server_port": (
                    "INT",
                    {
                        "default": 8080,
                        "min": 1024,
                        "max": 65535,
                        "tooltip": "Port for llama-server HTTP API. Automatically increments if port is busy.",
                    },
                ),
                "n_gpu_layers": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 999,
                        "tooltip": "Number of layers to offload to GPU. -1 = all layers (recommended for CUDA).",
                    },
                ),
                "ctx_size": (
                    "INT",
                    {
                        "default": 16384,
                        "min": 0,
                        "max": 1048576,
                        "step": 1,
                        "tooltip": "Total context window size in tokens (--ctx-size). 0 = model default.",
                    },
                ),
                "n_predict": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 1048576,
                        "step": 1,
                        "tooltip": "Max tokens to generate per turn. -1 = unlimited (until EOS or context limit).",
                    },
                ),
                "reasoning_budget": (
                    "INT",
                    {
                        "default": 4096,
                        "min": -1,
                        "max": 65536,
                        "tooltip": "Thinking token budget for reasoning models. -1 = unlimited, 0 = disable thinking.",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.6,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Sampling temperature. Higher = more creative, lower = more deterministic.",
                    },
                ),
                "top_k": ("INT", {"default": 20, "min": 0, "max": 500, "tooltip": "Top-K sampling. 0 = disabled."}),
                "top_p": (
                    "FLOAT",
                    {
                        "default": 0.95,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Top-P (nucleus) sampling. 1.0 = disabled.",
                    },
                ),
                "min_p": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Min-P sampling threshold relative to top token probability.",
                    },
                ),
                "repeat_penalty": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Repetition penalty. Default 1.0 (recommended for MTP/Speculative Decoding).",
                    },
                ),
                "repeat_last_n": (
                    "INT",
                    {"default": 4096, "min": 0, "tooltip": "Tokens to consider for repetition penalty."},
                ),
                "frequency_penalty": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -2.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Frequency penalty (penalizes repeated tokens based on frequency).",
                    },
                ),
                "presence_penalty": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -2.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Presence penalty (penalizes repeated tokens if present).",
                    },
                ),
                "dry_multiplier": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 5.0,
                        "step": 0.05,
                        "tooltip": "DRY (Don't Repeat Yourself) penalty multiplier. 0 = disabled, 0.8 = standard.",
                    },
                ),
                "dry_base": (
                    "FLOAT",
                    {"default": 1.75, "min": 1.0, "max": 5.0, "step": 0.05, "tooltip": "DRY base exponential factor."},
                ),
                "dry_allowed_length": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 10,
                        "tooltip": "Allow repetition of sequences up to this length (2 = allow bigrams).",
                    },
                ),
                "dry_penalty_last_n": (
                    "INT",
                    {"default": -1, "min": -1, "tooltip": "Tokens to check for DRY. -1 = ctx_size, 0 = disabled."},
                ),
            },
            "optional": {
                "spec_type": (
                    ["none", "draft-mtp", "draft-dflash", "draft-simple"],
                    {
                        "default": "none",
                        "tooltip": "Speculative decoding mode: 'draft-mtp', 'draft-dflash', 'draft-simple', or 'none'.",
                    },
                ),
                "spec_draft_n_max": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 32,
                        "tooltip": "Draft tokens generated per speculative step (4 for MTP, 15 for DFlash).",
                    },
                ),
                "kv_cache_type": (
                    ["q4_0", "q8_0", "f16", "q4_1", "q5_0", "q5_1", "iq4_nl"],
                    {
                        "default": "q4_0",
                        "tooltip": "KV cache quantization. q4_0 saves ~50-75% VRAM for large context windows.",
                    },
                ),
                "batch_size": (
                    "INT",
                    {"default": 2048, "min": 1, "tooltip": "Prompt ingestion batch size (--batch-size)."},
                ),
                "ubatch_size": (
                    "INT",
                    {"default": 1024, "min": 1, "tooltip": "Physical micro-batch size for generation (--ubatch-size)."},
                ),
                "random_seed": (
                    "INT",
                    {"default": -1, "tooltip": "-1 = random seed each run. Positive integer = reproducible output."},
                ),
                "typical_p": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Locally typical sampling (1.0 = disabled).",
                    },
                ),
                "mirostat": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 2,
                        "tooltip": "Mirostat sampling: 0 = disabled, 1 = Mirostat 1.0, 2 = Mirostat 2.0.",
                    },
                ),
                "mirostat_tau": (
                    "FLOAT",
                    {"default": 5.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "Mirostat target entropy."},
                ),
                "mirostat_eta": (
                    "FLOAT",
                    {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Mirostat learning rate."},
                ),
            },
        }

    RETURN_TYPES = ("SERVER_CONFIG",)
    RETURN_NAMES = ("config",)
    FUNCTION = "create_config"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Configures llama-server hardware offload, quantized KV cache, batching, and sampling parameters."

    def create_config(
        self,
        llama_cpp_folder: str = "",
        server_port: int = 8080,
        n_gpu_layers: int = -1,
        ctx_size: int = 16384,
        n_predict: int = -1,
        reasoning_budget: int = 4096,
        temperature: float = 0.6,
        top_k: int = 20,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        repeat_last_n: int = 4096,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_penalty_last_n: int = -1,
        kv_cache_type: str = "q4_0",
        batch_size: int = 2048,
        ubatch_size: int = 1024,
        spec_type: str = "none",
        spec_draft_n_max: int = 4,
        random_seed: int = -1,
        typical_p: float = 1.0,
        mirostat: int = 0,
        mirostat_tau: float = 5.0,
        mirostat_eta: float = 0.1,
    ) -> tuple[dict[str, Any]]:
        config: dict[str, Any] = {
            "llama_cpp_folder": llama_cpp_folder,
            "server_port": server_port,
            "n_gpu_layers": n_gpu_layers,
            "ctx_size": ctx_size,
            "n_predict": n_predict,
            "reasoning_budget": reasoning_budget,
            "kv_cache_type": kv_cache_type,
            "batch_size": batch_size,
            "ubatch_size": ubatch_size,
            "spec_type": spec_type,
            "spec_draft_n_max": spec_draft_n_max,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "repeat_last_n": repeat_last_n,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "dry_multiplier": dry_multiplier,
            "dry_base": dry_base,
            "dry_allowed_length": dry_allowed_length,
            "dry_penalty_last_n": dry_penalty_last_n,
            "random_seed": random_seed,
            "typical_p": typical_p,
            "mirostat": mirostat,
            "mirostat_tau": mirostat_tau,
            "mirostat_eta": mirostat_eta,
        }
        return (config,)


class ComfyLLMServer:
    """One-shot GGUF ``llama-server`` inference runtime with automatic VRAM cleanup."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "gguf_model": ("MODEL", {"tooltip": "Model dict from GGUF Loader node."}),
                "config": ("SERVER_CONFIG", {"tooltip": "Server configuration from GGUF Server Config node."}),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "User prompt or query. Can be typed directly or piped from Text Input.",
                    },
                ),
            },
            "optional": {
                "system_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "System instructions to define persona and response format.",
                    },
                ),
                "image": ("IMAGE", {"tooltip": "Optional image tensor for vision-language models (requires mmproj)."}),
                "stop_string": (
                    "STRING",
                    {"default": "", "tooltip": "Optional custom stop token to halt generation early."},
                ),
                **get_prompt_preset_optional_inputs(),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "thinking", "spec_info")
    FUNCTION = "run_inference"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Launches llama-server, executes GGUF inference, parses response & thinking trace, and frees VRAM."

    @staticmethod
    def _resolve_path(model_input: Any) -> str:
        if isinstance(model_input, dict):
            return str(model_input.get("model_path") or model_input.get("path") or model_input.get("gguf_path") or "")
        return str(model_input) if model_input else ""

    @staticmethod
    def _is_port_free(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            return s.connect_ex(("127.0.0.1", port)) != 0

    def _find_free_port(self, preferred: int, search_range: int = 20) -> int:
        if self._is_port_free(preferred):
            return preferred
        for offset in range(1, search_range + 1):
            candidate = preferred + offset
            if self._is_port_free(candidate):
                return candidate
        raise RuntimeError(f"No free port found in range {preferred}-{preferred + search_range}.")

    @staticmethod
    def _kill_process(proc: subprocess.Popen[Any]) -> None:
        try:
            if sys.platform != "win32":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
            else:
                proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass

    def run_inference(
        self,
        gguf_model: Any,
        config: dict[str, Any],
        prompt: str,
        system_prompt: str = "",
        image: Any = None,
        stop_string: str = "",
        prompt_preset: str = MANUAL_PRESET_LABEL,
        output_format: str = "",
        web_context: str = "",
        ref_image_mode: str = REF_MODE_AUTO,
    ) -> tuple[str, str, str]:
        llama_cpp_folder = str(config.get("llama_cpp_folder", ""))
        server_port = int(config.get("server_port", 8080))
        n_gpu_layers = int(config.get("n_gpu_layers", -1))
        ctx_size = int(config.get("ctx_size", 16384))
        n_predict = int(config.get("n_predict", -1))

        server_process: subprocess.Popen[Any] | None = None
        stderr_log: Any = None
        spec_info = ""
        try:
            gguf_path = self._resolve_path(gguf_model)
            if not gguf_path or not os.path.exists(gguf_path):
                return (f"Error: GGUF model not found: {gguf_path}", "", "")

            mmproj_path = gguf_model.get("mmproj_path") if isinstance(gguf_model, dict) else None
            spec_draft_model_path = gguf_model.get("spec_draft_model_path") if isinstance(gguf_model, dict) else None

            server_exe = _llama_server_binary(llama_cpp_folder)
            if not os.path.isfile(server_exe):
                binary_name = os.path.basename(server_exe)
                found_in_path = shutil.which(binary_name)
                if not found_in_path:
                    return (f"Error: llama-server binary not found. Tried: '{server_exe}'.", "", "")
                server_exe = found_in_path

            server_port = self._find_free_port(server_port)

            image_data: list[str] = []
            if image is not None:
                if not mmproj_path:
                    return ("Error: Image input requires an mmproj vision projector model in GGUF Loader.", "", "")
                image_data = tensor_to_base64_urls(image)

            cmd = [
                server_exe,
                "-m",
                gguf_path,
                "--port",
                str(server_port),
                "--ctx-size",
                str(ctx_size),
                "--n-gpu-layers",
                str(n_gpu_layers),
                "--flash-attn",
                "on",
                "--batch-size",
                str(config.get("batch_size", 2048)),
                "--ubatch-size",
                str(config.get("ubatch_size", 1024)),
            ]

            kv_cache_type = str(config.get("kv_cache_type", "q4_0"))
            if kv_cache_type and kv_cache_type != "f16":
                cmd.extend(["--cache-type-k", kv_cache_type, "--cache-type-v", kv_cache_type])

            spec_type = str(config.get("spec_type", "none"))
            spec_draft_n_max = int(config.get("spec_draft_n_max", 4))
            if spec_type and spec_type != "none":
                cmd.extend(["--spec-type", spec_type, "--spec-draft-n-max", str(spec_draft_n_max)])
                if spec_draft_model_path:
                    cmd.extend(["--spec-draft-model", str(spec_draft_model_path)])

            model_dict = gguf_model if isinstance(gguf_model, dict) else {}
            use_jinja = bool(model_dict.get("use_jinja", True))
            chat_template = str(model_dict.get("chat_template", "auto"))
            custom_chat_template = str(model_dict.get("custom_chat_template", "")).strip()

            if custom_chat_template:
                cmd.append("--jinja")
                if os.path.isfile(custom_chat_template):
                    cmd.extend(["--chat-template-file", custom_chat_template])
                else:
                    cmd.extend(["--chat-template", custom_chat_template])
            else:
                if use_jinja:
                    cmd.append("--jinja")
                if chat_template != "auto":
                    cmd.extend(["--chat-template", chat_template])

            if mmproj_path and image is not None:
                cmd.extend(["--mmproj", str(mmproj_path)])

            reasoning_budget = int(config.get("reasoning_budget", 4096))
            cmd.extend(["--reasoning-format", "deepseek"])
            if reasoning_budget == 0:
                cmd.extend(["--reasoning", "off", "--reasoning-budget", "0"])
            else:
                cmd.extend(["--reasoning", "on", "--reasoning-budget", str(reasoning_budget)])

            stderr_log = tempfile.NamedTemporaryFile(mode="w", suffix=".log", prefix="comfyllm_gguf_", delete=False)  # noqa: SIM115
            print(f"[ComfyLLM] Launching llama-server on port {server_port}...")
            popen_kwargs: dict[str, Any] = {
                "stdout": subprocess.DEVNULL,
                "stderr": stderr_log,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            else:
                popen_kwargs["start_new_session"] = True

            server_process = subprocess.Popen(cmd, **popen_kwargs)

            load_timeout = 300 if mmproj_path else 120
            start_time = time.time()
            poll_interval = 0.1
            server_ready = False
            while time.time() - start_time < load_timeout:
                check_comfy_interrupted()
                if server_process.poll() is not None:
                    crash_msg = "Server crashed during startup."
                    try:
                        stderr_log.flush()
                        with open(stderr_log.name, encoding="utf-8", errors="ignore") as f:
                            tail = f.read()[-2000:]
                        if tail.strip():
                            crash_msg += f"\n--- llama-server output ---\n{tail}"
                    except Exception:
                        pass
                    return (crash_msg, "", spec_info)

                try:
                    resp = requests.get(f"http://127.0.0.1:{server_port}/health", timeout=1)
                    if resp.status_code == 200:
                        server_ready = True
                        break
                except Exception:
                    pass

                time.sleep(poll_interval)
                poll_interval = min(poll_interval * 1.5, 1.0)

            if not server_ready:
                return ("Error: Server timed out while loading model.", "", spec_info)

            resolved_prompt, resolved_sys, spec_info = resolve_prompt_for_execution(
                prompt=prompt,
                system_prompt=system_prompt,
                prompt_preset=prompt_preset,
                output_format=output_format,
                web_context=web_context,
                has_images=bool(image_data),
                image_count=len(image_data),
                ref_image_mode=ref_image_mode,
            )

            messages = build_chat_messages(resolved_prompt, system_prompt=resolved_sys, image_urls=image_data)
            payload: dict[str, Any] = {
                "messages": messages,
                "max_tokens": n_predict if n_predict > 0 else None,
                "n_predict": n_predict if n_predict > 0 else -1,
                "stop": [stop_string] if stop_string else [],
                "temperature": config.get("temperature", 0.6),
                "top_k": config.get("top_k", 20),
                "top_p": config.get("top_p", 0.95),
                "min_p": config.get("min_p", 0.0),
                "repeat_penalty": config.get("repeat_penalty", 1.0),
                "repeat_last_n": config.get("repeat_last_n", 4096),
                "frequency_penalty": config.get("frequency_penalty", 0.0),
                "presence_penalty": config.get("presence_penalty", 0.0),
            }

            dry_multiplier = float(config.get("dry_multiplier", 0.0))
            if dry_multiplier > 0:
                payload["dry_multiplier"] = dry_multiplier
                payload["dry_base"] = config.get("dry_base", 1.75)
                payload["dry_allowed_length"] = config.get("dry_allowed_length", 2)
                payload["dry_penalty_last_n"] = config.get("dry_penalty_last_n", -1)

            seed = int(config.get("random_seed", -1))
            if seed >= 0:
                payload["seed"] = seed

            typical_p = float(config.get("typical_p", 1.0))
            if typical_p < 1.0:
                payload["typical_p"] = typical_p

            mirostat = int(config.get("mirostat", 0))
            if mirostat > 0:
                payload["mirostat"] = mirostat
                payload["mirostat_tau"] = config.get("mirostat_tau", 5.0)
                payload["mirostat_eta"] = config.get("mirostat_eta", 0.1)

            endpoint = f"http://127.0.0.1:{server_port}/v1/chat/completions"
            engine_meta = {
                "model_id": os.path.basename(gguf_path),
                "mmproj": os.path.basename(str(mmproj_path)) if mmproj_path else "",
                "endpoint": endpoint,
                "ctx_size": ctx_size,
            }
            cfg_meta = {
                "prompt_preset": prompt_preset,
                "output_format": output_format,
                "ref_image_mode": ref_image_mode,
                "n_predict": n_predict,
                "temperature": config.get("temperature", 0.6),
                "top_k": config.get("top_k", 20),
                "top_p": config.get("top_p", 0.95),
                "min_p": config.get("min_p", 0.0),
                "seed": seed,
            }

            print(f"[ComfyLLM] Sending inference request to port {server_port}...")
            t_req = time.perf_counter()
            resp = requests.post(endpoint, json=payload, timeout=600)
            req_elapsed = time.perf_counter() - t_req

            if resp.status_code != 200:
                err_out = f"API Error {resp.status_code}: {resp.text}"
                trace_ref = record_inference_trace(
                    node_type="ComfyLLMServer",
                    engine=engine_meta,
                    config=cfg_meta,
                    raw_prompt=prompt,
                    raw_system_prompt=system_prompt,
                    resolved_prompt=resolved_prompt,
                    resolved_system_prompt=resolved_sys,
                    spec_info=spec_info,
                    output_text=err_out,
                    thinking_text="",
                    latency_s=req_elapsed,
                    web_context=web_context,
                    image_urls=image_data,
                    response_meta={"http_status": resp.status_code},
                )
                return (err_out, "", append_trace_to_spec_info(spec_info, trace_ref))

            result = resp.json()
            final_out, thinking = parse_chat_completion(result)
            trace_ref = record_inference_trace(
                node_type="ComfyLLMServer",
                engine=engine_meta,
                config=cfg_meta,
                raw_prompt=prompt,
                raw_system_prompt=system_prompt,
                resolved_prompt=resolved_prompt,
                resolved_system_prompt=resolved_sys,
                spec_info=spec_info,
                output_text=final_out,
                thinking_text=thinking,
                latency_s=req_elapsed,
                web_context=web_context,
                image_urls=image_data,
                response_meta=extract_response_meta(result),
            )
            return (final_out, thinking, append_trace_to_spec_info(spec_info, trace_ref))

        except Exception as e:
            return (f"Execution Error: {e}", "", spec_info)
        except BaseException:
            if server_process:
                self._kill_process(server_process)
                server_process = None
            raise
        finally:
            if server_process:
                print("[ComfyLLM] Shutting down llama-server and releasing VRAM...")
                self._kill_process(server_process)
                release_comfy_vram()
            if stderr_log:
                try:
                    stderr_log.close()
                    os.unlink(stderr_log.name)
                except Exception:
                    pass
