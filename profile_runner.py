"""Standalone Multi-Engine Profile Runner for ComfyUI-LLM.

Reads independent host configuration from ``configs/config.jsonc`` (fallback
``configs/config.example.jsonc``) and engine profiles from ``configs/profiles.jsonc``
(fallback ``configs/profiles.example.jsonc``). Contains zero coupling to any
external launcher repository or hardcoded machine-specific paths.
"""

from __future__ import annotations

import atexit
import copy
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from .batch_prompts import BATCH_MODES, apply_batch_prompt_instruction, normalize_batch_json_output
    from .llm_common import (
        NODE_CATEGORY,
        USER_AGENT,
        build_chat_messages,
        check_comfy_interrupted,
        get_gpu_vram_gb,
        post_chat_completion,
        release_comfy_vram,
        strip_jsonc,
        tensor_to_base64_urls,
        unload_comfy_vram,
    )
    from .prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )
    from .secrets_manager import get_secret, save_secret
    from .trace_logger import append_trace_to_spec_info, record_inference_trace
except (ImportError, ValueError):
    from batch_prompts import BATCH_MODES, apply_batch_prompt_instruction, normalize_batch_json_output
    from llm_common import (
        NODE_CATEGORY,
        USER_AGENT,
        build_chat_messages,
        check_comfy_interrupted,
        get_gpu_vram_gb,
        post_chat_completion,
        release_comfy_vram,
        strip_jsonc,
        tensor_to_base64_urls,
        unload_comfy_vram,
    )
    from prompt_architect import (
        MANUAL_PRESET_LABEL,
        REF_MODE_AUTO,
        get_prompt_preset_optional_inputs,
        resolve_prompt_for_execution,
    )
    from secrets_manager import get_secret, save_secret
    from trace_logger import append_trace_to_spec_info, record_inference_trace

_PKG_DIR = Path(__file__).resolve().parent
_CONFIGS_DIR = _PKG_DIR / "configs"
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")

EXECUTION_MODES = [
    "one_shot (Auto-Boot & Free VRAM)",
    "reuse_if_online",
    "keep_alive",
]

REASONING_EFFORTS = ["auto", "none", "low", "medium", "high"]

_REASONING_EFFORT_RATIOS: dict[str, float] = {
    "none": 0.0,
    "low": 0.20,
    "auto": 0.40,
    "medium": 0.40,
    "high": 0.60,
}
_CTX_STEP_LADDER: tuple[int, ...] = (8192, 16384, 32768, 49152, 65536, 98304, 131072, 163840)
_CTX_OVERRIDE_FLAGS: tuple[str, ...] = ("--ctx-size", "-c", "--max-context", "--kv-capacity")
_HYBRID_KV_FLAGS: tuple[str, ...] = ("--host-kv-mib", "--conversation-cache-mib", "--vram-reserve-mib")

_DEFAULT_PROFILES: list[dict[str, Any]] = [
    {
        "id": "local-openai-8080",
        "name": "Local OpenAI / llama-server (127.0.0.1:8080) [Vision]",
        "mode": "openai_endpoint",
        "vision": True,
        "host": "127.0.0.1",
        "port": 8080,
        "base_url": "http://127.0.0.1:8080/v1",
        "model": "auto",
        "ready_path": "/v1/models",
        "sampling_repeat_key": "repetition_penalty",
        "enabled": True,
    },
    {
        "id": "ollama-local-11434",
        "name": "Ollama Local (127.0.0.1:11434) [Vision]",
        "mode": "openai_endpoint",
        "vision": True,
        "host": "127.0.0.1",
        "port": 11434,
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "auto",
        "ready_path": "/v1/models",
        "sampling_repeat_key": "repetition_penalty",
        "enabled": True,
    },
]

# Global registry of spawned headless servers for guaranteed cleanup on ComfyUI exit
_MANAGED_CHILDREN: dict[int, tuple[subprocess.Popen[Any], int, str]] = {}
_ATEXIT_REGISTERED = False


@dataclass
class RunnerProfile:
    """Resolved profile configuration ready for execution."""

    id: str
    name: str
    mode: str  # "spawn_server" | "openai_endpoint"
    vision: bool = True
    host: str = "127.0.0.1"
    port: int = 8080
    base_url: str = ""
    model: str = "auto"
    ready_path: str = "/v1/models"
    sampling_repeat_key: str = "repetition_penalty"
    command: list[str] = field(default_factory=list)
    required_files: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str = ""
    temp_json_config: dict[str, Any] | None = None
    api_key_env: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def _read_jsonc_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(strip_jsonc(path.read_text(encoding="utf-8")))
        return parsed if isinstance(parsed, dict) else {}
    except Exception as exc:
        print(f"[ComfyLLMProfileRunner] Warning: Failed parsing {path.name}: {exc}")
        return {}


def load_host_config() -> dict[str, Any]:
    """Loads ``configs/config.jsonc`` (falling back to ``configs/config.example.jsonc``)."""
    example = _read_jsonc_file(_CONFIGS_DIR / "config.example.jsonc")
    local = _read_jsonc_file(_CONFIGS_DIR / "config.jsonc")
    if not local:
        return example
    merged = copy.deepcopy(example)
    for k, v in local.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _build_vars_map(
    host_cfg: dict[str, Any],
    *,
    host_override: str = "",
    port_override: int = 0,
    temp_config_path: str = "",
    ctx_size_override: int | None = None,
) -> dict[str, Any]:
    """Builds OS-aware variable table supporting multi-pass placeholder expansion."""
    vars_map: dict[str, Any] = {}
    server_cfg = host_cfg.get("server") or {}
    for k, v in server_cfg.items():
        vars_map[str(k)] = str(v)

    os_key = "windows" if sys.platform == "win32" else "linux"
    os_vars = (host_cfg.get("vars") or {}).get(os_key) or {}
    for k, v in os_vars.items():
        vars_map[str(k)] = str(v)

    vars_map.setdefault("HOST", "127.0.0.1")
    vars_map.setdefault("PORT", "8080")
    vars_map.setdefault("THREADS", str(os.cpu_count() or 8))
    vars_map.setdefault("PYTHON", sys.executable)

    if host_override.strip():
        vars_map["HOST"] = host_override.strip()
    if port_override and port_override > 0:
        vars_map["PORT"] = str(int(port_override))
    if ctx_size_override and ctx_size_override > 0:
        vars_map["CTX_SIZE"] = str(int(ctx_size_override))

    if temp_config_path:
        vars_map["TEMP_CONFIG_PATH"] = temp_config_path

    # Multi-pass substitution so nested vars like "{LLAMA_BIN_DIR}/llama-server" resolve cleanly
    for _ in range(4):
        changed = False
        for k, val in list(vars_map.items()):
            if not isinstance(val, str):
                continue
            new_val = _substitute_str(val, vars_map, expand_user=True)
            if new_val != val:
                vars_map[k] = new_val
                changed = True
        if not changed:
            break

    try:
        vars_map["PORT_INT"] = int(str(vars_map["PORT"]))
    except ValueError:
        vars_map["PORT_INT"] = 8080
    if ctx_size_override and ctx_size_override > 0:
        vars_map["CTX_SIZE_INT"] = int(ctx_size_override)
    return vars_map


def _substitute_str(text: str, vars_map: dict[str, Any], *, expand_user: bool = False) -> str:
    def _repl(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in vars_map:
            return str(vars_map[key])
        if key in os.environ:
            return os.environ[key]
        return match.group(0)

    out = _PLACEHOLDER_RE.sub(_repl, text)
    if expand_user and out.startswith("~"):
        out = str(Path(out).expanduser())
    return out


def _substitute_value(val: Any, vars_map: dict[str, Any]) -> Any:
    """Recursively substitutes placeholders; preserves int for '{PORT_INT}' / '{CTX_SIZE_INT}'."""
    if isinstance(val, str):
        exact = _PLACEHOLDER_RE.fullmatch(val.strip())
        if exact and exact.group(1) in ("PORT_INT", "CTX_SIZE_INT") and exact.group(1) in vars_map:
            return int(vars_map[exact.group(1)])
        return _substitute_str(val, vars_map, expand_user=True)
    if isinstance(val, list):
        return [_substitute_value(item, vars_map) for item in val]
    if isinstance(val, dict):
        return {k: _substitute_value(v, vars_map) for k, v in val.items()}
    return val


def load_profiles_catalog() -> list[RunnerProfile]:
    """Loads enabled profiles from ``configs/profiles.jsonc`` (or example/built-in fallback)."""
    local_path = _CONFIGS_DIR / "profiles.jsonc"
    example_path = _CONFIGS_DIR / "profiles.example.jsonc"

    raw_data = _read_jsonc_file(local_path) if local_path.is_file() else _read_jsonc_file(example_path)
    raw_profiles = raw_data.get("profiles") if isinstance(raw_data.get("profiles"), list) else None
    if not raw_profiles:
        raw_profiles = _DEFAULT_PROFILES

    host_cfg = load_host_config()
    base_vars = _build_vars_map(host_cfg)

    profiles: list[RunnerProfile] = []
    for idx, entry in enumerate(raw_profiles):
        if not isinstance(entry, dict) or entry.get("enabled") is False:
            continue
        pid = str(entry.get("id") or f"profile-{idx + 1}").strip()
        name = str(entry.get("name") or pid).strip()
        mode = str(entry.get("mode") or "openai_endpoint").strip()
        resolved_port = _substitute_value(entry.get("port", base_vars["PORT_INT"]), base_vars)
        try:
            port_int = int(resolved_port)
        except (TypeError, ValueError):
            port_int = 8080

        profiles.append(
            RunnerProfile(
                id=pid,
                name=name,
                mode=mode,
                vision=bool(entry.get("vision", True)),
                host=str(_substitute_value(entry.get("host", base_vars["HOST"]), base_vars)),
                port=port_int,
                base_url=str(_substitute_value(entry.get("base_url", ""), base_vars)),
                model=str(entry.get("model") or "auto"),
                ready_path=str(entry.get("ready_path") or ("/health" if mode == "spawn_server" else "/v1/models")),
                sampling_repeat_key=str(entry.get("sampling_repeat_key") or "repetition_penalty"),
                command=[str(c) for c in (entry.get("command") or [])],
                required_files=[str(f) for f in (entry.get("required_files") or [])],
                env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
                cwd=str(entry.get("cwd") or ""),
                temp_json_config=copy.deepcopy(entry.get("temp_json_config"))
                if isinstance(entry.get("temp_json_config"), dict)
                else None,
                api_key_env=str(entry.get("api_key_env") or ""),
                raw=copy.deepcopy(entry),
            )
        )
    return profiles or [
        RunnerProfile(
            id=str(p["id"]),
            name=str(p["name"]),
            mode=str(p["mode"]),
            vision=bool(p["vision"]),
            host=str(p["host"]),
            port=int(p["port"]),
            base_url=str(p["base_url"]),
            model=str(p["model"]),
            ready_path=str(p["ready_path"]),
            sampling_repeat_key=str(p["sampling_repeat_key"]),
            raw=copy.deepcopy(p),
        )
        for p in _DEFAULT_PROFILES
    ]


def list_profile_labels() -> list[str]:
    """Returns dropdown labels for ComfyUI."""
    return [p.name for p in load_profiles_catalog()]


def resolve_profile(
    profiles: list[RunnerProfile],
    profile_name: str,
    profile_override: str = "",
) -> RunnerProfile:
    """Resolves a profile by override ID/URL, exact profile name, or ID match."""
    override = (profile_override or "").strip()
    if override:
        if override.startswith(("http://", "https://")):
            parsed = urllib.parse.urlparse(override)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            base_v1 = override.rstrip("/")
            if not base_v1.endswith("/v1"):
                base_v1 = f"{base_v1}/v1"
            return RunnerProfile(
                id="custom-url-override",
                name=f"Endpoint ({override})",
                mode="openai_endpoint",
                vision=True,
                host=host,
                port=port,
                base_url=base_v1,
                ready_path="/v1/models",
            )
        for prof in profiles:
            if prof.id == override or prof.name == override:
                return copy.deepcopy(prof)
        raise ValueError(
            f"Unknown profile_override '{override}'. Provide a configured profile 'id' or an http(s):// URL."
        )

    for prof in profiles:
        if prof.name == profile_name or prof.id == profile_name:
            return copy.deepcopy(prof)
    raise ValueError(f"Profile '{profile_name}' not found in configs/profiles.jsonc.")


def _state_file(port: int) -> Path:
    return Path(tempfile.gettempdir()) / f"comfyllama_runner_port_{port}.json"


def read_active_profile(port: int) -> dict[str, Any] | None:
    sf = _state_file(port)
    if not sf.is_file():
        return None
    try:
        data = json.loads(sf.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def record_active_profile(port: int, prof: RunnerProfile, *, ctx_size: int | None = None) -> None:
    try:
        payload: dict[str, Any] = {
            "id": prof.id,
            "name": prof.name,
            "port": port,
            "launched_at": time.time(),
        }
        if ctx_size and ctx_size > 0:
            payload["ctx_size"] = int(ctx_size)
        _state_file(port).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass


def clear_active_profile(port: int) -> None:
    try:
        _state_file(port).unlink(missing_ok=True)
    except OSError:
        pass


def _http_get_json(url: str, timeout: float = 2.0) -> tuple[int, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-LLama-Runner/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return resp.status, json.loads(raw)
        except json.JSONDecodeError:
            return resp.status, raw


def is_endpoint_ready(base_origin: str, ready_path: str, timeout: float = 1.5) -> bool:
    path = ready_path if ready_path.startswith("/") else f"/{ready_path}"
    try:
        status, _ = _http_get_json(f"{base_origin}{path}", timeout=timeout)
        return status == 200
    except Exception:
        return False


def detect_loaded_model_id(base_v1: str, configured_model: str = "auto") -> str:
    if configured_model and configured_model not in ("auto", "default"):
        return configured_model
    try:
        status, body = _http_get_json(f"{base_v1.rstrip('/')}/models", timeout=2.0)
        if status == 200 and isinstance(body, dict):
            data = body.get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                return str(data[0]["id"])
    except Exception:
        pass
    return "default"


def _listener_pid(port: int) -> int | None:
    try:
        if sys.platform == "win32":
            out = subprocess.run(
                ["netstat", "-ano", "-p", "tcp"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            m = re.search(rf":{port}\s+\S+\s+LISTENING\s+(\d+)", out)
            return int(m.group(1)) if m else None
        if shutil.which("lsof"):
            out = subprocess.run(
                ["lsof", "-ti", f":{port}", "-sTCP:LISTEN"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.split()
            if out:
                return int(out[0])
        if shutil.which("ss"):
            out = subprocess.run(
                ["ss", "-tlpn", f"sport = :{port}"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            m = re.search(r"pid=(\d+)", out)
            return int(m.group(1)) if m else None
    except Exception:
        pass
    return None


def _kill_pid(pid: int, *, force: bool = False) -> None:
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=8,
            )
        else:
            sig = signal.SIGKILL if force else signal.SIGTERM
            os.kill(pid, sig)
    except Exception:
        pass


def _is_port_bindable(host: str, port: int) -> bool:
    if port <= 0:
        return True
    bind_host = (host or "127.0.0.1").strip() or "127.0.0.1"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((bind_host, int(port)))
            return True
        except OSError:
            return False


def terminate_process_tree(
    proc: subprocess.Popen[Any] | None,
    port: int,
    *,
    host: str = "127.0.0.1",
    wait_timeout_s: float = 10.0,
) -> None:
    """Terminates a spawned server process tree cleanly and waits for the port to release."""
    if proc is not None and proc.poll() is None:
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    timeout=8,
                )
            else:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
            proc.wait(timeout=8)
        except Exception:
            try:
                if sys.platform != "win32":
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait(timeout=4)
            except Exception:
                pass

    stray_pid = _listener_pid(port)
    if stray_pid is not None:
        _kill_pid(stray_pid, force=False)
        deadline = time.monotonic() + max(0.5, float(wait_timeout_s))
        escalate_at = time.monotonic() + min(5.0, max(0.25, float(wait_timeout_s) * 0.5))
        escalated = False
        while time.monotonic() < deadline:
            curr_pid = _listener_pid(port)
            if curr_pid is None:
                break
            if not escalated and time.monotonic() >= escalate_at:
                _kill_pid(curr_pid, force=True)
                escalated = True
            time.sleep(0.1)

    if port > 0:
        bind_deadline = time.monotonic() + min(3.0, max(0.5, float(wait_timeout_s)))
        while time.monotonic() < bind_deadline:
            if _is_port_bindable(host, port):
                break
            time.sleep(0.1)

    clear_active_profile(port)


def _cleanup_all_managed() -> None:
    for pid in list(_MANAGED_CHILDREN):
        proc, port, temp_cfg = _MANAGED_CHILDREN.pop(pid)
        terminate_process_tree(proc, port)
        if temp_cfg:
            try:
                os.unlink(temp_cfg)
            except OSError:
                pass


def _register_managed(proc: subprocess.Popen[Any], port: int, temp_cfg: str) -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_all_managed)
        _ATEXIT_REGISTERED = True
    _MANAGED_CHILDREN[proc.pid] = (proc, port, temp_cfg)


def _unregister_managed(proc: subprocess.Popen[Any] | None) -> None:
    if proc is not None:
        _MANAGED_CHILDREN.pop(proc.pid, None)


def _resolve_executable(exe: str) -> str:
    if os.path.sep in exe or (os.path.altsep and os.path.altsep in exe) or Path(exe).is_file():
        return exe
    found = shutil.which(exe)
    return found or exe


def compute_reasoning_budget(
    *,
    max_tokens: int,
    reasoning_effort: str,
    thinking_budget_override: int = 0,
) -> int | None:
    """Computes thinking token cap from ``reasoning_effort`` ratio or explicit override."""
    mtok = max(1, int(max_tokens))
    override = int(thinking_budget_override or 0)
    reserve_floor = min(128, max(32, mtok // 4))
    max_allowed = max(0, mtok - reserve_floor)

    if override > 0:
        return min(override, max_allowed)
    if reasoning_effort == "none":
        return 0
    if mtok < 64:
        return None
    ratio = _REASONING_EFFORT_RATIOS.get(reasoning_effort, 0.40)
    if ratio <= 0.0:
        return 0
    return min(int(round(mtok * ratio)), max_allowed)


def estimate_required_ctx_tokens(
    *,
    prompt: str,
    system_prompt: str,
    image_count: int,
    max_tokens: int,
) -> int:
    """Conservative input+web-docs+vision+output token demand estimate."""
    # ~2.5 chars/token safely covers Markdown tables, URLs, JSON payloads, and Unicode/Vietnamese text.
    text_tokens = math.ceil((len(prompt or "") + len(system_prompt or "")) / 2.5)
    vision_tokens = max(0, int(image_count)) * 1536
    return text_tokens + vision_tokens + max(256, int(max_tokens)) + 1024


def compute_vram_safe_ctx_bounds(free_vram_gb: float, total_vram_gb: float) -> tuple[int, int]:
    """Returns ``(soft_floor_ctx, vram_safe_cap)`` scaled gently for host GPU VRAM."""
    effective_gb = free_vram_gb if free_vram_gb > 0 else total_vram_gb
    if effective_gb <= 0:
        vram_safe_cap = 32768
        soft_floor = 16384
    elif effective_gb < 10.0:
        vram_safe_cap = 16384
        soft_floor = min(32768, vram_safe_cap)
    elif effective_gb < 15.0:
        vram_safe_cap = 32768
        soft_floor = 16384
    elif effective_gb < 22.0:
        vram_safe_cap = 49152
        soft_floor = min(32768, vram_safe_cap)
    else:
        vram_safe_cap = 65536
        soft_floor = min(32768, vram_safe_cap)
    return (soft_floor, vram_safe_cap)


def _extract_profile_ctx_and_mode(prof: RunnerProfile) -> tuple[int | None, bool, bool]:
    """Returns ``(configured_ctx, is_hybrid_kv, has_ctx_flag)`` across command & temp_json args."""
    all_tokens = list(prof.command)
    if prof.temp_json_config and isinstance(prof.temp_json_config.get("args"), list):
        all_tokens.extend(str(a) for a in prof.temp_json_config["args"])

    is_hybrid_kv = any(
        tok in _HYBRID_KV_FLAGS or tok.startswith(tuple(f"{f}=" for f in _HYBRID_KV_FLAGS)) for tok in all_tokens
    )
    has_ctx_flag = any("{CTX_SIZE" in tok for tok in all_tokens)
    configured_ctx: int | None = None

    for idx, tok in enumerate(all_tokens):
        if tok in ("--ctx-size", "-c", "--max-context"):
            has_ctx_flag = True
            if idx + 1 < len(all_tokens) and str(all_tokens[idx + 1]).isdigit():
                configured_ctx = int(all_tokens[idx + 1])
                break
        else:
            for flag in ("--ctx-size=", "-c=", "--max-context="):
                if tok.startswith(flag):
                    has_ctx_flag = True
                    rhs = tok[len(flag) :]
                    if rhs.isdigit():
                        configured_ctx = int(rhs)
                        break
    return (configured_ctx, is_hybrid_kv, has_ctx_flag)


def _apply_ctx_override(tokens: list[Any], ctx_size: int) -> list[Any]:
    """Overrides any context/KV-capacity CLI flags (and '{CTX_SIZE}') in an arg list."""
    out: list[Any] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        s_tok = str(tok)
        if s_tok in _CTX_OVERRIDE_FLAGS and i + 1 < len(tokens):
            out.append(tok)
            out.append(str(int(ctx_size)))
            i += 2
            continue
        replaced = False
        for flag in _CTX_OVERRIDE_FLAGS:
            prefix = f"{flag}="
            if s_tok.startswith(prefix):
                out.append(f"{prefix}{int(ctx_size)}")
                replaced = True
                break
        if not replaced:
            out.append(tok)
        i += 1
    return out


def resolve_target_ctx_size(
    prof: RunnerProfile,
    *,
    requested_ctx_size: int,
    needed_tokens: int,
    free_vram_gb: float,
    total_vram_gb: float,
) -> int | None:
    """Resolves UI ``ctx_size`` override or VRAM/input-adaptive ``Auto`` context size."""
    if requested_ctx_size and requested_ctx_size > 0:
        return int(requested_ctx_size)

    configured_ctx, is_hybrid_kv, has_ctx_flag = _extract_profile_ctx_and_mode(prof)
    if not has_ctx_flag:
        return None
    if is_hybrid_kv:
        # Host-KV / MoE engines manage large multi-turn caches in system RAM; keep profile tuning unless exceeded.
        if configured_ctx is not None and needed_tokens > configured_ctx:
            print(
                f"[ProfileRunner] Info: estimated demand ({needed_tokens} tok) exceeds '{prof.id}' "
                f"configured context ({configured_ctx}); keeping/scaling smoothly if needed."
            )
            return needed_tokens
        return configured_ctx

    soft_floor, vram_safe_cap = compute_vram_safe_ctx_bounds(free_vram_gb, total_vram_gb)
    upper_cap = min(configured_ctx, vram_safe_cap) if configured_ctx else vram_safe_cap
    effective_floor = min(soft_floor, upper_cap)
    target_need = max(effective_floor, needed_tokens)

    chosen = upper_cap
    for step in _CTX_STEP_LADDER:
        if step >= target_need:
            chosen = min(step, upper_cap)
            break

    if needed_tokens > upper_cap:
        print(
            f"[ProfileRunner] Warning: estimated prompt ({needed_tokens} tok) exceeds VRAM-safe cap "
            f"({upper_cap}); capping at {chosen}. Set ctx_size widget > 0 on node to override manually."
        )
    return chosen


def _materialize_spawn_spec(
    prof: RunnerProfile,
    host_cfg: dict[str, Any],
    *,
    host: str,
    port: int,
    ctx_size_override: int | None = None,
) -> tuple[list[str], dict[str, str], str, str]:
    """Resolves command, env, cwd, and optional temp JSON config for ``spawn_server``."""
    temp_cfg_path = ""
    vars_map = _build_vars_map(
        host_cfg,
        host_override=host,
        port_override=port,
        ctx_size_override=ctx_size_override,
    )

    if prof.temp_json_config is not None:
        raw_json = copy.deepcopy(prof.temp_json_config)
        if ctx_size_override and ctx_size_override > 0 and isinstance(raw_json.get("args"), list):
            raw_json["args"] = _apply_ctx_override(raw_json["args"], ctx_size_override)
        resolved_json = _substitute_value(raw_json, vars_map)
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix=f"comfyllama_{prof.id}_",
            delete=False,
            encoding="utf-8",
        ) as tmp_cfg:
            json.dump(resolved_json, tmp_cfg, indent=2)
            temp_cfg_path = tmp_cfg.name
        vars_map["TEMP_CONFIG_PATH"] = temp_cfg_path

    # Validate configured required assets before spawning
    for raw_req in prof.required_files:
        resolved_req = str(_substitute_value(raw_req, vars_map))
        if not Path(resolved_req).exists():
            if temp_cfg_path:
                try:
                    os.unlink(temp_cfg_path)
                except OSError:
                    pass
            raise FileNotFoundError(
                f"Required asset for profile '{prof.id}' not found: {resolved_req}. "
                "Update paths in configs/profiles.jsonc or configs/config.jsonc."
            )

    raw_cmd = _apply_ctx_override(list(prof.command), ctx_size_override) if ctx_size_override else list(prof.command)
    cmd = [str(_substitute_value(tok, vars_map)) for tok in raw_cmd]
    if not cmd:
        raise ValueError(f"Profile '{prof.id}' has mode='spawn_server' but empty 'command'.")

    cmd[0] = _resolve_executable(cmd[0])
    if not (Path(cmd[0]).is_file() or shutil.which(cmd[0])):
        raise FileNotFoundError(
            f"Executable '{cmd[0]}' for profile '{prof.id}' not found. "
            "Set its path in configs/config.jsonc or system PATH."
        )

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    for k, v in prof.env.items():
        env[k] = str(_substitute_value(v, vars_map))

    cwd = str(_substitute_value(prof.cwd, vars_map)) if prof.cwd else str(_PKG_DIR)
    return cmd, env, cwd, temp_cfg_path


class ComfyLLMProfileRunner:
    """Generic multi-engine local runner & endpoint client driven by configs/profiles.jsonc."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        profiles = list_profile_labels()
        default_profile = next(
            (name for name in profiles if "[Vision]" in name),
            profiles[0],
        )
        return {
            "required": {
                "profile": (
                    profiles,
                    {
                        "default": default_profile,
                        "tooltip": "Select a profile configured in configs/profiles.jsonc (or built-in endpoints).",
                    },
                ),
                "execution_mode": (
                    EXECUTION_MODES,
                    {
                        "default": "one_shot (Auto-Boot & Free VRAM)",
                        "tooltip": (
                            "one_shot: boot local server (if spawn_server), infer, kill process tree & free VRAM. "
                            "reuse_if_online: reuse matching live server on port, else one_shot. "
                            "keep_alive: leave spawned server running for fast subsequent turns."
                        ),
                    },
                ),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "system_prompt": (
                    "STRING",
                    {"default": "You are an expert AI assistant.", "multiline": True},
                ),
                "max_tokens": ("INT", {"default": 4096, "min": 64, "max": 32768, "step": 64}),
                "reasoning_effort": (
                    REASONING_EFFORTS,
                    {
                        "default": "auto",
                        "tooltip": "Controls reasoning depth & thinking token ratio: none=0%, low=20%, auto/medium=40%, high=60% of max_tokens.",
                    },
                ),
                "override_sampling": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "False = let profile/server defaults decide. True = send sampling overrides below.",
                    },
                ),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.05}),
                "top_k": ("INT", {"default": 20, "min": 0, "max": 500}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "presence_penalty": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Optional single image or ComfyLLMImageBatch."}),
                "vlm_only_image": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional pose/framing/script reference image(s) seen ONLY by the VLM "
                            "(NOT sent to the target generator and never numbered as <Picture N>)."
                        )
                    },
                ),
                "unload_comfy_models": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Unload ComfyUI GPU models & flush VRAM before spawning a local LLM server.",
                    },
                ),
                "profile_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional stable profile 'id' or direct http(s):// URL (overrides dropdown).",
                    },
                ),
                "override_host": ("STRING", {"default": "", "multiline": False}),
                "override_port": ("INT", {"default": 0, "min": 0, "max": 65535}),
                "load_timeout_s": ("INT", {"default": 180, "min": 15, "max": 900, "step": 15}),
                "request_timeout_s": ("INT", {"default": 300, "min": 10, "max": 1800, "step": 10}),
                "thinking_tag": ("STRING", {"default": "think", "multiline": False}),
                "stop_string": ("STRING", {"default": "", "multiline": False}),
                "api_key_override": ("STRING", {"default": "", "multiline": False}),
                "ctx_size": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 1048576,
                        "step": 4096,
                        "tooltip": "0 = Auto (adaptive from post-unload GPU VRAM & prompt/web-doc/image size); >0 overrides server context size.",
                    },
                ),
                "thinking_budget_override": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 32768,
                        "step": 128,
                        "tooltip": "0 = Auto (% of max_tokens via reasoning_effort); >0 caps thinking tokens explicitly.",
                    },
                ),
                **get_prompt_preset_optional_inputs(),
                "batch_count": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 50,
                        "tooltip": (
                            "1 = normal single prompt (default). >1 = instruct LLM to output N standalone "
                            "prompts in one JSON object for ComfyLLMBatchPromptSplitter (1 LLM boot -> N sequential runs)."
                        ),
                    },
                ),
                "batch_mode": (
                    BATCH_MODES,
                    {
                        "default": "diverse_variations",
                        "tooltip": "Used only when batch_count > 1: diverse creative variations or continuous sequential storyboard shots.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "thinking", "spec_info")
    FUNCTION = "run"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Standalone multi-engine local profile runner & OpenAI endpoint client driven by "
        "configs/profiles.jsonc, with built-in TOML prompt presets, web_context KV-cache injection, "
        "adaptive ctx_size, and interrupt-safe process cleanup."
    )

    def run(
        self,
        profile: str,
        execution_mode: str,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        reasoning_effort: str,
        override_sampling: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        repetition_penalty: float,
        seed: int,
        image: Any = None,
        vlm_only_image: Any = None,
        unload_comfy_models: bool = True,
        profile_override: str = "",
        override_host: str = "",
        override_port: int = 0,
        load_timeout_s: int = 180,
        request_timeout_s: int = 300,
        thinking_tag: str = "think",
        stop_string: str = "",
        api_key_override: str = "",
        ctx_size: int = 0,
        thinking_budget_override: int = 0,
        prompt_preset: str = MANUAL_PRESET_LABEL,
        output_format: str = "",
        web_context: str | None = None,
        ref_image_mode: str = REF_MODE_AUTO,
        batch_count: int = 1,
        batch_mode: str = "diverse_variations",
    ) -> tuple[str, str, str]:
        host_cfg = load_host_config()
        profiles = load_profiles_catalog()

        target_image_urls = tensor_to_base64_urls(image) if image is not None else []
        vlm_only_urls = tensor_to_base64_urls(vlm_only_image) if vlm_only_image is not None else []
        image_urls = target_image_urls + vlm_only_urls
        resolved_prompt, resolved_sys, spec_info = resolve_prompt_for_execution(
            prompt=prompt,
            system_prompt=system_prompt,
            prompt_preset=prompt_preset,
            output_format=output_format,
            web_context=web_context,
            has_images=bool(target_image_urls),
            image_count=len(target_image_urls),
            vlm_only_image_count=len(vlm_only_urls),
            ref_image_mode=ref_image_mode,
        )
        if int(batch_count or 1) > 1:
            resolved_prompt, resolved_sys = apply_batch_prompt_instruction(
                resolved_prompt,
                resolved_sys,
                batch_count=int(batch_count),
                batch_mode=batch_mode,
            )
            spec_info = f"{spec_info} | batch={int(batch_count)} ({batch_mode})"

        try:
            prof = resolve_profile(profiles, profile, profile_override=profile_override)
        except Exception as exc:
            return (f"Error resolving profile: {exc}", "", spec_info)

        if image_urls and not prof.vision:
            vision_opts = ", ".join(p.id for p in profiles if p.vision)
            return (
                f"Error: Profile '{prof.id}' does not enable vision. Select a [Vision] profile ({vision_opts}).",
                "",
                spec_info,
            )

        reasoning_budget = compute_reasoning_budget(
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            thinking_budget_override=thinking_budget_override,
        )
        host = (override_host or "").strip() or prof.host
        port = int(override_port) if override_port and override_port > 0 else int(prof.port)
        effective_effort = (
            ("low" if int(max_tokens) <= 2048 else "medium") if reasoning_effort == "auto" else reasoning_effort
        )
        run_meta: dict[str, Any] = {}
        t_start = time.perf_counter()

        if prof.mode == "openai_endpoint":
            text_out, thinking_out = self._run_endpoint(
                prof=prof,
                host=host,
                port=port,
                prompt=resolved_prompt,
                system_prompt=resolved_sys,
                image_urls=image_urls,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                reasoning_budget=reasoning_budget,
                override_sampling=override_sampling,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                seed=seed,
                request_timeout_s=request_timeout_s,
                thinking_tag=thinking_tag,
                stop_string=stop_string,
                api_key_override=api_key_override,
                run_meta=run_meta,
            )
        else:
            text_out, thinking_out = self._run_spawn_server(
                prof=prof,
                host_cfg=host_cfg,
                host=host,
                port=port,
                execution_mode=execution_mode,
                prompt=resolved_prompt,
                system_prompt=resolved_sys,
                image_urls=image_urls,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                reasoning_budget=reasoning_budget,
                ctx_size=ctx_size,
                override_sampling=override_sampling,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                seed=seed,
                unload_comfy_models=unload_comfy_models,
                load_timeout_s=load_timeout_s,
                request_timeout_s=request_timeout_s,
                thinking_tag=thinking_tag,
                stop_string=stop_string,
                api_key_override=api_key_override,
                run_meta=run_meta,
            )

        if int(batch_count or 1) > 1 and text_out:
            text_out = normalize_batch_json_output(text_out)

        elapsed_s = time.perf_counter() - t_start
        trace_ref = record_inference_trace(
            node_type="ComfyLLMProfileRunner",
            host_cfg=host_cfg,
            engine={
                "profile_id": prof.id,
                "profile_name": prof.name,
                "mode": prof.mode,
                "model_id": run_meta.get("model_id") or prof.model,
                "endpoint": run_meta.get("endpoint") or f"http://{host}:{port}/v1/chat/completions",
                "vision": prof.vision,
                "execution_mode": execution_mode,
                "ctx_size_requested": int(ctx_size),
                "ctx_size_effective": run_meta.get("ctx_size_effective"),
                "server_reused": run_meta.get("server_reused"),
            },
            config={
                "prompt_preset": prompt_preset,
                "output_format": output_format,
                "ref_image_mode": ref_image_mode,
                "batch_count": int(batch_count or 1),
                "batch_mode": batch_mode,
                "max_tokens": int(max_tokens),
                "reasoning_effort": reasoning_effort,
                "effective_reasoning_effort": effective_effort,
                "reasoning_budget": reasoning_budget,
                "override_sampling": bool(override_sampling),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "min_p": float(min_p),
                "presence_penalty": float(presence_penalty),
                "repetition_penalty": float(repetition_penalty),
                "seed": int(seed),
            },
            raw_prompt=prompt,
            raw_system_prompt=system_prompt,
            resolved_prompt=resolved_prompt,
            resolved_system_prompt=resolved_sys,
            spec_info=spec_info,
            output_text=text_out,
            thinking_text=thinking_out,
            latency_s=elapsed_s,
            web_context=web_context,
            image_urls=image_urls,
            response_meta=run_meta.get("response_meta"),
        )
        return (text_out, thinking_out, append_trace_to_spec_info(spec_info, trace_ref))

    def _build_payload(
        self,
        *,
        model_id: str,
        prompt: str,
        system_prompt: str,
        image_urls: list[str],
        max_tokens: int,
        reasoning_effort: str,
        reasoning_budget: int | None,
        override_sampling: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        repetition_penalty: float,
        repeat_key: str,
        seed: int,
        stop_string: str,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": build_chat_messages(prompt, system_prompt=system_prompt, image_urls=image_urls),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        effective_effort = reasoning_effort
        if effective_effort == "auto":
            # Prevent server defaults (e.g. Basalt --reasoning-effort xhigh) from starving output tokens
            effective_effort = "low" if int(max_tokens) <= 2048 else "medium"
        if effective_effort:
            payload["reasoning_effort"] = effective_effort
        if reasoning_budget is not None:
            payload["reasoning_budget_tokens"] = int(reasoning_budget)
        if seed >= 0:
            payload["seed"] = int(seed)
        if stop_string and stop_string.strip():
            payload["stop"] = [stop_string.strip()]
        if override_sampling:
            payload["temperature"] = float(temperature)
            payload["top_p"] = float(top_p)
            payload["top_k"] = int(top_k)
            payload["min_p"] = float(min_p)
            payload["presence_penalty"] = float(presence_penalty)
            payload[repeat_key or "repetition_penalty"] = float(repetition_penalty)
        return payload

    def _resolve_headers(self, prof: RunnerProfile, api_key_override: str) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        override = (api_key_override or "").strip()
        if override:
            if prof.api_key_env:
                save_secret(prof.api_key_env.lower(), override)
            api_key = override
        elif prof.api_key_env:
            api_key = os.environ.get(prof.api_key_env, "").strip() or get_secret(prof.api_key_env.lower())
        else:
            api_key = ""
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _run_endpoint(
        self,
        *,
        prof: RunnerProfile,
        host: str,
        port: int,
        prompt: str,
        system_prompt: str,
        image_urls: list[str],
        max_tokens: int,
        reasoning_effort: str,
        reasoning_budget: int | None,
        override_sampling: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        repetition_penalty: float,
        seed: int,
        request_timeout_s: int,
        thinking_tag: str,
        stop_string: str,
        api_key_override: str,
        run_meta: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        base_v1 = (prof.base_url or f"http://{host}:{port}/v1").rstrip("/")
        if not base_v1.endswith("/v1") and not base_v1.endswith("/chat/completions"):
            base_v1 = f"{base_v1}/v1"
        chat_endpoint = base_v1 if base_v1.endswith("/chat/completions") else f"{base_v1}/chat/completions"

        model_id = detect_loaded_model_id(base_v1.removesuffix("/chat/completions"), prof.model)
        resp_meta: dict[str, Any] = {}
        if run_meta is not None:
            run_meta["model_id"] = model_id
            run_meta["endpoint"] = chat_endpoint
            run_meta["response_meta"] = resp_meta
        payload = self._build_payload(
            model_id=model_id,
            prompt=prompt,
            system_prompt=system_prompt,
            image_urls=image_urls,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            reasoning_budget=reasoning_budget,
            override_sampling=override_sampling,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            repeat_key=prof.sampling_repeat_key,
            seed=seed,
            stop_string=stop_string,
        )
        return post_chat_completion(
            chat_endpoint,
            payload,
            headers=self._resolve_headers(prof, api_key_override),
            timeout_seconds=int(request_timeout_s),
            max_retries=1,
            thinking_tag=thinking_tag,
            log_prefix=f"[ProfileRunner:{prof.id}]",
            budget_cache_key=f"{chat_endpoint}::{prof.id}",
            out_meta=resp_meta,
        )

    def _run_spawn_server(
        self,
        *,
        prof: RunnerProfile,
        host_cfg: dict[str, Any],
        host: str,
        port: int,
        execution_mode: str,
        prompt: str,
        system_prompt: str,
        image_urls: list[str],
        max_tokens: int,
        reasoning_effort: str,
        reasoning_budget: int | None,
        ctx_size: int,
        override_sampling: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        repetition_penalty: float,
        seed: int,
        unload_comfy_models: bool,
        load_timeout_s: int,
        request_timeout_s: int,
        thinking_tag: str,
        stop_string: str,
        api_key_override: str,
        run_meta: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        base_origin = f"http://{host}:{port}"
        base_v1 = f"{base_origin}/v1"
        chat_endpoint = f"{base_v1}/chat/completions"
        target_ctx: int | None = None
        if run_meta is not None:
            run_meta["endpoint"] = chat_endpoint

        is_one_shot = execution_mode.startswith("one_shot")
        allow_reuse = execution_mode in ("reuse_if_online", "keep_alive")
        keep_alive = execution_mode == "keep_alive"
        needed_tokens = estimate_required_ctx_tokens(
            prompt=prompt,
            system_prompt=system_prompt,
            image_count=len(image_urls),
            max_tokens=max_tokens,
        )

        spawned_proc: subprocess.Popen[Any] | None = None
        log_fp: Any = None
        log_path = ""
        temp_cfg_path = ""
        we_own_server = False

        try:
            endpoint_ready = False
            if allow_reuse and is_endpoint_ready(base_origin, prof.ready_path, timeout=1.5):
                active = read_active_profile(port)
                if active is not None and active.get("id") != prof.id:
                    print(f"[ProfileRunner] Port {port} runs '{active.get('id')}'; switching to '{prof.id}'...")
                    terminate_process_tree(None, port, host=host)
                else:
                    active_ctx = int(active.get("ctx_size") or 0) if active else 0
                    if ctx_size > 0 and active_ctx > 0 and active_ctx != ctx_size:
                        print(
                            f"[ProfileRunner] Port {port} runs '{prof.id}' at ctx={active_ctx}; "
                            f"restarting for requested ctx={ctx_size}..."
                        )
                        terminate_process_tree(None, port, host=host)
                    elif ctx_size == 0 and active_ctx > 0 and active_ctx < needed_tokens:
                        print(
                            f"[ProfileRunner] Port {port} runs '{prof.id}' at ctx={active_ctx} "
                            f"(< {needed_tokens} needed); restarting with larger context..."
                        )
                        terminate_process_tree(None, port, host=host)
                    else:
                        endpoint_ready = True
                        print(f"[ProfileRunner] Reusing online server on {base_origin} for '{prof.id}'.")

            if not endpoint_ready:
                if _listener_pid(port) is not None:
                    print(f"[ProfileRunner] Stopping existing listener on port {port}...")
                    terminate_process_tree(None, port, host=host)

                # Free ComfyUI diffusion models & CUDA cache BEFORE measuring GPU VRAM & spawning server
                unload_comfy_vram(unload_models=unload_comfy_models)
                free_gb, total_gb = get_gpu_vram_gb()
                target_ctx = resolve_target_ctx_size(
                    prof,
                    requested_ctx_size=ctx_size,
                    needed_tokens=needed_tokens,
                    free_vram_gb=free_gb,
                    total_vram_gb=total_gb,
                )

                try:
                    cmd, env, cwd, temp_cfg_path = _materialize_spawn_spec(
                        prof,
                        host_cfg,
                        host=host,
                        port=port,
                        ctx_size_override=target_ctx,
                    )
                except Exception as exc:
                    return (f"Error preparing profile '{prof.id}': {exc}", "")

                log_fp = tempfile.NamedTemporaryFile(  # noqa: SIM115
                    mode="w",
                    suffix=".log",
                    prefix=f"comfyllm_{prof.id}_",
                    delete=False,
                    encoding="utf-8",
                )
                log_path = log_fp.name

                popen_kwargs: dict[str, Any] = {
                    "cwd": cwd,
                    "env": env,
                    "stdout": log_fp,
                    "stderr": subprocess.STDOUT,
                    "text": True,
                }
                if sys.platform == "win32":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                else:
                    popen_kwargs["start_new_session"] = True

                ctx_note = f" (ctx={target_ctx})" if target_ctx else ""
                print(f"[ProfileRunner] Booting '{prof.id}' on {base_origin}{ctx_note}...")
                spawned_proc = subprocess.Popen(cmd, **popen_kwargs)
                _register_managed(spawned_proc, port, temp_cfg_path)
                we_own_server = True

                deadline = time.time() + max(15, int(load_timeout_s))
                poll_interval = 0.25
                ready = False
                while time.time() < deadline:
                    check_comfy_interrupted()
                    if spawned_proc.poll() is not None:
                        tail = ""
                        try:
                            log_fp.flush()
                            tail = Path(log_path).read_text(encoding="utf-8", errors="ignore")[-2000:]
                        except Exception:
                            pass
                        return (
                            f"Error: Profile '{prof.id}' exited early (code {spawned_proc.returncode}).\n{tail}".strip(),
                            "",
                        )
                    if is_endpoint_ready(base_origin, prof.ready_path, timeout=2.0):
                        ready = True
                        break
                    time.sleep(poll_interval)
                    poll_interval = min(poll_interval * 1.35, 1.0)

                if not ready:
                    return (
                        f"Error: Timed out after {load_timeout_s}s waiting for '{prof.id}' at "
                        f"{base_origin}{prof.ready_path}.",
                        "",
                    )

                if keep_alive:
                    record_active_profile(port, prof, ctx_size=target_ctx)

            model_id = detect_loaded_model_id(base_v1, prof.model)
            resp_meta: dict[str, Any] = {}
            if run_meta is not None:
                run_meta["model_id"] = model_id
                run_meta["ctx_size_effective"] = target_ctx
                run_meta["server_reused"] = bool(endpoint_ready)
                run_meta["response_meta"] = resp_meta
            payload = self._build_payload(
                model_id=model_id,
                prompt=prompt,
                system_prompt=system_prompt,
                image_urls=image_urls,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                reasoning_budget=reasoning_budget,
                override_sampling=override_sampling,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                repeat_key=prof.sampling_repeat_key,
                seed=seed,
                stop_string=stop_string,
            )
            text_out, thinking_out = post_chat_completion(
                chat_endpoint,
                payload,
                headers=self._resolve_headers(prof, api_key_override),
                timeout_seconds=int(request_timeout_s),
                max_retries=1,
                thinking_tag=thinking_tag,
                log_prefix=f"[ProfileRunner:{prof.id}]",
                budget_cache_key=f"{chat_endpoint}::{prof.id}",
                out_meta=resp_meta,
            )
            if spawned_proc is not None and (
                text_out.startswith(("Error connecting to API", "HTTP Error")) or spawned_proc.poll() is not None
            ):
                tail = ""
                if log_fp is not None and log_path:
                    try:
                        log_fp.flush()
                        tail = Path(log_path).read_text(encoding="utf-8", errors="ignore")[-2000:].strip()
                    except Exception:
                        pass
                if spawned_proc.poll() is not None:
                    text_out = f"{text_out}\n[Server '{prof.id}' crashed/exited with code {spawned_proc.returncode}]"
                if tail:
                    text_out = f"{text_out}\n--- Server log tail ---\n{tail}"
            return (text_out, thinking_out)

        except BaseException:
            if spawned_proc is not None:
                _unregister_managed(spawned_proc)
                terminate_process_tree(spawned_proc, port, host=host)
                spawned_proc = None
            if temp_cfg_path:
                try:
                    os.unlink(temp_cfg_path)
                except OSError:
                    pass
                temp_cfg_path = ""
            raise
        finally:
            should_stop = we_own_server and (is_one_shot or not keep_alive)
            if should_stop and spawned_proc is not None:
                print(f"[ProfileRunner] Stopping '{prof.id}' on port {port} and releasing VRAM...")
                _unregister_managed(spawned_proc)
                terminate_process_tree(spawned_proc, port, host=host)
                release_comfy_vram()
            if log_fp is not None:
                try:
                    log_fp.close()
                except Exception:
                    pass
                if should_stop and log_path:
                    try:
                        os.unlink(log_path)
                    except Exception:
                        pass
            if should_stop and temp_cfg_path:
                try:
                    os.unlink(temp_cfg_path)
                except OSError:
                    pass
