"""Structured JSONL debug & telemetry logger for ComfyUI-LLM inference runs.

Records model/profile settings, raw vs. compiled prompts, reference image metadata
(with optional deduplicated thumbnails), tweaked outputs, thinking traces, latency,
server token/KV-cache metrics, and lightweight quality signals so real production
runs can be inspected and replayed to improve ComfyUI-LLM prompts and profiles.
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import io
import json
import os
import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

try:
    from .llm_common import strip_jsonc
except (ImportError, ValueError):
    from llm_common import strip_jsonc

_PKG_DIR = Path(__file__).resolve().parent
_CONFIGS_DIR = _PKG_DIR / "configs"
_WRITE_LOCK = threading.Lock()
_LAST_PRUNE_DAY: dict[str, str] = {}

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]{10,}"), r"\1[REDACTED]"),
    (re.compile(r"\b(?:sk|tvly|jina|hf)_[A-Za-z0-9_\-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\b(?:sk-or-v1-|sk-proj-|tvly-dev-)[A-Za-z0-9_\-]{8,}\b"), "[REDACTED]"),
    (re.compile(r"\bBSA[A-Za-z0-9_\-]{16,}\b"), "[REDACTED]"),
)

_PIC_TAG_RE = re.compile(r"<\s*Picture\s+\d+\s*>", re.IGNORECASE)
_IMG_TAG_RE = re.compile(r"<\s*image\s*\d+\s*>", re.IGNORECASE)
_VID_TAG_RE = re.compile(r"<\s*Video\s+\d+\s*>", re.IGNORECASE)
_AUD_TAG_RE = re.compile(r"<\s*Audio\s+\d+\s*>", re.IGNORECASE)


@dataclass(frozen=True)
class DebugLogConfig:
    enabled: bool = False
    dir: str = "logs/prompt_traces"
    include_thinking: bool = True
    dedup_system_prompts: bool = True
    save_ref_thumbnails: bool = False
    thumb_max_side: int = 384
    thumb_quality: int = 82
    max_days: int = 30
    max_file_mb: float = 50.0


def _parse_bool_env(*names: str) -> bool | None:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return None


def _load_raw_host_config() -> dict[str, Any]:
    for filename in ("config.jsonc", "config.example.jsonc"):
        cfg_path = _CONFIGS_DIR / filename
        if cfg_path.exists():
            try:
                parsed = json.loads(strip_jsonc(cfg_path.read_text(encoding="utf-8")))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    return {}


def load_debug_log_config(host_cfg: dict[str, Any] | None = None) -> DebugLogConfig:
    """Loads ``debug_log`` settings from ``configs/config.jsonc`` with env overrides."""
    cfg = host_cfg if isinstance(host_cfg, dict) else _load_raw_host_config()
    raw = cfg.get("debug_log")
    section = raw if isinstance(raw, dict) else {}

    enabled = bool(section.get("enabled", False))
    env_enabled = _parse_bool_env("COMFY_LLM_DEBUG_LOG", "COMFY_LLAMA_DEBUG_LOG")
    if env_enabled is not None:
        enabled = env_enabled

    log_dir = str(section.get("dir") or "logs/prompt_traces").strip() or "logs/prompt_traces"
    env_dir = (
        os.environ.get("COMFY_LLM_DEBUG_LOG_DIR", "").strip() or os.environ.get("COMFY_LLAMA_DEBUG_LOG_DIR", "").strip()
    )
    if env_dir:
        log_dir = env_dir

    save_thumbs = bool(section.get("save_ref_thumbnails", False))
    env_thumbs = _parse_bool_env("COMFY_LLM_DEBUG_THUMBS", "COMFY_LLAMA_DEBUG_THUMBS")
    if env_thumbs is not None:
        save_thumbs = env_thumbs

    return DebugLogConfig(
        enabled=enabled,
        dir=log_dir,
        include_thinking=bool(section.get("include_thinking", True)),
        dedup_system_prompts=bool(section.get("dedup_system_prompts", True)),
        save_ref_thumbnails=save_thumbs,
        thumb_max_side=max(64, min(1024, int(section.get("thumb_max_side", 384) or 384))),
        thumb_quality=max(40, min(95, int(section.get("thumb_quality", 82) or 82))),
        max_days=max(0, int(section.get("max_days", 30) or 30)),
        max_file_mb=max(1.0, float(section.get("max_file_mb", 50.0) or 50.0)),
    )


def redact_secrets(text: str) -> str:
    """Masks bearer tokens and common API key prefixes before writing traces."""
    if not text:
        return ""
    out = str(text)
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def _resolve_log_dir(dir_str: str) -> Path:
    p = Path(dir_str).expanduser()
    if not p.is_absolute():
        p = (_PKG_DIR / p).resolve()
    return p


def _rel_display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(_PKG_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _decode_data_uri(data_uri: str) -> bytes | None:
    if not data_uri or ";base64," not in data_uri:
        return None
    try:
        _, b64 = data_uri.split(";base64,", 1)
        return base64.b64decode(b64)
    except Exception:
        return None


def _save_thumbnail(img: Image.Image, thumbs_dir: Path, sha12: str, max_side: int, quality: int) -> str:
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = thumbs_dir / f"{sha12}.jpg"
    if not thumb_path.exists():
        copy_img = img.convert("RGB")
        if max(copy_img.size) > max_side:
            copy_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        copy_img.save(thumb_path, format="JPEG", quality=quality)
    return f"thumbs/{sha12}.jpg"


def _extract_image_entries(
    *,
    image_urls: list[str] | None,
    pil_images: list[Image.Image] | None,
    save_thumbs: bool,
    thumbs_dir: Path,
    max_side: int,
    quality: int,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if pil_images:
        for idx, img in enumerate(pil_images, start=1):
            try:
                rgb = img.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=85)
                raw = buf.getvalue()
                sha12 = hashlib.sha256(raw).hexdigest()[:12]
                item: dict[str, Any] = {
                    "slot": idx,
                    "width": rgb.width,
                    "height": rgb.height,
                    "sha256_12": sha12,
                }
                if save_thumbs:
                    item["thumb"] = _save_thumbnail(rgb, thumbs_dir, sha12, max_side, quality)
                entries.append(item)
            except Exception:
                entries.append({"slot": idx, "error": "image_inspect_failed"})
        return entries

    for idx, url in enumerate(image_urls or [], start=1):
        raw = _decode_data_uri(url)
        if raw is None:
            sha12 = hashlib.sha256(url.encode("utf-8", errors="ignore")).hexdigest()[:12]
            entries.append({"slot": idx, "sha256_12": sha12, "source": "external_or_non_b64"})
            continue
        sha12 = hashlib.sha256(raw).hexdigest()[:12]
        item = {"slot": idx, "bytes": len(raw), "sha256_12": sha12}
        try:
            with Image.open(io.BytesIO(raw)) as img:
                item["width"] = img.width
                item["height"] = img.height
                if save_thumbs:
                    item["thumb"] = _save_thumbnail(img, thumbs_dir, sha12, max_side, quality)
        except Exception:
            pass
        entries.append(item)
    return entries


def _store_system_prompt(system_prompt: str, log_dir: Path, *, dedup: bool) -> dict[str, Any]:
    text = redact_secrets(system_prompt or "")
    if not text:
        return {"system_prompt_chars": 0, "system_prompt_sha256": ""}
    sha16 = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    info: dict[str, Any] = {
        "system_prompt_chars": len(text),
        "system_prompt_sha256": sha16,
    }
    if dedup:
        sp_dir = log_dir / "system_prompts"
        sp_dir.mkdir(parents=True, exist_ok=True)
        sp_file = sp_dir / f"{sha16}.txt"
        if not sp_file.exists():
            sp_file.write_text(text, encoding="utf-8")
        info["system_prompt_file"] = f"system_prompts/{sha16}.txt"
    else:
        info["system_prompt"] = text
    return info


def _parse_ref_mode_from_spec(spec_info: str) -> str:
    for line in (spec_info or "").splitlines():
        if line.startswith("Ref Grounding:"):
            return line.split(":", 1)[1].strip()
    return ""


def detect_trace_signals(
    *,
    output_text: str,
    thinking_text: str,
    resolved_prompt: str,
    prompt_preset: str,
    spec_info: str,
) -> tuple[str, list[str]]:
    """Classifies run status (``ok`` | ``reasoning_exhausted`` | ``error``) and lightweight QA signals."""
    out = (output_text or "").strip()
    signals: list[str] = []
    status = "ok"

    if not out:
        status = "error"
        signals.append("empty_output")
    elif out.startswith("[Model spent entire token budget on reasoning"):
        status = "reasoning_exhausted"
        signals.append("reasoning_exhausted")
    elif out.startswith(("Error", "HTTP Error", "API Error", "Execution Error")):
        status = "error"
        signals.append("runtime_error")

    eff_ref_mode = _parse_ref_mode_from_spec(spec_info)
    if status == "ok":
        if eff_ref_mode == "vlm_inspiration_only" and (_PIC_TAG_RE.search(out) or _IMG_TAG_RE.search(out)):
            signals.append("pointer_leak_in_t2i_mode")
        elif (
            "edit_delta_ordinal" in eff_ref_mode
            and (_PIC_TAG_RE.search(out) or _IMG_TAG_RE.search(out))
            or "qwen image edit" in (prompt_preset or "").lower()
            and _PIC_TAG_RE.search(out)
        ):
            signals.append("cross_model_token_leak")

        if "No <Video N> or <Audio N> attached" in (resolved_prompt or ""):
            if _VID_TAG_RE.search(out) or _AUD_TAG_RE.search(out):
                signals.append("phantom_av_label")
        elif "no audio ref is attached" in (resolved_prompt or "") and _AUD_TAG_RE.search(out):
            signals.append("phantom_audio_label")
        elif "no video ref is attached" in (resolved_prompt or "") and _VID_TAG_RE.search(out):
            signals.append("phantom_video_label")

        if thinking_text and len(thinking_text) > max(4000, len(out) * 6):
            signals.append("heavy_thinking_ratio")

        # Detect double-escaped newlines:
        # - Inside JSON batch payloads (starts with '{' or '['), normal newlines are single-escaped `\n`,
        #   so only literal `\\n` (4 chars in raw JSON) is double-escaped.
        # - Outside JSON, literal `\n` >= 2 with no real linebreaks indicates double-escaping.
        is_json_payload = out.startswith(("{", "["))
        if "\\\\n" in out or (not is_json_payload and "\n" not in out and out.count("\\n") >= 2):
            signals.append("double_escaped_newlines")

        # Detect duplicate <Picture N> + <Subject N> lines inside MiniMax H3 retention_analysis
        if "minimax h3 ref" in (prompt_preset or "").lower() and "[reference generation]" in out.lower():
            ra_match = re.search(
                r"retention_analysis\s*:(.*?)(?:detailed_description\s*:|$)",
                out.replace("\\n", "\n"),
                re.IGNORECASE | re.DOTALL,
            )
            if ra_match:
                ra_block = ra_match.group(1)
                if re.search(r"<\s*Picture\s+\d+\s*>", ra_block, re.IGNORECASE) and re.search(
                    r"<\s*Subject\s+\d+\s*>", ra_block, re.IGNORECASE
                ):
                    signals.append("duplicate_picture_retention")

        # Detect placeholder stubs or truncated batch items (e.g. `detailed_description_placeholder`)
        if re.search(r"(detailed_description_placeholder|<full prompt \d+>)", out, re.IGNORECASE):
            signals.append("truncated_or_placeholder_item")
        elif is_json_payload and "minimax h3 ref" in (prompt_preset or "").lower():
            try:
                parsed_obj = json.loads(out)
                items = parsed_obj.get("prompts") if isinstance(parsed_obj, dict) else None
                if isinstance(items, list):
                    for item in items:
                        if (
                            isinstance(item, str)
                            and "subject_definitions:" in item
                            and (
                                "detailed_description:" not in item
                                or "summary:" not in item
                                or "retention_analysis:" not in item
                            )
                        ):
                            signals.append("truncated_or_placeholder_item")
                            break
            except Exception:
                pass

    return (status, signals)


def _select_daily_jsonl_path(log_dir: Path, day_str: str, max_file_mb: float) -> Path:
    max_bytes = int(max_file_mb * 1024 * 1024)
    base = log_dir / f"{day_str}.jsonl"
    if not base.exists() or base.stat().st_size < max_bytes:
        return base
    part = 2
    while True:
        cand = log_dir / f"{day_str}_part{part}.jsonl"
        if not cand.exists() or cand.stat().st_size < max_bytes:
            return cand
        part += 1


def _prune_old_traces(log_dir: Path, max_days: int, today_str: str) -> None:
    if max_days <= 0:
        return
    key = str(log_dir)
    if _LAST_PRUNE_DAY.get(key) == today_str:
        return
    _LAST_PRUNE_DAY[key] = today_str
    cutoff = _dt.date.today() - _dt.timedelta(days=max_days)
    for fp in log_dir.glob("*.jsonl"):
        stem_day = fp.name[:10]
        try:
            file_day = _dt.date.fromisoformat(stem_day)
        except ValueError:
            continue
        if file_day < cutoff:
            try:
                fp.unlink()
            except OSError:
                pass


def record_inference_trace(
    *,
    node_type: str,
    host_cfg: dict[str, Any] | None = None,
    engine: dict[str, Any],
    config: dict[str, Any],
    raw_prompt: str,
    raw_system_prompt: str,
    resolved_prompt: str,
    resolved_system_prompt: str,
    spec_info: str,
    output_text: str,
    thinking_text: str = "",
    latency_s: float = 0.0,
    web_context: str | None = None,
    image_urls: list[str] | None = None,
    pil_images: list[Image.Image] | None = None,
    response_meta: dict[str, Any] | None = None,
) -> str | None:
    """Appends one structured JSONL trace record when ``debug_log.enabled`` is true.

    Returns ``"<rel_jsonl_path>#<run_id>"`` on success, or ``None`` if disabled/skipped.
    Never raises — logging errors must never break ComfyUI generation.
    """
    try:
        cfg = load_debug_log_config(host_cfg)
        if not cfg.enabled:
            return None

        log_dir = _resolve_log_dir(cfg.dir)
        now = _dt.datetime.now(_dt.timezone.utc).astimezone()
        day_str = now.strftime("%Y-%m-%d")
        run_id = uuid.uuid4().hex[:10]

        status, signals = detect_trace_signals(
            output_text=output_text,
            thinking_text=thinking_text,
            resolved_prompt=resolved_prompt,
            prompt_preset=str(config.get("prompt_preset") or ""),
            spec_info=spec_info,
        )

        safe_engine = {k: redact_secrets(v) if isinstance(v, str) else v for k, v in engine.items()}
        safe_config = {k: redact_secrets(v) if isinstance(v, str) else v for k, v in config.items()}
        eff_ref_mode = _parse_ref_mode_from_spec(spec_info)
        if eff_ref_mode and "effective_ref_mode" not in safe_config:
            safe_config["effective_ref_mode"] = eff_ref_mode

        meta = dict(response_meta or {})
        raw_usage = meta.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        raw_timings = meta.get("timings")
        timings: dict[str, Any] = raw_timings if isinstance(raw_timings, dict) else {}

        # Compute KV-cache hit ratio when prompt_tokens & cached_tokens are both available
        kv_cache_ratio: float | None = None
        ptok = usage.get("prompt_tokens")
        ctok = usage.get("cached_tokens")
        if isinstance(ptok, int) and ptok > 0 and isinstance(ctok, int) and ctok >= 0:
            kv_cache_ratio = round(min(1.0, ctok / ptok), 3)

        out_clean = redact_secrets(output_text or "")
        think_clean = redact_secrets(thinking_text or "")

        outputs_block: dict[str, Any] = {
            "tweaked_prompt": out_clean,
            "tweaked_chars": len(out_clean),
            "tweaked_words": len(out_clean.split()) if out_clean else 0,
            "thinking_chars": len(think_clean),
            "latency_s": round(float(latency_s), 3),
        }
        if cfg.include_thinking:
            outputs_block["thinking"] = think_clean
        if usage:
            outputs_block["usage"] = usage
        if timings:
            outputs_block["timings"] = timings
        if kv_cache_ratio is not None:
            outputs_block["kv_cache_hit_ratio"] = kv_cache_ratio
        for extra_k in (
            "finish_reason",
            "response_model",
            "http_latency_s",
            "attempts",
            "dropped_fields",
            "http_status",
        ):
            if extra_k in meta:
                outputs_block[extra_k] = meta[extra_k]

        with _WRITE_LOCK:
            log_dir.mkdir(parents=True, exist_ok=True)
            _prune_old_traces(log_dir, cfg.max_days, day_str)

            images_meta = _extract_image_entries(
                image_urls=image_urls,
                pil_images=pil_images,
                save_thumbs=cfg.save_ref_thumbnails,
                thumbs_dir=log_dir / "thumbs",
                max_side=cfg.thumb_max_side,
                quality=cfg.thumb_quality,
            )
            sys_meta = _store_system_prompt(resolved_system_prompt, log_dir, dedup=cfg.dedup_system_prompts)

            record: dict[str, Any] = {
                "schema_v": 1,
                "ts": now.isoformat(timespec="seconds"),
                "run_id": run_id,
                "node_type": node_type,
                "status": status,
                "signals": signals,
                "engine": safe_engine,
                "config": safe_config,
                "inputs": {
                    "raw_prompt": redact_secrets(raw_prompt or ""),
                    "raw_system_prompt": redact_secrets(raw_system_prompt or ""),
                    "web_context_chars": len(web_context or ""),
                    "image_count": len(images_meta),
                    "images": images_meta,
                },
                "compiled": {
                    "resolved_prompt": redact_secrets(resolved_prompt or ""),
                    **sys_meta,
                    "spec_info": redact_secrets(spec_info or ""),
                },
                "outputs": outputs_block,
                "feedback": None,
            }

            target_path = _select_daily_jsonl_path(log_dir, day_str, cfg.max_file_mb)
            with target_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")

        return f"{_rel_display_path(target_path)}#{run_id}"
    except Exception as exc:
        print(f"[ComfyLLM:TraceLogger] Warning: failed to write trace ({exc})")
        return None


def append_trace_to_spec_info(spec_info: str, trace_ref: str | None) -> str:
    """Appends a compact ``Trace: <file>#<run_id>`` line to ``spec_info`` when tracing is enabled."""
    if not trace_ref:
        return spec_info
    base = (spec_info or "").rstrip()
    line = f"Trace: {trace_ref}"
    return f"{base}\n{line}" if base else line
