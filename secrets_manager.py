"""Persistent Secrets & API Token Manager for ComfyUI-LLM.

Safely persists Hugging Face tokens and API keys locally in the ComfyUI user folder
with restrictive file permissions so secrets are never stored inside workflow JSONs.
Transparently reads legacy ``comfyllama_secrets.json`` entries when migrating.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

_PRIMARY_FILENAME = "comfyllm_secrets.json"
_LEGACY_FILENAME = "comfyllama_secrets.json"


def _get_secrets_paths() -> tuple[Path, Path]:
    """Returns ``(primary_path, legacy_path)`` in ComfyUI ``user/default`` (or extension root fallback)."""
    try:
        import folder_paths  # type: ignore[import-not-found]

        base_dir = Path(folder_paths.base_path)
        user_dir = base_dir / "user" / "default"
        user_dir.mkdir(parents=True, exist_ok=True)
        return (user_dir / _PRIMARY_FILENAME, user_dir / _LEGACY_FILENAME)
    except Exception:
        pass

    ext_dir = Path(__file__).resolve().parent
    return (ext_dir / f".{_PRIMARY_FILENAME}", ext_dir / f".{_LEGACY_FILENAME}")


def _get_secrets_file_path() -> Path:
    return _get_secrets_paths()[0]


def _read_json_dict(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}
    except Exception:
        pass
    return {}


def save_secret(key: str, value: str) -> None:
    """Saves a secret key/token to the local persistent cache."""
    val = value.strip() if value else ""
    if not val:
        return

    try:
        primary, legacy = _get_secrets_paths()
        data = _read_json_dict(legacy)
        data.update(_read_json_dict(primary))
        data[key] = val
        primary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if os.name == "posix":
            try:
                os.chmod(primary, 0o600)
            except OSError:
                pass
    except Exception as exc:
        print(f"[ComfyLLM-Secrets] Notice: Could not save secret cache ({exc})")


def get_secret(key: str) -> str:
    """Retrieves a secret with fallback cascade: local cache (new -> legacy) -> HF CLI -> env vars."""
    primary, legacy = _get_secrets_paths()
    for path in (primary, legacy):
        val = _read_json_dict(path).get(key, "").strip()
        if val:
            return val

    if key in ("hf_token", "HF_TOKEN"):
        try:
            hf_home = Path.home() / ".cache" / "huggingface" / "token"
            if hf_home.exists():
                tok = hf_home.read_text(encoding="utf-8").strip()
                if tok:
                    return tok
        except Exception:
            pass

    env_map = {
        "hf_token": ["HF_TOKEN", "HUGGINGFACE_TOKEN"],
        "openrouter_api_key": ["OPENROUTER_API_KEY"],
        "deepseek_api_key": ["DEEPSEEK_API_KEY"],
        "groq_api_key": ["GROQ_API_KEY"],
        "openai_api_key": ["OPENAI_API_KEY"],
    }

    for env_var in env_map.get(key, [key.upper()]):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val

    return ""
