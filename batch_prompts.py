"""Batch prompt generation helpers and ComfyUI list-splitter node.

Enables a 1-call LLM -> N sequential ComfyUI runs workflow:
1. ``ComfyLLMProfileRunner`` (with ``batch_count > 1``) boots the local LLM once,
   generates ``N`` prompts inside a structured JSON payload, and unloads VRAM.
2. ``ComfyLLMBatchPromptSplitter`` parses the batch text and emits ``(prompt, seed)``
   with ``OUTPUT_IS_LIST = (True, True, False, False)`` so ComfyUI natively iterates
   downstream image/video nodes sequentially ``1..N`` while keeping diffusion models warm.
"""

from __future__ import annotations

import copy
import json
import math
import re
import secrets
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

try:
    from .llm_common import NODE_CATEGORY
except (ImportError, ValueError):
    from llm_common import NODE_CATEGORY

BATCH_MODES: list[str] = [
    "diverse_variations",
    "sequential_storyboard",
]

SPLITTER_MODES: list[str] = [
    "auto_queue (1-by-1 save)",
    "all (sequential list)",
    "single (by index)",
]

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)\n```", re.DOTALL)
_DELIM_RE = re.compile(
    r"(?:^|\n)\s*(?:===|---)\s*(?:PROMPT|SCENE|SHOT)\s*\d*\s*(?:===|---)\s*\n",
    re.IGNORECASE,
)
_LABELED_HEADER_RE = re.compile(
    r"(?:^|\n)\s*\*{0,2}(?:Prompt|Scene|Shot)\s+\d+\s*[:\-.]\*{0,2}\s*",
    re.IGNORECASE,
)
_BARE_NUMBERED_RE = re.compile(r"(?:^|\n)\s*\d+\.\s+")


def apply_batch_prompt_instruction(
    prompt: str,
    system_prompt: str,
    *,
    batch_count: int,
    batch_mode: str = "diverse_variations",
) -> tuple[str, str]:
    """Appends strict multi-prompt JSON batch instructions when ``batch_count > 1``.

    Returns ``(prompt, system_prompt)`` untouched when ``batch_count <= 1``.
    """
    n = int(batch_count or 1)
    if n <= 1:
        return (prompt, system_prompt)

    if batch_mode == "sequential_storyboard":
        style_rule = (
            f"Generate EXACTLY {n} sequential, continuous storyboard prompts (Shot 1 through Shot {n}) "
            "that progress naturally in time, action, and camera movement while keeping character "
            "identity, wardrobe, and environment 100% consistent across every item."
        )
    else:
        style_rule = (
            f"Generate EXACTLY {n} distinct, creative, non-repetitive variations of the concept, "
            "varying pose, composition, camera angle, lighting, or action while strictly preserving "
            "core subject identity and every required constraint."
        )

    batch_sys_block = (
        "\n\n### MULTI-PROMPT BATCH OUTPUT CONTRACT (MANDATORY)\n"
        f"- {style_rule}\n"
        "- Each entry in `prompts` MUST be a complete, standalone final prompt ready to feed directly "
        "into the target image/video generator (preserve any required reference tags like `<Picture 1>` "
        "or structural sections inside EVERY entry).\n"
        "- Inside JSON strings, use normal single JSON newline escapes (`\\n`), NEVER double-escaped (`\\\\n`).\n"
        "- Return ONLY one valid JSON object with this exact schema and NO surrounding prose or markdown:\n"
        '  {"prompts": ["<full prompt 1>", "<full prompt 2>", ...]}\n'
        f'- The `"prompts"` array MUST contain EXACTLY {n} non-empty strings.'
    )

    batch_user_suffix = (
        f"\n\n[BATCH REQUEST: Produce exactly {n} complete standalone prompts in "
        f'`{batch_mode}` mode as a single JSON object `{{"prompts": [...]}}`.]'
    )

    base_sys = (system_prompt or "").rstrip()
    base_user = (prompt or "").rstrip()
    return (base_user + batch_user_suffix, base_sys + batch_sys_block)


def _repair_double_escaped_newlines(text: str) -> str:
    """Repairs LLM double-escaped newlines (literal ``\\n`` instead of real linebreaks).

    Some local VLMs emit ``\\\\n`` inside JSON batch strings so ``json.loads`` yields
    a single flat line containing literal two-character ``\\n`` sequences, breaking
    sectioned formats like MiniMax H3's 6-section ``subject_definitions:`` layout.
    """
    if "\n" not in text and text.count("\\n") >= 2:
        return text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    return text


def _extract_strings_from_json_obj(obj: Any) -> list[str]:
    """Extracts a clean list of prompt strings from parsed JSON (object or array)."""
    items: list[Any] | None = None
    if isinstance(obj, list):
        items = obj
    elif isinstance(obj, dict):
        for key in ("prompts", "scenes", "shots", "items", "variations", "results"):
            val = obj.get(key)
            if isinstance(val, list):
                items = val
                break
        if items is None:
            # Fallback: if dict has a single list-valued field, use it
            list_vals = [v for v in obj.values() if isinstance(v, list)]
            if len(list_vals) == 1:
                items = list_vals[0]
    if not items:
        return []

    out: list[str] = []
    for entry in items:
        if isinstance(entry, str):
            cleaned = _repair_double_escaped_newlines(entry.strip())
            if cleaned:
                out.append(cleaned)
        elif isinstance(entry, dict):
            for field in ("prompt", "text", "description", "content", "positive_prompt"):
                val = entry.get(field)
                if isinstance(val, str) and val.strip():
                    out.append(_repair_double_escaped_newlines(val.strip()))
                    break
    return out


def _try_parse_embedded_json(text: str) -> list[str]:
    """Finds and decodes the first valid JSON object/array containing prompts."""
    decoder = json.JSONDecoder()
    candidates = [text]
    for match in _FENCE_RE.finditer(text):
        candidates.insert(0, match.group(1).strip())

    for cand in candidates:
        s = cand.strip()
        if not s:
            continue
        # Direct parse first
        try:
            parsed = json.loads(s)
            extracted = _extract_strings_from_json_obj(parsed)
            if extracted:
                return extracted
        except json.JSONDecodeError:
            pass

        # Scan for first '{' or '[' that decodes cleanly
        for idx, ch in enumerate(s):
            if ch not in "{[":
                continue
            try:
                parsed, _ = decoder.raw_decode(s, idx)
                extracted = _extract_strings_from_json_obj(parsed)
                if extracted:
                    return extracted
            except json.JSONDecodeError:
                continue
    return []


def normalize_batch_json_output(raw_text: str) -> str:
    """Repairs a missing trailing ``}`` on truncated JSON batch objects (e.g. ``{"prompts": [...]``).

    Returns ``raw_text`` unchanged when it is already valid JSON or not a recoverable JSON object.
    """
    if not raw_text:
        return raw_text
    s = raw_text.strip()
    if not s.startswith("{") or not s.endswith("]"):
        return raw_text
    try:
        json.loads(s)
        return raw_text
    except json.JSONDecodeError:
        pass
    candidate = s + "}"
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return raw_text
    if _extract_strings_from_json_obj(parsed):
        return candidate
    return raw_text


def parse_batch_prompts(raw_text: str) -> list[str]:
    """Parses 1..N prompts from LLM output (JSON, fenced JSON, delimiter, numbered, or single).

    Never returns an empty list for non-empty input; returns ``[""]`` only if input is blank.
    """
    if not raw_text or not raw_text.strip():
        return [""]

    cleaned = _THINK_RE.sub("", raw_text).strip()
    if not cleaned:
        return [""]

    # 1. JSON object or array (preferred, works with Basalt --grammar)
    from_json = _try_parse_embedded_json(cleaned)
    if from_json:
        return from_json

    # 2. Explicit ===PROMPT=== / ---SCENE--- delimiters
    if _DELIM_RE.search(cleaned):
        parts = [p.strip() for p in _DELIM_RE.split(cleaned) if p.strip()]
        if parts:
            return parts

    # 3. Numbered blocks:
    #    - Explicit "Prompt 1:" / "Scene 1:" / "Shot 1:" headers anywhere when >= 2 match.
    #    - Bare "1. ... \n 2. ..." ONLY when text starts directly with "1. " (prevents
    #      false splits on single prompts like "Keep rules:\n1. Keep face\n2. Change dress").
    for regex, require_start_zero in ((_LABELED_HEADER_RE, False), (_BARE_NUMBERED_RE, True)):
        matches = list(regex.finditer(cleaned))
        if len(matches) >= 2 and (not require_start_zero or matches[0].start() == 0):
            blocks: list[str] = []
            for idx, m in enumerate(matches):
                start = m.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
                chunk = cleaned[start:end].strip()
                if chunk:
                    blocks.append(chunk)
            if len(blocks) >= 2:
                return blocks

    # 4. Safe fallback: treat entire cleaned text as a single prompt
    return [cleaned]


def format_numbered_preview(
    prompts: list[str],
    seeds: list[int],
    *,
    active_index: int | None = None,
) -> str:
    """Formats a readable numbered markdown preview of parsed batch prompts."""
    header = f"Batch Prompts ({len(prompts)} total)"
    if active_index is not None and 0 <= active_index < len(prompts):
        seed_info = f", seed={seeds[active_index]}" if active_index < len(seeds) else ""
        header += f" — ACTIVE: #{active_index + 1} (index={active_index}{seed_info})"
    lines = [f"{header}:"]
    for i, p in enumerate(prompts):
        seed_str = f" | seed={seeds[i]}" if i < len(seeds) else ""
        marker = " [ACTIVE]" if active_index == i else ""
        lines.append(f"\n### #{i + 1}{seed_str}{marker}\n{p}")
    return "\n".join(lines).strip()


def _is_link_ref(val: Any) -> bool:
    return isinstance(val, list) and len(val) == 2 and isinstance(val[0], str)


def _active_subgraph_nodes(
    api_prompt: dict[str, Any],
    target_outputs: Sequence[str] | None = None,
) -> set[str]:
    """Returns node IDs needed to compute ``target_outputs`` (or all nodes when ``None``)."""
    if target_outputs is None:
        return set(api_prompt.keys())

    active: set[str] = {str(t) for t in target_outputs if str(t) in api_prompt}
    stack = list(active)
    while stack:
        cur = stack.pop()
        spec = api_prompt.get(cur)
        if not isinstance(spec, dict):
            continue
        for val in (spec.get("inputs") or {}).values():
            if _is_link_ref(val):
                src = val[0]
                if src in api_prompt and src not in active:
                    active.add(src)
                    stack.append(src)
    return active


def _splitter_list_outputs_consumed(
    api_prompt: dict[str, Any],
    splitter_id: str | int,
    active_nodes: set[str] | None = None,
) -> bool:
    """Returns True when an active downstream node consumes splitter list outputs (slot 0 ``prompt`` or slot 1 ``seed``).

    When the user clicks Run on ``Active Prompt Preview`` (wired to scalar slot 3 ``numbered_preview``),
    only scalar/preview outputs are in ``active_nodes``, so auto-queuing items #2..#N must be skipped.
    """
    uid = str(splitter_id)
    scope = active_nodes if active_nodes is not None else set(api_prompt.keys())
    for nid in scope:
        if nid == uid:
            continue
        spec = api_prompt.get(nid)
        if not isinstance(spec, dict):
            continue
        for val in (spec.get("inputs") or {}).values():
            if _is_link_ref(val) and val[0] == uid and val[1] in (0, 1):
                return True
    return False


def build_dispatched_item_prompt(
    api_prompt: dict[str, Any],
    splitter_id: str | int,
    item_prompt: str,
    item_seed: int,
    *,
    target_outputs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Builds a standalone ComfyUI API prompt for a single batch item with LLM pruned out.

    - Replaces ``splitter.batch_text`` with the literal JSON-wrapped prompt (breaking the
      upstream link to ``ComfyLLMProfileRunner`` so the LLM CANNOT re-run or reboot).
    - Prunes all nodes unreachable from downstream consumers of ``splitter_id`` (and when
      ``target_outputs`` is given for partial execution, restricts downstream to those targets).
    - Forces ``mode = "single (by index)"`` + ``index = 0`` to prevent recursive dispatch.
    - Assigns ``item_seed`` to ``splitter.base_seed`` and any unlinked downstream latent
      seed node (``RandomNoise``, ``KSampler``, ``KSamplerAdvanced``, ``Seed (rgthree)``).
    """
    uid = str(splitter_id)
    if uid not in api_prompt:
        raise KeyError(f"Splitter node '{uid}' not found in API prompt")

    cloned: dict[str, Any] = copy.deepcopy(api_prompt)
    sp_inputs = cloned[uid].setdefault("inputs", {})
    sp_inputs["batch_text"] = json.dumps({"prompts": [item_prompt]}, ensure_ascii=False)
    sp_inputs["mode"] = "single (by index)"
    sp_inputs["index"] = 0
    sp_inputs["base_seed"] = int(item_seed)
    sp_inputs["export_json_path"] = ""

    # Build directed graph edges after breaking the upstream batch_text link
    children: dict[str, set[str]] = {}
    parents: dict[str, set[str]] = {}
    for nid, spec in cloned.items():
        if not isinstance(spec, dict):
            continue
        for val in (spec.get("inputs") or {}).values():
            if _is_link_ref(val):
                src = val[0]
                children.setdefault(src, set()).add(nid)
                parents.setdefault(nid, set()).add(src)

    # 1. Forward BFS from splitter -> downstream consumers (narrowed to target_outputs on partial runs)
    downstream: set[str] = {uid}
    stack = [uid]
    while stack:
        cur = stack.pop()
        for nxt in children.get(cur, ()):
            if nxt not in downstream:
                downstream.add(nxt)
                stack.append(nxt)

    if target_outputs is not None:
        active = _active_subgraph_nodes(cloned, target_outputs)
        downstream = (downstream & active) | {uid}

    # 2. Backward BFS from downstream -> all required model/ref/seed dependencies (excludes pruned LLM!)
    keep: set[str] = set(downstream)
    bstack = list(downstream)
    while bstack:
        cur = bstack.pop()
        for par in parents.get(cur, ()):
            if par not in keep:
                keep.add(par)
                bstack.append(par)

    pruned: dict[str, Any] = {nid: cloned[nid] for nid in cloned if nid in keep}

    # 3. Assign item_seed to any unlinked downstream latent seed widget so every queued clip gets its own seed
    for spec in pruned.values():
        if not isinstance(spec, dict):
            continue
        ctype = str(spec.get("class_type") or "")
        inp = spec.get("inputs")
        if not isinstance(inp, dict):
            continue
        if ctype == "RandomNoise" and not _is_link_ref(inp.get("noise_seed")):
            inp["noise_seed"] = int(item_seed)
        elif (
            ctype in ("KSampler", "KSamplerAdvanced") and not _is_link_ref(inp.get("seed"))
        ) or ctype == "Seed (rgthree)":
            inp["seed"] = int(item_seed)

    return pruned


class _ActiveExecutionContext(NamedTuple):
    outputs_to_execute: list[str] | None = None
    client_id: str | None = None
    port: int = 8188
    parent_number: float | None = None
    next_pending_number: float | None = None


def _parse_finite_queue_number(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def compute_followup_queue_numbers(
    parent_number: float | None,
    followup_count: int,
    *,
    next_pending_number: float | None = None,
) -> list[float | None]:
    """Computes strictly ascending ComfyUI queue numbers right after ``parent_number``.

    ComfyUI's ``PromptQueue`` is a min-heap ordered by ``float(number)`` where user clicks
    receive consecutive integers (``0, 1, 2, ...`` or negative integers for Queue Front).
    Assigning fractional offsets in ``(parent_number, min(parent_number + 1, next_pending))``
    keeps follow-up clips ``#2..#N`` contiguous right after clip ``#1`` for the same image
    instead of pushing them behind later user-queued images, while preserving ``#2 < #3 < ...``
    order and respecting any earlier Queue Front jobs.
    """
    n = int(followup_count)
    if n <= 0:
        return []
    base = _parse_finite_queue_number(parent_number)
    if base is None:
        return [None] * n

    next_num = _parse_finite_queue_number(next_pending_number)
    gap = 1.0 if next_num is None else min(1.0, next_num - base)
    if gap <= 0.0:
        return [None] * n

    if (n + 1) * 1e-4 < gap:
        if base.is_integer():
            return [round(base + i * 1e-4, 6) for i in range(1, n + 1)]
        return [base + i * 1e-4 for i in range(1, n + 1)]

    step = gap / (n + 1)
    return [base + i * step for i in range(1, n + 1)]


def _resolve_active_execution_context() -> _ActiveExecutionContext:
    """Reads live execution & queue context from ComfyUI's PromptServer if running."""
    outputs_to_execute: list[str] | None = None
    client_id: str | None = None
    port = 8188
    parent_number: float | None = None
    next_pending_number: float | None = None

    try:
        import server  # type: ignore[import-not-found]

        inst = getattr(getattr(server, "PromptServer", None), "instance", None)
        if inst is None:
            return _ActiveExecutionContext()

        raw_port = getattr(inst, "port", 8188)
        if raw_port is not None:
            parsed_port = int(raw_port)
            if parsed_port > 0:
                port = parsed_port

        raw_cid = getattr(inst, "client_id", None)
        if isinstance(raw_cid, str) and raw_cid.strip():
            client_id = raw_cid.strip()

        cur_pid: str | None = None
        try:
            import execution  # type: ignore[import-not-found]

            pid_var = getattr(execution, "current_prompt_id", None)
            if pid_var is not None and hasattr(pid_var, "get"):
                got_pid = pid_var.get(None)
                if isinstance(got_pid, str) and got_pid:
                    cur_pid = got_pid
        except Exception:
            pass

        pq = getattr(inst, "prompt_queue", None)
        if pq is not None and hasattr(pq, "get_current_queue"):
            running, pending = pq.get_current_queue()
            matched = None
            if cur_pid:
                for item in running:
                    if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == cur_pid:
                        matched = item
                        break
            if matched is None and len(running) == 1 and isinstance(running[0], (list, tuple)):
                matched = running[0]
            if matched is not None:
                if len(matched) >= 1:
                    parent_number = _parse_finite_queue_number(matched[0])
                if len(matched) >= 4 and isinstance(matched[3], dict):
                    item_cid = matched[3].get("client_id")
                    if isinstance(item_cid, str) and item_cid.strip():
                        client_id = item_cid.strip()
                if len(matched) >= 5 and isinstance(matched[4], (list, tuple, set)):
                    outputs_to_execute = [str(x) for x in matched[4]]
            if parent_number is not None and isinstance(pending, (list, tuple)):
                higher: list[float] = []
                for item in pending:
                    if isinstance(item, (list, tuple)) and len(item) >= 1:
                        p_num = _parse_finite_queue_number(item[0])
                        if p_num is not None and p_num > parent_number:
                            higher.append(p_num)
                if higher:
                    next_pending_number = min(higher)
    except (ImportError, TypeError, ValueError, AttributeError):
        return _ActiveExecutionContext()

    return _ActiveExecutionContext(
        outputs_to_execute=outputs_to_execute,
        client_id=client_id,
        port=port,
        parent_number=parent_number,
        next_pending_number=next_pending_number,
    )


def _resolve_comfy_server_port() -> int:
    return _resolve_active_execution_context().port


def enqueue_comfy_prompt(
    api_prompt: dict[str, Any],
    *,
    extra_pnginfo: dict[str, Any] | None = None,
    client_id: str | None = None,
    partial_execution_targets: Sequence[str] | None = None,
    number: float | None = None,
    port: int | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Submits a pruned follow-up job to the live local ComfyUI ``/api/prompt`` queue."""
    target_port = int(port) if port and int(port) > 0 else _resolve_comfy_server_port()
    body: dict[str, Any] = {"prompt": api_prompt}
    q_num = _parse_finite_queue_number(number)
    if q_num is not None:
        body["number"] = q_num
    if client_id and str(client_id).strip():
        body["client_id"] = str(client_id).strip()
    if extra_pnginfo:
        body["extra_data"] = {"extra_pnginfo": extra_pnginfo}
    if partial_execution_targets is not None:
        valid_targets = [str(t) for t in partial_execution_targets if str(t) in api_prompt]
        if valid_targets:
            body["partial_execution_targets"] = valid_targets
    req = urllib.request.Request(
        f"http://127.0.0.1:{target_port}/api/prompt",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ComfyLLMBatchPromptSplitter:
    """Splits a 1-call LLM batch response into 1-by-1 auto-queued jobs or an in-memory list."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "batch_text": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": 'Multi-prompt output from ComfyLLMProfileRunner (JSON {"prompts": [...]}, delimiter, or numbered list).',
                    },
                ),
                "mode": (
                    SPLITTER_MODES,
                    {
                        "default": "auto_queue (1-by-1 save)",
                        "tooltip": (
                            "auto_queue (1-by-1 save) [RECOMMENDED FOR VIDEO]: click Run ONCE (Batch Count=1, LLM seed randomize OK). "
                            "LLM boots once for N prompts; item #1 runs & saves immediately while items #2..#N are auto-queued "
                            "with LLM pruned out (0 LLM reboots, 1x RAM peak, each video saved immediately with its own random latent seed). "
                            "all (sequential list) [FAST FOR IMAGES]: emit all N prompts in-memory in 1 Queue item. "
                            "single (by index): emit only prompt[index]."
                        ),
                    },
                ),
                "index": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 999,
                        "control_after_generate": True,
                        "tooltip": "0-based prompt index used when mode='single (by index)' (wraps modulo count).",
                    },
                ),
                "base_seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "tooltip": "Seed for item 0 (in auto_queue mode, items 1..N-1 get fresh random seeds unless seed_step=0).",
                    },
                ),
                "seed_step": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "max": 1000000,
                        "tooltip": "0 = reuse base_seed for every item (A/B comparison); >0 = distinct seeds (random per clip in auto_queue, +seed_step in list mode).",
                    },
                ),
                "max_items": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 100,
                        "tooltip": "0 = emit all parsed prompts; >0 caps output to the first max_items entries.",
                    },
                ),
            },
            "optional": {
                "export_json_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional file path to save parsed prompts + seeds as UTF-8 JSON for review or CLI batch reuse.",
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("STRING", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "seed", "count", "numbered_preview")
    OUTPUT_IS_LIST = (True, True, False, False)
    FUNCTION = "split"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Parses a 1-call LLM multi-prompt batch (JSON / delimiter / numbered list). "
        "In auto_queue (1-by-1 save) mode, 1 Run click boots LLM once, renders & saves "
        "clip #1 immediately, and auto-queues clips #2..#N with LLM pruned out and fresh random latent seeds."
    )

    @classmethod
    def IS_CHANGED(
        cls,
        batch_text: str = "",
        mode: str = "auto_queue (1-by-1 save)",
        index: int = 0,
        base_seed: int = 42,
        seed_step: int = 1,
        max_items: int = 0,
        export_json_path: str = "",
        prompt: dict[str, Any] | None = None,
        extra_pnginfo: dict[str, Any] | None = None,
        unique_id: str | None = None,
    ) -> Any:
        """Prevents stale preview-only cache from suppressing auto-queue on a subsequent Main Run.

        When the user clicks Run on ``Active Prompt Preview`` first, ComfyUI caches this node
        after skipping ``auto_queue``. On the next full Main Run (with cached LLM output), returning
        ``float('nan')`` when list outputs are actively consumed forces ``split()`` to re-run and
        dispatch items #2..#N while keeping ``ComfyLLMProfileRunner`` cached (0 LLM reboots).
        """
        if mode != "auto_queue (1-by-1 save)":
            return ""
        if isinstance(prompt, dict) and unique_id is not None and str(unique_id) in prompt:
            ctx = _resolve_active_execution_context()
            active_nodes = _active_subgraph_nodes(prompt, ctx.outputs_to_execute)
            if not _splitter_list_outputs_consumed(prompt, str(unique_id), active_nodes):
                return "preview_only"
        return float("nan")

    def split(
        self,
        batch_text: str,
        mode: str = "auto_queue (1-by-1 save)",
        index: int = 0,
        base_seed: int = 42,
        seed_step: int = 1,
        max_items: int = 0,
        export_json_path: str = "",
        prompt: dict[str, Any] | None = None,
        extra_pnginfo: dict[str, Any] | None = None,
        unique_id: str | None = None,
    ) -> tuple[list[str], list[int], int, str]:
        prompts = parse_batch_prompts(batch_text)
        if max_items and max_items > 0:
            prompts = prompts[: int(max_items)]

        is_auto_queue = mode == "auto_queue (1-by-1 save)"
        is_single = mode == "single (by index)"

        if is_auto_queue and len(prompts) > 1:
            if int(seed_step) == 0:
                all_seeds = [int(base_seed)] * len(prompts)
            else:
                all_seeds = [int(base_seed)] + [secrets.randbelow((1 << 53) - 1) + 1 for _ in range(len(prompts) - 1)]
        else:
            all_seeds = [int(base_seed) + i * int(seed_step) for i in range(len(prompts))]

        selected = 0 if is_auto_queue else (int(index) % len(prompts) if is_single else None)
        preview = format_numbered_preview(prompts, all_seeds, active_index=selected)

        if export_json_path and export_json_path.strip():
            try:
                out_path = Path(export_json_path.strip()).expanduser()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "count": len(prompts),
                    "mode": mode,
                    "prompts": prompts,
                    "seeds": all_seeds,
                    "items": [{"index": i, "seed": all_seeds[i], "prompt": prompts[i]} for i in range(len(prompts))],
                }
                out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except OSError as exc:
                print(f"[ComfyLLM BatchSplitter] Warning: Could not export batch JSON to '{export_json_path}': {exc}")

        if is_auto_queue and len(prompts) > 1 and isinstance(prompt, dict) and unique_id is not None:
            uid_str = str(unique_id)
            if uid_str in prompt:
                ctx = _resolve_active_execution_context()
                active_nodes = _active_subgraph_nodes(prompt, ctx.outputs_to_execute)
                if not _splitter_list_outputs_consumed(prompt, uid_str, active_nodes):
                    print(
                        f"[ComfyLLM BatchSplitter] Active execution targets only scalar/preview output(s); "
                        f"skipping auto-queue of items #2..#{len(prompts)}."
                    )
                else:
                    followup_numbers = compute_followup_queue_numbers(
                        ctx.parent_number,
                        len(prompts) - 1,
                        next_pending_number=ctx.next_pending_number,
                    )
                    queued = 0
                    for i in range(1, len(prompts)):
                        sub_prompt = build_dispatched_item_prompt(
                            prompt,
                            uid_str,
                            prompts[i],
                            all_seeds[i],
                            target_outputs=ctx.outputs_to_execute,
                        )
                        q_num = followup_numbers[i - 1]
                        res = enqueue_comfy_prompt(
                            sub_prompt,
                            extra_pnginfo=extra_pnginfo,
                            client_id=ctx.client_id,
                            partial_execution_targets=ctx.outputs_to_execute,
                            number=q_num,
                            port=ctx.port,
                        )
                        queued += 1
                        qnum_str = f", number={q_num}" if q_num is not None else ""
                        print(
                            f"[ComfyLLM BatchSplitter] Auto-queued item #{i + 1}/{len(prompts)} "
                            f"(seed={all_seeds[i]}{qnum_str}, prompt_id={res.get('prompt_id')})"
                        )
                    print(
                        f"[ComfyLLM BatchSplitter] Running item #1/{len(prompts)} now; "
                        f"{queued} follow-up jobs queued with LLM pruned out."
                    )

        if selected is not None:
            return ([prompts[selected]], [all_seeds[selected]], len(prompts), preview)

        return (prompts, all_seeds, len(prompts), preview)
