"""Shared Prompt & System Prompt Preset Architect for ComfyUI-LLM inference nodes.

Loads canonical presets from ``configs/system_prompts.toml`` with non-destructive
user overrides from ``configs/system_prompts.local.toml``, merges ``tasks`` +
``models`` into one unified ``prompt_preset`` dropdown with ``Manual (Use system_prompt)``
fallback, keeps ``system_prompt`` static for KV/prefix caching, places truncated
``web_context`` inside ``<reference_docs>`` in ``user_prompt``, and resolves
model/format conflicts cleanly.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import tomllib

try:
    from .web_knowledge import search_web_knowledge
except (ImportError, ValueError):
    from web_knowledge import search_web_knowledge

_CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
_PLACEHOLDER_TOKEN_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")

MANUAL_PRESET_LABEL = "Manual (Use system_prompt)"
TASK_PRESET_PREFIX = "Task: "
REF_MODE_AUTO = "auto (Model Default)"
REF_MODE_TARGET_REFS = "target_sees_refs (Pointer + Delta)"
REF_MODE_VLM_ONLY = "vlm_inspiration_only (Describe for T2I)"
REF_MODE_OFF = "off (Legacy)"
REF_IMAGE_MODES: tuple[str, ...] = (
    REF_MODE_AUTO,
    REF_MODE_TARGET_REFS,
    REF_MODE_VLM_ONLY,
    REF_MODE_OFF,
)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_prompt_presets() -> dict[str, dict[str, dict[str, Any]]]:
    """Loads ``configs/system_prompts.toml`` merged with optional ``configs/system_prompts.local.toml``."""
    base_path = _CONFIGS_DIR / "system_prompts.toml"
    local_path = _CONFIGS_DIR / "system_prompts.local.toml"

    data: dict[str, Any] = {}
    if base_path.is_file():
        with base_path.open("rb") as fp:
            data = tomllib.load(fp)
    if local_path.is_file():
        try:
            with local_path.open("rb") as fp:
                local_data = tomllib.load(fp)
            data = _deep_merge(data, local_data)
        except Exception as exc:
            print(f"[prompt_architect] Warning: Failed parsing system_prompts.local.toml: {exc}")

    return {
        "tasks": data.get("tasks") or {},
        "models": data.get("models") or {},
        "output_formats": data.get("output_formats") or {},
        "policies": data.get("policies") or {},
    }


def _find_entry_by_label(section: dict[str, dict[str, Any]], selection: str) -> tuple[str, dict[str, Any]]:
    if selection in section:
        return selection, section[selection]
    for key, val in section.items():
        if val.get("label") == selection:
            return key, val
    if section:
        first_key = next(iter(section))
        return first_key, section[first_key]
    return ("default", {})


def _truncate_web_context(raw: str, max_chars: int) -> tuple[str, bool]:
    text = (raw or "").strip()
    if not text:
        return ("", False)
    limit = max(200, int(max_chars))
    if len(text) <= limit:
        return (text, False)

    clipped = text[:limit]
    # Prefer cutting cleanly at paragraph/line boundary when possible
    last_break = max(clipped.rfind("\n\n"), clipped.rfind("\n"), clipped.rfind(". "))
    if last_break > int(limit * 0.6):
        clipped = clipped[:last_break].rstrip()
    return (f"{clipped}\n\n[... truncated at {limit} chars for context window safety ...]", True)


def _substitute_template(template: str, text_values: dict[str, str]) -> str:
    """Single-pass non-recursive substitution matching legacyPromptBuilder aliases safely."""
    s1 = text_values.get("text_1", "")
    s2 = text_values.get("text_2", "")
    s3 = text_values.get("text_3", "")
    s4 = text_values.get("text_4", "")
    s5 = text_values.get("text_5", "")

    lookup = {
        "text_1": s1,
        "text1": s1,
        "var1": s1,
        "input": s1,
        "target_model": s1,
        "query": s1,
        "text_2": s2,
        "text2": s2,
        "var2": s2,
        "context": s2,
        "motion_style": s2,
        "doc": s2,
        "text_3": s3,
        "text3": s3,
        "var3": s3,
        "instruction": s3,
        "text_4": s4,
        "text4": s4,
        "var4": s4,
        "text_5": s5,
        "text5": s5,
        "var5": s5,
    }
    if not template:
        return ""
    if not any(m.group(1) in lookup for m in _PLACEHOLDER_TOKEN_RE.finditer(template)):
        return template.strip()
    return _PLACEHOLDER_TOKEN_RE.sub(lambda m: lookup.get(m.group(1), m.group(0)), template).strip()


def _build_priority_hierarchy_rule(*, is_unknown_or_generic: bool, suppress_apology: bool = False) -> str:
    """Static KV-cache-safe arbitration block: curated TOML backbone + selective web patch vs. web-first."""
    silent_note = (
        " Arbitrate silently inside thinking (if enabled) and output ONLY the clean final text without meta-commentary."
        if suppress_apology
        else ""
    )
    if is_unknown_or_generic:
        return (
            "Authoritative Priority Hierarchy: Custom Rules > <reference_docs> inside user prompt (when provided) > "
            f"Task & General Guidelines > Output Format.{silent_note}"
        )
    return (
        "Authoritative Priority Hierarchy: Custom Rules > Target Model Rules (architectural backbone) > "
        "Selective <reference_docs> Patch > Output Format. "
        "Treat <reference_docs> strictly as a selective patch layered onto Target Model Rules: apply ONLY verified "
        "newer version specs, concrete LoRA/node triggers, or official parameters not yet in Target Model Rules; "
        "IGNORE generic blog filler, tag slop (e.g. 'masterpiece, 8k, best quality'), or negative-prompt advice "
        f"that contradicts Target Model Rules.{silent_note}"
    )


def _resolve_effective_ref_mode(
    *,
    model_spec: dict[str, Any],
    image_count: int,
    ref_image_mode: str,
    declared_slots: list[int] | None = None,
) -> str:
    """Resolves effective reference grounding mode:
    'off' | 'vlm_inspiration_only' | 'target_sees_refs' | 'target_sees_refs_text_only'.
    """
    sel = (ref_image_mode or "").strip()
    if image_count <= 0:
        if not declared_slots:
            return "off"
        if sel in (REF_MODE_OFF, "off", "legacy", REF_MODE_VLM_ONLY, "vlm_inspiration_only", "vlm_only"):
            return "off"
        if sel in (REF_MODE_TARGET_REFS, "target_sees_refs", "pointer") or bool(
            model_spec.get("default_target_sees_refs", False)
        ):
            return "target_sees_refs_text_only"
        return "off"
    if sel in (REF_MODE_OFF, "off", "legacy"):
        return "off"
    if sel in (REF_MODE_VLM_ONLY, "vlm_inspiration_only", "vlm_only"):
        return "vlm_inspiration_only"
    if sel in (REF_MODE_TARGET_REFS, "target_sees_refs", "pointer"):
        return "target_sees_refs"
    # Auto (Model Default): only enable pointer grounding when the target model preset receives ref images
    if bool(model_spec.get("default_target_sees_refs", False)):
        return "target_sees_refs"
    return "vlm_inspiration_only"


_VIDEO_REF_HINT_RE = re.compile(
    r"(?:<\s*video\s*\d*\s*>|\bvideo\s*1\b|\bvideo\s+continuation\b|\bcontext\s+video\b|\btiếp\s+nối\s+video\b)",
    re.IGNORECASE,
)
_AUDIO_REF_HINT_RE = re.compile(
    r"(?:<\s*audio\s*\d*\s*>|\baudio\s*1\b|\blip[- ]?sync\b|\bvoice[- ]?clone\b|\bgiọng\s+hát\b|\bnhạc\s+nền\s+tham\s+chiếu\b)",
    re.IGNORECASE,
)
_TEXT_REF_RANGE_RE = re.compile(
    r"(?:<\s*(?:picture|image)\s*(\d{1,2})\s*(?:\.\.|-|–|to)\s*(\d{1,2})\s*>|"
    r"\b(?:picture|image|ảnh|slot|ref)\s*(?:số\s*)?(\d{1,2})\s*(?:\.\.|-|–)\s*(\d{1,2})\b)",
    re.IGNORECASE,
)
_TEXT_REF_LIST_RE = re.compile(
    r"<\s*(?:picture|image)\s*(\d{1,2}(?:\s*,\s*\d{1,2})+)\s*>",
    re.IGNORECASE,
)
_TEXT_REF_SINGLE_RE = re.compile(
    r"(?:<\s*(?:picture|image)\s*(\d{1,2})\s*>|\b(?:picture|image)\s*(\d{1,2})\b|\b(?:ảnh|slot|ref)\s*(?:số\s*)?(\d{1,2})\b)",
    re.IGNORECASE,
)
_TEXT_REF_ORDINAL_RE = re.compile(
    r"\b(?:the\s+)?(first|second|third|fourth)\s+image\b",
    re.IGNORECASE,
)
_ORDINAL_SLOT_MAP = {"first": 1, "second": 2, "third": 3, "fourth": 4}


def _detect_text_declared_refs(prompt_text: str, custom_rules: str = "") -> list[int]:
    """Detects explicit reference slot citations (e.g. ``<Picture 1..3>``, ``<image1>``, ``Image1``, ``ảnh 1``)
    so text-only LLM enhancement still applies target-ref pointer guardrails without wiring pixels into VLM.
    """
    combined = f"{prompt_text or ''}\n{custom_rules or ''}"
    if not combined.strip():
        return []
    slots: set[int] = set()
    for m in _TEXT_REF_RANGE_RE.finditer(combined):
        lo_s = m.group(1) or m.group(3)
        hi_s = m.group(2) or m.group(4)
        if lo_s and hi_s:
            lo, hi = int(lo_s), int(hi_s)
            if 1 <= lo <= hi <= 12:
                slots.update(range(lo, hi + 1))
    for m in _TEXT_REF_LIST_RE.finditer(combined):
        for tok in re.findall(r"\d{1,2}", m.group(1)):
            val = int(tok)
            if 1 <= val <= 12:
                slots.add(val)
    for m in _TEXT_REF_SINGLE_RE.finditer(combined):
        num_s = m.group(1) or m.group(2) or m.group(3)
        if num_s:
            val = int(num_s)
            if 1 <= val <= 12:
                slots.add(val)
    for m in _TEXT_REF_ORDINAL_RE.finditer(combined):
        idx = _ORDINAL_SLOT_MAP.get(m.group(1).lower())
        if idx is not None:
            slots.add(idx)
    return sorted(slots)


def _detect_av_ref_hints(prompt_text: str, custom_rules: str = "") -> tuple[bool, bool]:
    """Returns ``(has_video_ref, has_audio_ref)`` independently so neither triggers phantom labels for the other."""
    combined = f"{prompt_text or ''}\n{custom_rules or ''}"
    return (bool(_VIDEO_REF_HINT_RE.search(combined)), bool(_AUDIO_REF_HINT_RE.search(combined)))


def _build_ref_grounding_directives(
    *,
    model_id: str,
    model_spec: dict[str, Any],
    task_id: str,
    image_count: int,
    ref_image_mode: str,
    user_prompt_raw: str = "",
    custom_rules: str = "",
) -> tuple[str, str, str, str]:
    """Builds KV-cache-safe ``(effective_mode, sys_appendix, user_prefix, slot_summary)``."""
    if task_id == "reverse_caption":
        return ("off", "", "", "none")

    declared_slots = _detect_text_declared_refs(user_prompt_raw, custom_rules) if image_count <= 0 else []
    effective = _resolve_effective_ref_mode(
        model_spec=model_spec,
        image_count=image_count,
        ref_image_mode=ref_image_mode,
        declared_slots=declared_slots,
    )
    if effective == "off":
        return ("off", "", "", "none")

    if effective == "target_sees_refs_text_only":
        gmode = str(model_spec.get("ref_grounding_mode") or "edit_delta_ordinal").strip()
        tok_fmt = str(model_spec.get("ref_token_format") or "").strip()
        if gmode == "none":
            gmode = "edit_delta_ordinal"

        no_pixels_rule = (
            "Text-Only Ref Mode (LLM Sees No Pixels — Target Model Directly Sees All Referenced Images):\n"
            "- You are enhancing in fast text-only mode without viewing the reference image pixels, while the target generator WILL read every referenced slot directly.\n"
            "- NEVER invent, guess, or fabricate unseen physical traits (face shape, hairstyle/color, age, skin details, body build, clothing colors/patterns, logos, or accessories) for any referenced subject/slot beyond what the user explicitly writes.\n"
            "- NEVER inject unrequested film stocks, camera clichés, or skin-aging words (`35mm documentary`, `Kodak Portra`, `visible skin pores`, `fine film grain`) or force extreme unseen head-angle turns unless explicitly requested by the user.\n"
            "- Respect the user's exact slot-to-subject assignments verbatim (never swap, renumber, or drop any declared reference slot).\n"
            "- If a user assigns multiple slots to one subject (e.g. `<Picture 1..3>`), anchor that `<Subject N>` cleanly to all assigned slots in one brief clause without describing unseen details."
        )
        slot_labels = (
            ", ".join(tok_fmt.format(i=i) for i in declared_slots)
            if tok_fmt
            else f"{len(declared_slots)} declared image(s)"
        )
        if gmode == "anchor_subject":
            has_vid_ref, has_aud_ref = _detect_av_ref_hints(user_prompt_raw, custom_rules)
            sys_block = (
                f"{no_pixels_rule}\n"
                "- Define each `<Subject N>` in ONE short clause pointing to its declared `<Picture N>` slot(s) "
                "(e.g. `<Subject 1>: One single woman, identity only from <Picture 1>, <Picture 2>, and <Picture 3>.`, "
                "keeping 1–2 user-stated distinguishing traits when 2+ similar-gender people appear). For simple identity sheets, "
                "omit `2x2 multi-view sheet`/`collage` wording unless explicitly targeting labeled panels.\n"
                "- Anti-Cloning Lock & Affirmative Framing (No Negatives at CFG=1): in `[reference generation]` mode, list ONLY "
                "`<Subject N>` lines in `retention_analysis:` (NEVER mark a sheet `<Picture N>: fully_preserved` alongside `<Subject N>`), "
                "refer ONLY to `<Subject N>` inside `detailed_description:` (do not re-cite `<Picture N>`), state the exact total "
                "headcount affirmatively in a single continuous uncut live-action frame at the start of `[Shot 1]` (NEVER emit "
                "negative ban lists like `no split panels`, `no grid`, `no duplicate face/character`, or `no third person`), "
                "and keep shared-object contacts and 3D camera/body geometry physically non-contradictory.\n"
                "- Use `[reference generation]` (not `[keyframe completion]`) unless the user explicitly asks to animate directly from a starting frame.\n"
                "- Only cite `<Video N>`/`<Audio N>` when explicitly requested by the user; NEVER invent unmentioned `<Audio 1>` or `<Video 1>` entries.\n"
                "- Invest rich detail strictly in the new scene, staging, interactions, action physics, camera motion, lighting, and soundscape (~260–400 words)."
            )
            if has_vid_ref and has_aud_ref:
                av_note = "Preserve <Video N> and <Audio N> referenced by the user."
            elif has_vid_ref:
                av_note = (
                    "Preserve <Video N> referenced by the user; no audio ref is attached (do NOT invent <Audio 1>)."
                )
            elif has_aud_ref:
                av_note = (
                    "Preserve <Audio N> referenced by the user; no video ref is attached (do NOT invent <Video 1>)."
                )
            else:
                av_note = "No <Video N> or <Audio N> attached — do NOT invent video/audio labels."
            user_prefix = (
                f"[Text-Only Target Refs (LLM sees no pixels; target model sees all slots directly): {slot_labels}. "
                f"Preserve exact user slot mapping verbatim; NEVER invent unseen appearance traits. {av_note}]"
            )
            return ("target_sees_refs (text_only_anchor_subject)", sys_block, user_prefix, f"text-only: {slot_labels}")

        if gmode == "edit_delta":
            sys_block = (
                f"{no_pixels_rule}\n"
                "- Point concisely to unchanged subjects/objects using the exact declared reference tags and describe ONLY the requested edit, composition, or new scene.\n"
                "- Close with ONE brief generic preservation phrase ('keep the rest of the subject unchanged') — NEVER invent or enumerate unseen garment trims, facial features, or accessories."
            )
            user_prefix = (
                f"[Text-Only Target Refs (LLM sees no pixels; target model sees all slots directly): {slot_labels}. "
                "Use ONLY these exact labels, respect user slot roles verbatim, and NEVER invent unseen physical traits.]"
            )
            return ("target_sees_refs (text_only_edit_delta)", sys_block, user_prefix, f"text-only: {slot_labels}")

        if gmode == "i2v_delta":
            sys_block = (
                f"{no_pixels_rule}\n"
                "- Follow the required alignment header for the declared frame(s); do NOT invent unseen static scene elements — focus on motion, camera kinetics, lighting progression, and soundscape."
            )
            user_prefix = (
                f"[Text-Only Target Frames (LLM sees no pixels; target model sees frames directly): {slot_labels}.]"
            )
            return ("target_sees_refs (text_only_i2v_delta)", sys_block, user_prefix, f"text-only: {slot_labels}")

        sys_block = (
            f"{no_pixels_rule}\n"
            "- Refer to declared images ONLY with natural phrases (`the first image`, `the second image`, or `Image1`/`Image2` for Flux BFS) — NEVER emit `<Picture N>` or `<imageN>` tags.\n"
            "- Keep it concise (1–2 sentences): state ONLY the requested edit/composition plus one brief generic preservation phrase."
        )
        user_prefix = (
            f"[Text-Only Target Refs (LLM sees no pixels; target model sees all images directly): {len(declared_slots)} referenced image(s). "
            "Use natural ordinal phrases (or Image1/Image2 for Flux), NEVER <Picture N> or <imageN>, and NEVER invent unseen physical traits.]"
        )
        return (
            "target_sees_refs (text_only_edit_delta_ordinal)",
            sys_block,
            user_prefix,
            f"text-only: {len(declared_slots)} declared image(s)",
        )

    if effective == "vlm_inspiration_only":
        sys_block = (
            "Reference Grounding (VLM-Only Inspiration — Target Model Cannot See Images):\n"
            "Translate relevant visual details (colors, patterns, cut, materials) from the attached image(s) "
            "into self-contained visual prose. NEVER output image pointers such as `<Picture 1>`, `<image1>`, "
            "`Image 1`, or `from the first image`."
        )
        user_prefix = (
            "[Mode: VLM-Only Inspiration — target T2I model cannot see attached images; "
            "describe needed visual details concretely with zero image pointers.]"
        )
        return (
            "vlm_inspiration_only",
            sys_block,
            user_prefix,
            f"{image_count} image(s) -> VLM-only (no target pointers)",
        )

    gmode = str(model_spec.get("ref_grounding_mode") or "edit_delta_ordinal").strip()
    tok_fmt = str(model_spec.get("ref_token_format") or "").strip()

    if gmode == "none":
        # User forced target_sees_refs on a T2I-only model; fall back cleanly to ordinal pointers
        gmode = "edit_delta_ordinal"

    if gmode == "anchor_subject":
        has_vid_ref, has_aud_ref = _detect_av_ref_hints(user_prompt_raw, custom_rules)
        sys_block = (
            "Reference Pointer Policy (Target Model Directly Sees Attached Images):\n"
            "- Define each `<Subject N>` in ONE short clause pointing to its `<Picture N>` "
            "(e.g. `<Subject 1>: The woman anchored by <Picture 1> (identity only).` or `<Subject 1>: The dog anchored by <Picture 1>.`).\n"
            "- Keep untouched appearance implicit — the generator already reads exact face, outfit, logos, and textures from `<Picture N>`. "
            "Write explicit visual attributes ONLY when (a) disambiguating 2+ similar entities in one frame, or "
            "(b) applying a user-requested attribute change (e.g. new hair/eye/fur color). "
            "When splitting roles across slots, write concise tags (`identity only`, `outfit only`) — do NOT enumerate rejected source items/accessories by name. "
            "Inside `detailed_description`, keep referring to `<Subject N>` cleanly by pointer or generic noun (`her dress`, `the jacket`) without re-describing fabric patterns, trims, or old source-scene labels.\n"
            "- Respect the exact slot assignments stated in the user prompt (never swap `<Picture N>` numbers).\n"
            "- Multi-view character sheet / collage ref: for simple identity extraction from an unlabeled multi-panel `<Picture N>`, omit `2x2 multi-view sheet`/`collage` wording and bind it cleanly as ONE single person (`<Subject 1>: One single woman, identity only from <Picture 1>.`, preserving 1–2 concise user-given distinguishing traits like hairstyle or attire when 2+ similar-gender people appear). Only describe individual panels and point shots at a panel when the user explicitly requests view-specific targeting from a labeled sheet — and in ALL cases NEVER mark a sheet `<Picture N>` as `fully_preserved` in `retention_analysis:` (default identity `<Subject N>` lines to `fully_preserved` unless the user asks to modify them). Place the pure affirmative headcount and accurate spatial placement lock **immediately AFTER `[Shot 1]`** (NEVER before `[Shot 1]`, e.g. `[Shot 1] Exactly two distinct women appear alone in the single continuous uncut live-action frame (<Subject 1> on the left, <Subject 2> on the right).`), and NEVER write negative ban lists (`no split panels`, `no grid`, `no duplicate face/character`, `no third person`, `no background figures`) because CFG=1 positive-only models can inject negated concepts.\n"
            "- Anti-Cloning Retention, Pointer Hygiene & Real-World Physics: in `[reference generation]` mode, ALWAYS include `retention_analysis:` listing ONLY `<Subject N>` entries — NEVER duplicate `<Picture N>: fully_preserved` alongside `<Subject N>`. Inside `detailed_description:`, refer ONLY to `<Subject N>` (never re-cite `from <Picture 1>` / `from <Picture 2>`), use `<Subject N>` instead of ambiguous pronouns when 2+ similar people share a frame, never describe one shared object/anchor in two mutually exclusive contacts at the same instant (keep 10–15s alternating shots to at most 2 clear phases with one clean pull-back and swap around the middle, only one person actively using the shared object per phase — never join two shared-object actions with `while` or pack alternating swaps inside one phase), match camera direction, object entry side, torso facing, and head angle in real 3D space, avoid unrequested face-doubling reflections, and write vivid natural cinematic prose without echoing meta-jargon (`sole primary contact`, `secondary role`, `midpoint handoff`, `3D sightline`, `physically consistent`, `mirror-free`) or dummy placeholders.\n"
            "- Use `[reference generation]` (not `[keyframe completion]`) unless the user explicitly asks to animate directly from the exact starting frame.\n"
            "- Only cite `<Video N>`/`<Audio N>` when explicitly requested/attached by the user; NEVER invent unmentioned `<Audio 1>` or `<Video 1>` entries.\n"
            "- Spend detail on new scene, action, physics, camera motion, lighting, and soundscape (~260–400 words).\n"
            "Good concise example:\n"
            "`<Subject 1>: The person from <Picture 1> (identity only), hair changed to silver, wearing the jacket from <Picture 2>.`"
        )
        slots = (
            ", ".join(f"Slot {i} = {tok_fmt.format(i=i)}" for i in range(1, image_count + 1))
            if tok_fmt
            else f"{image_count} image(s)"
        )
        if has_vid_ref and has_aud_ref:
            av_note = "Preserve <Video N> and <Audio N> referenced by the user."
        elif has_vid_ref:
            av_note = "Preserve <Video N> referenced by the user; no audio ref is attached (do NOT invent <Audio 1>)."
        elif has_aud_ref:
            av_note = "Preserve <Audio N> referenced by the user; no video ref is attached (do NOT invent <Video 1>)."
        else:
            av_note = "No <Video N> or <Audio N> attached — do NOT invent video/audio labels."
        user_prefix = (
            f"[Attached Target Refs: {image_count} image(s) -> {slots}. Respect user slot roles verbatim. {av_note}]"
        )
        return ("target_sees_refs (anchor_subject)", sys_block, user_prefix, slots)

    if gmode == "edit_delta":
        r1 = tok_fmt.format(i=1) if tok_fmt else "Image 1"
        r2 = tok_fmt.format(i=2) if tok_fmt else "Image 2"
        slot_hint = f"`{r1}`, `{r2}`" if image_count >= 2 else f"`{r1}`"
        sys_block = (
            "Reference Pointer Policy (Target Model Directly Sees Attached Images):\n"
            f"- Point concisely to unchanged subjects/objects using {slot_hint} and respect user-stated slot roles verbatim.\n"
            "- Describe ONLY the requested edit or new scene, closing with ONE brief generic preservation phrase "
            "('keep the rest of the subject unchanged') — NEVER enumerate individual unchanged facial features, age, hair, "
            "glasses, body parts, accessories, logos, or garment trims.\n"
            "- NEVER inject unrequested film stocks, camera/editorial buzzwords, or skin-aging triggers (`35mm documentary`, "
            "`Kodak Portra`, `visible skin pores`, `fine film grain`), and NEVER rotate referenced people into steep unseen "
            "side-profile angles unless the user explicitly asked for that look or angle; default to clean neutral natural lighting "
            "and natural camera-facing / gentle three-quarter poses.\n"
            f"- Add minimal distinguishing cues ONLY when 2+ entities share one frame (e.g. 'the figure on the right in {r1}').\n"
            "- When moving a subject or transferring an outfit into a new scene, discard irrelevant props/background from the source image unless asked to keep them.\n"
            f"- Multi-view character sheet / collage ref: if {r1} (or another ref) shows multiple panels/angles of the same person and the user asks for a normal single scene (not a new turnaround sheet), treat it as ONE person's identity/body reference and specify a single unified scene ignoring the grid borders and studio backdrop.\n"
            f"- Restoration / Upscale intent: instruct strict preservation of {r1} (identity, pose, layout) while recovering crisp natural textures and optical clarity without re-listing visible traits.\n"
            f"- Outpaint intent: explicit Outpaint requests MUST follow the required `Outpaint {r1}: ... Scene:` visible-scene format.\n"
            f"Good concise example (single-ref): `Change the blue collar of the dog in {r1} to red leather; keep the dog, pose, lighting, and background unchanged.`\n"
            f"Good concise example (multi-ref): `Place the woman from {r1} wearing the jacket from {r2} on a sunlit city street, keeping her identity and natural proportions unchanged.`"
        )
        slots = (
            ", ".join(f"Slot {i} = {tok_fmt.format(i=i)}" for i in range(1, image_count + 1))
            if tok_fmt
            else f"{image_count} image(s)"
        )
        user_prefix = f"[Attached Target Refs: {image_count} image(s) -> {slots}. Use ONLY these exact labels and respect user slot roles.]"
        return ("target_sees_refs (edit_delta)", sys_block, user_prefix, slots)

    if gmode == "edit_delta_ordinal":
        sys_block = (
            "Reference Pointer Policy (Target Model Directly Sees Attached Images):\n"
            "- Refer to attached images ONLY with natural phrases (`the first image`, `the second image`, or `Image1`/`Image2` for Flux BFS) — "
            "NEVER emit `<Picture N>` or `<imageN>` tags.\n"
            "- Keep it concise (1–2 sentences): state ONLY the requested change/swap/setting plus one brief generic preservation phrase; "
            "do not enumerate untouched clothing trims, accessories, logos, or facial geometry.\n"
            "- NEVER inject unrequested film stocks, skin-aging triggers (`35mm documentary`, `Kodak Portra`, `visible skin pores`, `fine film grain`), "
            "or unrequested steep side-profile head turns unless the user explicitly requested them.\n"
            "- Respect user-stated slot roles verbatim and apply any model-specific swap trigger (`head_swap:`, `body_swap:`, `transfer the outfit`) ONLY when matching the user's request.\n"
            "- If a reference image is a multi-view character sheet/collage of the same person and the user wants a single normal scene, treat it as ONE subject reference and specify a single unified frame without grid borders or studio backdrop.\n"
            "Good concise example: `The woman from the first image wearing the jacket from the second image on a sunny avenue, keeping her face and hair unchanged, natural daylight.`"
        )
        slot_desc = (
            "first image = primary subject"
            if image_count == 1
            else "first image = primary subject/target, second image = secondary ref"
            + (f" (+{image_count - 2} more in order)" if image_count > 2 else "")
        )
        user_prefix = (
            f"[Attached Target Refs: {image_count} image(s) -> {slot_desc}. "
            "Use natural ordinal phrases (or Image1/Image2 for Flux), NEVER <Picture N> or <imageN>.]"
        )
        return ("target_sees_refs (edit_delta_ordinal)", sys_block, user_prefix, slot_desc)

    if gmode == "i2v_delta":
        r1 = tok_fmt.format(i=1) if tok_fmt else "<Picture 1>"
        r2 = tok_fmt.format(i=2) if tok_fmt else "<Picture 2>"
        frame_hint = (
            f"Follow the FL2VA alignment header mapping {r1} (0.00s start frame) -> {r2} (end frame)"
            if image_count == 2
            else f"Follow the required alignment header for {r1}"
        )
        sys_block = (
            "Reference Pointer Policy (Target Model Directly Sees Starting/Key Frame):\n"
            f"- {frame_hint}; skip re-captioning static background, logos, or untouched clothing/facial details.\n"
            "- Focus on kinetic triggers, physical motion, named moving parts (e.g. blowing hair/coat, swinging object), camera motion, and soundscape."
        )
        if image_count == 2 and tok_fmt:
            slots = f"Slot 1 = {r1} (start frame), Slot 2 = {r2} (end frame)"
        elif tok_fmt:
            slots = ", ".join(f"Slot {i} = {tok_fmt.format(i=i)}" for i in range(1, image_count + 1))
        else:
            slots = f"{image_count} frame(s)"
        user_prefix = f"[Attached Target Frames: {image_count} -> {slots}.]"
        return ("target_sees_refs (i2v_delta)", sys_block, user_prefix, slots)

    # i2v_native (wan_video / ltx_video): already have native I2V Delta rules; add concise moving-parts note only
    sys_block = (
        "I2V Pointer Note: Skip describing static background, logos, or untouched outfit details; "
        "briefly name only parts that physically move or enter motion (e.g. swinging object, blowing hair/coat) plus camera kinetics."
    )
    return ("target_sees_refs (i2v_native)", sys_block, "", f"{image_count} starting frame(s) -> native I2V delta")


def _build_vlm_only_directives(
    target_image_count: int,
    vlm_only_image_count: int,
) -> tuple[str, str]:
    """Builds KV-cache-safe ``(sys_appendix, user_prefix)`` for VLM-only pose/script reference images."""
    n = max(0, int(vlm_only_image_count))
    if n <= 0:
        return ("", "")
    t = max(0, int(target_image_count))
    sys_block = (
        "VLM-Only Reference / Pose Image(s) (NOT Sent to Target Generator):\n"
        + (
            f"- The LAST {n} attached image(s) (after the first {t} target-model image(s)) are strictly "
            "VLM-only pose / framing / action / composition reference(s). The target generator CANNOT see them.\n"
            if t > 0
            else f"- All {n} attached image(s) are strictly VLM-only pose / framing / action / composition "
            "reference(s). The target generator sees NO pixels from them.\n"
        )
        + "- Imitate and translate their relevant visual staging — exact camera-relative left/right limb placement, "
        "joint bends, torso arch/twist, head/gaze angle, framing/distance, subject interaction, and implied motion beat "
        "(respecting any camera-angle override requested by the user, e.g. front-facing) — into concrete, self-contained English prose.\n"
        "- NEVER mention 'VLM-only reference', 'pose reference', 'the reference', or any meta-commentary about the source image "
        "inside the final generated prompt.\n"
        "- NEVER assign `<Picture N>`, `<imageN>`, `Image N`, or alignment-header / `subject_definitions:` / "
        "`retention_analysis:` entries to the VLM-only image(s).\n"
        + (
            "- Preserve identity, appearance, outfit, and scene from the target-model slots; borrow ONLY the "
            "pose/composition/action cues from the VLM-only image(s) (do NOT copy the pose reference person's face, "
            "clothing, or background unless explicitly requested)."
            if t > 0
            else "- Describe the requested subject and scene while borrowing pose, composition, and action cues "
            "from the VLM-only image(s)."
        )
    )
    if t > 0:
        t_range = "<Picture 1>" if t == 1 else f"<Picture 1..{t}>"
        user_prefix = (
            f"[Image Layout: First {t} image(s) = Target-Model Refs ({t_range}); "
            f"LAST {n} image(s) = VLM-Only Pose/Script Ref (NOT sent to target model — NEVER cite as <Picture N>; "
            "translate pose, framing & action into prose only).]"
        )
    else:
        user_prefix = (
            f"[Image Layout: All {n} image(s) = VLM-Only Pose/Script Ref "
            "(NOT sent to target model — NEVER cite as <Picture N>; translate pose, framing & action into prose only).]"
        )
    return (sys_block, user_prefix)


def build_structured_prompts(
    *,
    prompt_or_template: str,
    task_intent: str,
    target_model: str,
    output_format: str,
    policy: str,
    web_context: str | None = None,
    text_inputs: dict[str, str] | None = None,
    max_web_context_chars: int = 10000,
    auto_web_research_if_unknown: bool = False,
    custom_target_model: str = "",
    custom_rules: str = "",
    system_prompt_override: str = "",
    image_count: int = 0,
    vlm_only_image_count: int = 0,
    ref_image_mode: str = REF_MODE_AUTO,
    presets: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> tuple[str, str, str]:
    """Compiles ``(user_prompt, system_prompt, active_summary)`` with KV-cache stability."""
    loaded = presets if presets is not None else load_prompt_presets()
    task_id, task_spec = _find_entry_by_label(loaded["tasks"], task_intent)
    model_id, model_spec = _find_entry_by_label(loaded["models"], target_model)
    fmt_id, fmt_spec = _find_entry_by_label(loaded["output_formats"], output_format)
    pol_id, pol_spec = _find_entry_by_label(loaded["policies"], policy)

    summary_notes: list[str] = []

    # 1. Optional web research ONLY when explicitly enabled for unknown/custom model with empty web_context
    raw_web = (web_context or "").strip()
    custom_model_name = (custom_target_model or "").strip()
    is_unknown_model = bool(model_spec.get("is_unknown_or_generic")) or bool(custom_model_name)

    if not raw_web and auto_web_research_if_unknown and is_unknown_model:
        search_subject = custom_model_name or (text_inputs or {}).get("text_1", "").strip()
        if search_subject:
            try:
                fetched_ctx, fetched_sources = search_web_knowledge(
                    query=f"{search_subject} prompting guide syntax rules ComfyUI",
                    search_mode="deep_research",
                    provider="auto",
                    max_sources=2,
                    max_chars_per_source=max(1000, int(max_web_context_chars) // 2),
                )
                if fetched_ctx and not fetched_ctx.startswith("Web"):
                    raw_web = fetched_ctx
                    summary_notes.append(f"Auto web research fetched docs for '{search_subject}'.")
                    if fetched_sources:
                        first_src = fetched_sources.splitlines()[0]
                        summary_notes.append(f"Primary source: {first_src}")
            except Exception as exc:
                summary_notes.append(f"Auto web research failed cleanly: {exc}")

    effective_ref_mode, ref_sys_appendix, ref_user_prefix, ref_slot_summary = _build_ref_grounding_directives(
        model_id=model_id,
        model_spec=model_spec,
        task_id=task_id,
        image_count=max(0, int(image_count)),
        ref_image_mode=ref_image_mode,
        user_prompt_raw=prompt_or_template,
        custom_rules=custom_rules,
    )
    vlm_only_sys, vlm_only_user = _build_vlm_only_directives(
        target_image_count=max(0, int(image_count)),
        vlm_only_image_count=max(0, int(vlm_only_image_count)),
    )

    # 2. Construct static, KV-cache-friendly system_prompt (ref grounding placed at VERY END to protect model prefix cache)
    if system_prompt_override and system_prompt_override.strip():
        system_prompt = system_prompt_override.strip()
        summary_notes.append("Using explicit system_prompt_override.")
    else:
        supports_negative = bool(model_spec.get("supports_negative", True))
        fmt_instruction = str(fmt_spec.get("instruction") or "").strip()
        suppress_apology = bool(fmt_spec.get("suppress_apology_rules", False))

        # Automatic conflict resolution: target_model > output_format
        if not supports_negative and fmt_id == "positive_negative_split":
            fmt_instruction = (
                "Output Format OVERRIDE: The target model is strictly POSITIVE-ONLY (no negative prompt support). "
                "Output ONLY the clean positive prompt without any NEGATIVE section or negation keywords."
            )
            suppress_apology = True
            summary_notes.append(
                f"Conflict resolved: '{model_spec.get('label', model_id)}' has supports_negative=false; "
                "suppressed Negative section from positive_negative_split."
            )

        sys_sections: list[str] = [
            str(task_spec.get("instruction") or "").strip(),
            str(model_spec.get("rules") or "").strip(),
        ]
        if custom_model_name:
            sys_sections.append(f"User Specified Generator / Target Model: {custom_model_name}")

        if is_unknown_model and not raw_web:
            anti_hallucination = (
                "Honesty & Anti-Hallucination Constraint: No external documentation (<reference_docs>) was supplied. "
                "NEVER invent undocumented magic tags, trigger tokens, or engine flags. Rely on clear, concrete natural "
                "visual language."
            )
            if suppress_apology:
                anti_hallucination += (
                    " Do NOT write meta-apologies, caveats, or 'missing docs' notices inside your output text."
                )
            sys_sections.append(anti_hallucination)
            summary_notes.append(
                "Missing docs notice: Unknown/generic target model without <reference_docs>; "
                "LLM instructed to avoid inventing syntax. Connect ComfyLLMWebKnowledge/WebFetch for model-specific rules."
            )

        sys_sections.append(fmt_instruction)
        sys_sections.append(str(pol_spec.get("instruction") or "").strip())

        if custom_rules and custom_rules.strip():
            sys_sections.append(f"Custom Rules (High Priority):\n{custom_rules.strip()}")

        sys_sections.append(
            _build_priority_hierarchy_rule(
                is_unknown_or_generic=is_unknown_model,
                suppress_apology=suppress_apology,
            )
        )
        if ref_sys_appendix:
            sys_sections.append(ref_sys_appendix)
        if vlm_only_sys:
            sys_sections.append(vlm_only_sys)
        system_prompt = "\n\n".join(s for s in sys_sections if s)

    # 3. Compile user_prompt (dual-purpose template + dynamic <reference_docs> + transparent ref slot header)
    compiled_user = _substitute_template(prompt_or_template, text_inputs or {})
    clipped_web, was_truncated = _truncate_web_context(raw_web, max_web_context_chars)
    user_parts: list[str] = []
    if clipped_web:
        if was_truncated:
            summary_notes.append(f"Web reference context truncated to {max_web_context_chars} chars.")
        user_parts.append(f"<reference_docs>\n{clipped_web}\n</reference_docs>")
    if ref_user_prefix:
        user_parts.append(ref_user_prefix)
    if vlm_only_user:
        user_parts.append(vlm_only_user)
    if compiled_user:
        user_parts.append(compiled_user)
    user_prompt = "\n\n".join(user_parts)

    summary_lines = [
        f"Task: {task_spec.get('label', task_id)}",
        f"Model: {custom_model_name or model_spec.get('label', model_id)}",
        f"Format: {fmt_spec.get('label', fmt_id)}",
        f"Policy: {pol_spec.get('label', pol_id)}",
        f"Ref Grounding: {effective_ref_mode} ({ref_slot_summary})",
        f"Web Docs: {'attached (' + str(len(clipped_web)) + ' chars)' if clipped_web else 'none'}",
    ]
    if int(vlm_only_image_count) > 0:
        summary_lines.append(f"VLM-Only Refs: {int(vlm_only_image_count)} image(s) (NOT sent to target model)")
    if summary_notes:
        summary_lines.append("Notes:\n- " + "\n- ".join(summary_notes))

    return (user_prompt, system_prompt, "\n".join(summary_lines))


_STANDALONE_TASK_KEYS: tuple[str, ...] = ("reverse_caption", "web_grounded_writer", "assistant_general")
_GENERIC_PLACEHOLDER_SYSTEM_PROMPTS = frozenset(
    {
        "You are an expert AI assistant.",
        "You are a helpful assistant.",
        "You are a helpful and expert AI assistant.",
    }
)


def list_prompt_preset_options(
    presets: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> tuple[list[str], list[str]]:
    """Returns ``(prompt_preset_options, output_format_options)`` for inference nodes."""
    loaded = presets if presets is not None else load_prompt_presets()
    preset_opts: list[str] = [MANUAL_PRESET_LABEL]
    for k, v in loaded["models"].items():
        preset_opts.append(str(v.get("label") or k))
    for task_key in _STANDALONE_TASK_KEYS:
        if task_key in loaded["tasks"]:
            t_label = str(loaded["tasks"][task_key].get("label") or task_key)
            preset_opts.append(f"{TASK_PRESET_PREFIX}{t_label}")

    fmt_opts = [str(v.get("label") or k) for k, v in loaded["output_formats"].items()] or [
        "Clean Prompt Only (Direct to CLIP / TextEncode)"
    ]
    return (preset_opts, fmt_opts)


def get_prompt_preset_optional_inputs(
    presets: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Shared optional UI inputs (``prompt_preset``, ``output_format``, ``web_context``) for LLM nodes."""
    preset_opts, fmt_opts = list_prompt_preset_options(presets)
    return {
        "prompt_preset": (
            preset_opts,
            {
                "default": MANUAL_PRESET_LABEL,
                "tooltip": (
                    "Manual = use typed system_prompt verbatim. Otherwise select a diffusion/video model or "
                    "task preset from configs/system_prompts.toml (typed system_prompt appends as extra rules)."
                ),
            },
        ),
        "output_format": (
            fmt_opts,
            {
                "default": fmt_opts[0],
                "tooltip": "Output format applied when prompt_preset is not Manual (auto-drops negative on positive-only models).",
            },
        ),
        "web_context": (
            "STRING",
            {
                "forceInput": True,
                "tooltip": (
                    "Optional web docs from ComfyLLMWebKnowledge / ComfyLLMWebFetch. "
                    "Injected as truncated <reference_docs> at start of user_prompt to preserve KV cache."
                ),
            },
        ),
        "ref_image_mode": (
            list(REF_IMAGE_MODES),
            {
                "default": REF_MODE_AUTO,
                "tooltip": (
                    "Controls how attached images are handled when prompt_preset is active. "
                    "auto = Pointer+Delta on Ref/Edit/I2V models and Describe-for-T2I on blind T2I models; "
                    "target_sees_refs = anchor by pointer (<Picture 1>/<image1>) without re-captioning; "
                    "vlm_inspiration_only = describe visual details concretely for blind T2I; "
                    "off = legacy behavior."
                ),
            },
        ),
    }


def _select_task_for_model(
    model_id: str,
    *,
    has_images: bool,
    has_web_context: bool,
    available_tasks: dict[str, Any],
) -> str:
    if model_id in ("qwen_image_edit", "krea2_edit", "minimax_h3_image"):
        cand = "image_edit_multiref" if has_images or model_id == "krea2_edit" else "t2i_expand"
    elif model_id in ("wan_video", "ltx_video", "minimax_h3", "minimax_h3_ref"):
        cand = "video_single_shot"
    elif model_id in ("flux", "krea2") and has_images:
        cand = "image_edit_multiref"
    elif model_id == "auto_from_context":
        cand = "web_grounded_writer" if has_web_context else ("image_edit_multiref" if has_images else "t2i_expand")
    else:
        cand = "t2i_expand"
    return cand if cand in available_tasks else next(iter(available_tasks), "t2i_expand")


def _attach_web_context_to_prompt(
    prompt: str,
    raw_web: str,
    max_web_context_chars: int,
) -> tuple[str, str, bool]:
    clipped_web, was_truncated = _truncate_web_context(raw_web, max_web_context_chars)
    clean_prompt = (prompt or "").strip()
    if clipped_web:
        ref_block = f"<reference_docs>\n{clipped_web}\n</reference_docs>"
        user_prompt = f"{ref_block}\n\n{clean_prompt}" if clean_prompt else ref_block
    else:
        user_prompt = clean_prompt
    return (user_prompt, clipped_web, was_truncated)


def resolve_prompt_for_execution(
    *,
    prompt: str,
    system_prompt: str = "",
    prompt_preset: str = MANUAL_PRESET_LABEL,
    output_format: str = "",
    web_context: str | None = None,
    max_web_context_chars: int = 10000,
    has_images: bool = False,
    image_count: int = 0,
    vlm_only_image_count: int = 0,
    ref_image_mode: str = REF_MODE_AUTO,
    presets: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> tuple[str, str, str]:
    """Resolves ``(user_prompt, system_prompt, spec_info)`` directly inside inference nodes."""
    loaded = presets if presets is not None else load_prompt_presets()
    selected = (prompt_preset or "").strip() or MANUAL_PRESET_LABEL
    raw_sys = (system_prompt or "").strip()
    raw_web = (web_context or "").strip()
    effective_image_count = max(int(image_count), 1 if has_images else 0)
    effective_vlm_only_count = max(0, int(vlm_only_image_count))

    if selected == MANUAL_PRESET_LABEL:
        user_prompt, clipped_web, was_truncated = _attach_web_context_to_prompt(prompt, raw_web, max_web_context_chars)
        vlm_only_sys, vlm_only_user = _build_vlm_only_directives(effective_image_count, effective_vlm_only_count)
        if vlm_only_user:
            user_prompt = f"{vlm_only_user}\n\n{user_prompt}" if user_prompt else vlm_only_user
        out_sys = f"{raw_sys}\n\n{vlm_only_sys}".strip() if vlm_only_sys else raw_sys
        summary_lines = [
            f"Preset: {MANUAL_PRESET_LABEL}",
            f"Web Docs: {'attached (' + str(len(clipped_web)) + ' chars)' if clipped_web else 'none'}",
        ]
        if effective_vlm_only_count > 0:
            summary_lines.append(f"VLM-Only Refs: {effective_vlm_only_count} image(s) (NOT sent to target model)")
        if was_truncated:
            summary_lines.append(f"Notes:\n- Web reference context truncated to {max_web_context_chars} chars.")
        return (user_prompt, out_sys, "\n".join(summary_lines))

    # Treat default UI boilerplate system_prompt as empty so switching presets doesn't inject "You are an expert..."
    extra_custom_rules = "" if raw_sys in _GENERIC_PLACEHOLDER_SYSTEM_PROMPTS else raw_sys

    # Match standalone Task presets (`Task: Reverse Caption ...`, etc.)
    matched_task_id: str | None = None
    if selected.startswith(TASK_PRESET_PREFIX):
        task_label = selected[len(TASK_PRESET_PREFIX) :].strip()
        for tid, tspec in loaded["tasks"].items():
            if tid == task_label or str(tspec.get("label") or "") == task_label:
                matched_task_id = tid
                break
    elif selected in loaded["tasks"] and selected in _STANDALONE_TASK_KEYS:
        matched_task_id = selected

    if matched_task_id is not None:
        task_spec = loaded["tasks"][matched_task_id]
        policy_key = "preserve_user_language" if matched_task_id == "assistant_general" else "english_direct_literal"
        if matched_task_id == "web_grounded_writer":
            return build_structured_prompts(
                prompt_or_template=prompt,
                task_intent=matched_task_id,
                target_model="auto_from_context",
                output_format=output_format or "clean_prompt_only",
                policy=policy_key,
                web_context=raw_web,
                max_web_context_chars=max_web_context_chars,
                custom_rules=extra_custom_rules,
                presets=loaded,
            )

        # Standalone non-generator task (Reverse Caption / Assistant General): avoid custom-model missing-docs noise
        fmt_id, fmt_spec = _find_entry_by_label(loaded["output_formats"], output_format or "clean_prompt_only")
        pol_id, pol_spec = _find_entry_by_label(loaded["policies"], policy_key)
        sys_parts = [
            str(task_spec.get("instruction") or "").strip(),
            str(fmt_spec.get("instruction") or "").strip(),
            str(pol_spec.get("instruction") or "").strip(),
        ]
        if extra_custom_rules:
            sys_parts.append(f"Custom Rules (High Priority):\n{extra_custom_rules}")
        sys_parts.append(
            _build_priority_hierarchy_rule(
                is_unknown_or_generic=True,
                suppress_apology=bool(fmt_spec.get("suppress_apology_rules", False)),
            )
        )
        compiled_sys = "\n\n".join(p for p in sys_parts if p)

        user_prompt, clipped_web, was_truncated = _attach_web_context_to_prompt(prompt, raw_web, max_web_context_chars)
        summary = "\n".join(
            [
                f"Preset: {TASK_PRESET_PREFIX}{task_spec.get('label', matched_task_id)}",
                f"Format: {fmt_spec.get('label', fmt_id)}",
                f"Policy: {pol_spec.get('label', pol_id)}",
                f"Web Docs: {'attached (' + str(len(clipped_web)) + ' chars)' if clipped_web else 'none'}",
            ]
            + (
                [f"Notes:\n- Web reference context truncated to {max_web_context_chars} chars."]
                if was_truncated
                else []
            )
        )
        return (user_prompt, compiled_sys, summary)

    # Match [models.*] preset & auto-pair ideal companion task from context/images
    model_id, model_spec = _find_entry_by_label(loaded["models"], selected)
    declared_slots = _detect_text_declared_refs(prompt, extra_custom_rules) if effective_image_count <= 0 else []
    effective_ref_mode = _resolve_effective_ref_mode(
        model_spec=model_spec,
        image_count=effective_image_count,
        ref_image_mode=ref_image_mode,
        declared_slots=declared_slots,
    )
    # Blind T2I inspiration must select t2i_expand (not image_edit_multiref) even when images are attached;
    # Text-only prompts citing <Picture N>/<imageN> on ref-capable models still select image_edit_multiref.
    target_has_images = (
        effective_image_count > 0 and effective_ref_mode != "vlm_inspiration_only"
    ) or effective_ref_mode == "target_sees_refs_text_only"
    task_id = _select_task_for_model(
        model_id,
        has_images=target_has_images,
        has_web_context=bool(raw_web),
        available_tasks=loaded["tasks"],
    )
    return build_structured_prompts(
        prompt_or_template=prompt,
        task_intent=task_id,
        target_model=model_id,
        output_format=output_format or "clean_prompt_only",
        policy="english_direct_literal",
        web_context=raw_web,
        max_web_context_chars=max_web_context_chars,
        custom_rules=extra_custom_rules,
        image_count=effective_image_count,
        vlm_only_image_count=effective_vlm_only_count,
        ref_image_mode=ref_image_mode,
        presets=loaded,
    )
