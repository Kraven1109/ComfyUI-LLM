"""Smart Face-Aware Portrait Crop & Reference Sheet Builder node for ComfyUI-LLM.

Accepts a folder of raw photos and/or up to 6 connected image slots (single or batched),
identifies the target person via InsightFace embedding matching, excludes bystander faces
and letterbox bars, selects the sharpest and most angle-diverse frames (front, 3/4, profile),
and outputs both a clean 2x2 / 3x2 / 2x3 / 3x1 / 4x1 composite sheet and the cropped batch.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

try:
    from .llm_common import NODE_CATEGORY, tensor_to_pil_list
except (ImportError, ValueError):
    from llm_common import NODE_CATEGORY, tensor_to_pil_list

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})

LAYOUT_SPECS: dict[str, tuple[int, int]] = {
    "2x2 (4 panels)": (2, 2),
    "3x2 (6 panels)": (3, 2),
    "2x3 (6 panels)": (2, 3),
    "3x1 (3 panels)": (3, 1),
    "4x1 (4 panels)": (4, 1),
}

CROP_MODES = [
    "smart_face_solo (Auto-Exclude Bystanders)",
    "center_crop (No Face Detection)",
]

SELECTION_MODES = [
    "diverse_angles (Best Sharpness + Yaw Spread)",
    "keep_input_order",
]

_FACE_APP_LOCK = threading.Lock()
_FACE_APP_CACHE: Any = None
_FACE_APP_FAILED: bool = False


@dataclass
class _CandidateFrame:
    source: str
    crop: Image.Image
    sim: float
    yaw: float
    pitch: float
    sharpness: float
    face_count: int
    order_idx: int


def _pil_to_tensor(images: list[Image.Image]) -> torch.Tensor:
    """Converts a list of same-size RGB PIL images into a ComfyUI ``[B, H, W, 3]`` float32 tensor."""
    arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in images]
    return torch.from_numpy(np.stack(arrs, axis=0))


def _largest_content_span(is_bar: np.ndarray, total_len: int) -> tuple[int, int] | None:
    """Finds the tallest contiguous non-bar span, ignoring tiny interior dark rows (<3% of length)
    so dark shadows inside a photo never split it, while solid letterbox gaps (>=3%) cleanly drop
    floating phone screenshot toolbars / filmstrips."""
    min_gap = max(24, int(total_len * 0.03))
    content = np.where(~is_bar)[0]
    if len(content) < max(32, int(total_len * 0.20)):
        return None
    # Group non-bar indices into contiguous bands separated by bar gaps >= min_gap
    breaks = np.where(np.diff(content) >= min_gap)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [len(content) - 1]))
    best_start, best_end, best_span = 0, 0, -1
    for s_idx, e_idx in zip(starts, ends, strict=True):
        lo = int(content[s_idx])
        hi = int(content[e_idx]) + 1
        span = hi - lo
        if span > best_span:
            best_start, best_end, best_span = lo, hi, span
    if best_span < max(32, int(total_len * 0.20)):
        return None
    return (best_start, best_end)


def trim_letterbox_bars(rgb: np.ndarray, *, dark_thresh: int = 12, bright_thresh: int = 252) -> np.ndarray:
    """Trims solid letterbox/pillarbox bars and floating phone screenshot toolbars/filmstrips."""
    h, w = rgb.shape[:2]
    if h < 64 or w < 64:
        return rgb
    out = rgb
    row_means = out.mean(axis=(1, 2))
    row_stds = out.std(axis=(1, 2))
    row_is_bar = ((row_means <= dark_thresh) | (row_means >= bright_thresh)) & (row_stds < 8.0)
    v_span = _largest_content_span(row_is_bar, h)
    if v_span is not None:
        top, bot = v_span
        if top > int(h * 0.02) or (h - bot) > int(h * 0.02):
            out = out[top:bot]

    col_means = out.mean(axis=(0, 2))
    col_stds = out.std(axis=(0, 2))
    col_is_bar = ((col_means <= dark_thresh) | (col_means >= bright_thresh)) & (col_stds < 8.0)
    h_span = _largest_content_span(col_is_bar, out.shape[1])
    if h_span is not None:
        left, right = h_span
        if left > int(out.shape[1] * 0.02) or (out.shape[1] - right) > int(out.shape[1] * 0.02):
            out = out[:, left:right]
    return out


def _compute_sharpness(rgb_roi: np.ndarray) -> float:
    """Computes scale-normalized Laplacian sharpness on a 256x256 grayscale crop."""
    if rgb_roi.size == 0 or rgb_roi.shape[0] < 8 or rgb_roi.shape[1] < 8:
        return 0.0
    try:
        import cv2

        gray = cv2.cvtColor(rgb_roi, cv2.COLOR_RGB2GRAY)
        norm = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(norm, cv2.CV_64F).var())
    except Exception:
        gray_im = Image.fromarray(rgb_roi).convert("L").resize((256, 256), Image.Resampling.BILINEAR)
        arr = np.asarray(gray_im, dtype=np.float32)
        lap = arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:] - 4.0 * arr[1:-1, 1:-1]
        return float(np.var(lap))


def _get_insightface_app() -> Any:
    """Lazily loads and caches InsightFace ``buffalo_l`` (CPU-safe so GPU VRAM stays free for diffusion)."""
    global _FACE_APP_CACHE, _FACE_APP_FAILED
    if _FACE_APP_CACHE is not None:
        return _FACE_APP_CACHE
    if _FACE_APP_FAILED:
        return None

    with _FACE_APP_LOCK:
        if _FACE_APP_CACHE is not None:
            return _FACE_APP_CACHE
        if _FACE_APP_FAILED:
            return None
        try:
            from insightface.app import FaceAnalysis  # type: ignore[import-not-found]

            candidates: list[Path] = []
            try:
                import folder_paths  # type: ignore[import-not-found]

                candidates.append(Path(folder_paths.models_dir) / "insightface")
            except Exception:
                pass
            candidates.append(Path.home() / ".insightface")
            model_root = next((p for p in candidates if p.exists()), candidates[0])

            app = FaceAnalysis(name="buffalo_l", root=str(model_root), providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(640, 640))
            _FACE_APP_CACHE = app
            return app
        except Exception as exc:
            print(f"[ComfyLLM:PortraitSheet] InsightFace unavailable ({exc}); falling back to center_crop.")
            _FACE_APP_FAILED = True
            return None


def _detect_faces_scaled(app: Any, rgb: np.ndarray, max_dim: int = 1800) -> tuple[list[Any], float]:
    """Runs face detection on a capped copy and returns ``(faces, scale_factor)``."""
    h, w = rgb.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    if scale < 1.0:
        resized = np.asarray(
            Image.fromarray(rgb).resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        )
    else:
        resized = rgb
    bgr = resized[:, :, ::-1].copy()
    return (app.get(bgr), scale)


def _center_crop_resize(rgb: np.ndarray, cell_w: int, cell_h: int) -> Image.Image:
    """Center-crops an RGB array to match ``cell_w / cell_h`` (biased slightly upward for portraits)."""
    h, w = rgb.shape[:2]
    target_ar = float(cell_w) / float(cell_h)
    cur_ar = float(w) / float(h)
    if cur_ar > target_ar:
        new_w = int(round(h * target_ar))
        left = max(0, (w - new_w) // 2)
        crop = rgb[:, left : left + new_w]
    else:
        new_h = int(round(w / target_ar))
        top = max(0, int((h - new_h) * 0.25))
        crop = rgb[top : top + new_h, :]
    return Image.fromarray(crop).resize((cell_w, cell_h), Image.Resampling.LANCZOS)


def _smart_face_crop(
    rgb: np.ndarray,
    face_bbox: tuple[float, float, float, float],
    other_bboxes: list[tuple[float, float, float, float]],
    *,
    cell_w: int,
    cell_h: int,
    pad_top: float,
    pad_bottom: float,
    pad_side: float,
) -> Image.Image:
    """Crops head-and-shoulders around ``face_bbox`` while excluding any bystander bboxes."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = face_bbox
    fw, fh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0

    top = y1 - fh * pad_top
    bottom = y2 + fh * pad_bottom
    left = x1 - fw * pad_side
    right = x2 + fw * pad_side

    for ox1, oy1, ox2, oy2 in other_bboxes:
        if oy1 > y2 - fh * 0.15 and oy1 < bottom and (ox2 > left and ox1 < right):
            bottom = min(bottom, oy1 - 8.0)
        elif ox2 < x1 + fw * 0.15 and ox2 > left and (oy2 > top and oy1 < bottom):
            left = max(left, ox2 + 10.0)
        elif ox1 > x2 - fw * 0.15 and ox1 < right and (oy2 > top and oy1 < bottom):
            right = min(right, ox1 - 10.0)

    left = max(0.0, left)
    right = min(float(w), right)
    top = max(0.0, top)
    bottom = min(float(h), bottom)

    bw = max(16.0, right - left)
    bh = max(16.0, bottom - top)
    aspect = float(cell_w) / float(cell_h)

    if bw / bh > aspect:
        new_w = bh * aspect
        n_left = max(left, min(right - new_w, cx - new_w / 2.0))
        left, right = n_left, n_left + new_w
    else:
        new_h = bw / aspect
        n_top = max(top, min(bottom - new_h, y1 - (new_h - fh) * 0.38))
        top, bottom = n_top, n_top + new_h

    ix1, iy1 = max(0, int(round(left))), max(0, int(round(top)))
    ix2, iy2 = min(w, int(round(right))), min(h, int(round(bottom)))
    if ix2 <= ix1 or iy2 <= iy1:
        return _center_crop_resize(rgb, cell_w, cell_h)
    return Image.fromarray(rgb[iy1:iy2, ix1:ix2]).resize((cell_w, cell_h), Image.Resampling.LANCZOS)


def select_diverse_candidates(candidates: list[_CandidateFrame], k: int) -> list[_CandidateFrame]:
    """Greedy farthest-yaw + sharpness selection so sheets cover front, 3/4, and side profile."""
    if len(candidates) <= k:
        return list(candidates)

    max_sharp = max((c.sharpness for c in candidates), default=1.0) or 1.0

    def quality_score(c: _CandidateFrame) -> float:
        sharp_norm = math.log1p(max(0.0, c.sharpness)) / math.log1p(max_sharp)
        solo_bonus = 0.15 if c.face_count == 1 else 0.0
        return 0.55 * sharp_norm + 0.30 * max(0.0, c.sim) + solo_bonus

    # Panel 1: sharpest frontal anchor (small |yaw|)
    front_pool = [c for c in candidates if abs(c.yaw) <= 22.0] or candidates
    first = max(front_pool, key=lambda c: quality_score(c) - abs(c.yaw) * 0.008)
    selected = [first]
    remaining = [c for c in candidates if c is not first]

    while len(selected) < k and remaining:
        best_cand = None
        best_val = -1e9
        for cand in remaining:
            min_yaw_dist = min(abs(cand.yaw - s.yaw) for s in selected)
            yaw_gain = min(min_yaw_dist, 65.0) / 65.0
            val = 0.62 * yaw_gain + 0.38 * quality_score(cand)
            if val > best_val:
                best_val = val
                best_cand = cand
        assert best_cand is not None
        selected.append(best_cand)
        remaining.remove(best_cand)

    # Order selected panels cleanly: front-most first, then by yaw progression
    selected.sort(key=lambda c: (0 if c is first else 1, abs(c.yaw), -c.yaw))
    return selected


def compose_sheet(
    panels: list[Image.Image],
    *,
    cols: int,
    rows: int,
    cell_w: int,
    cell_h: int,
    padding: int,
    bg_gray: int,
) -> Image.Image:
    """Composes ``panels`` into a ``cols x rows`` grid with uniform padding and neutral background."""
    bg = (bg_gray, bg_gray, bg_gray)
    total_w = cols * cell_w + (cols + 1) * padding
    total_h = rows * cell_h + (rows + 1) * padding
    # Snap final canvas to multiple of 32 if padding caused slight offset
    canvas_w = int(math.ceil(total_w / 32.0) * 32)
    canvas_h = int(math.ceil(total_h / 32.0) * 32)
    ox_base = (canvas_w - total_w) // 2
    oy_base = (canvas_h - total_h) // 2

    sheet = Image.new("RGB", (canvas_w, canvas_h), bg)
    for idx, panel in enumerate(panels[: cols * rows]):
        r, c = divmod(idx, cols)
        x = ox_base + padding + c * (cell_w + padding)
        y = oy_base + padding + r * (cell_h + padding)
        if panel.size != (cell_w, cell_h):
            panel = panel.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        sheet.paste(panel, (x, y))
    return sheet


def load_images_from_folder(folder_path: str, exclude_patterns: str = "") -> list[tuple[str, np.ndarray]]:
    """Loads top-level images from ``folder_path`` (supports absolute paths, ``~``, and ``ComfyUI/input/`` subfolders)."""
    raw_dir = (folder_path or "").strip()
    if not raw_dir:
        return []
    root = Path(os.path.expanduser(raw_dir))
    if not root.is_dir() and not root.is_absolute():
        try:
            import folder_paths  # type: ignore[import-not-found]

            cand = Path(folder_paths.get_input_directory()) / raw_dir
            if cand.is_dir():
                root = cand
        except Exception:
            pass
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")

    excludes = [tok.strip().lower() for tok in (exclude_patterns or "").split(",") if tok.strip()]
    out: list[tuple[str, np.ndarray]] = []
    for fp in sorted(root.iterdir()):
        if not fp.is_file() or fp.suffix.lower() not in _IMAGE_EXTS:
            continue
        low_name = fp.name.lower()
        if any(ex in low_name for ex in excludes):
            continue
        try:
            im = ImageOps.exif_transpose(Image.open(fp)).convert("RGB")
            out.append((fp.name, np.asarray(im)))
        except Exception as exc:
            print(f"[ComfyLLM:PortraitSheet] Skipping unreadable file '{fp.name}': {exc}")
    return out


class ComfyLLMReferenceSheetBuilder:
    """Smart face-aware portrait cropper & 2x2 / 3x2 multi-angle reference sheet builder."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "layout": (
                    list(LAYOUT_SPECS.keys()),
                    {
                        "default": "2x2 (4 panels)",
                        "tooltip": "Output grid layout: 2x2 (4 panels), 3x2 (6 panels), 2x3, 3x1, or 4x1.",
                    },
                ),
                "crop_mode": (
                    CROP_MODES,
                    {
                        "default": CROP_MODES[0],
                        "tooltip": "smart_face_solo uses InsightFace to lock onto the target person and exclude bystander faces.",
                    },
                ),
                "selection_mode": (
                    SELECTION_MODES,
                    {
                        "default": SELECTION_MODES[0],
                        "tooltip": "diverse_angles picks the sharpest frames covering front, 3/4, and side profile when extra photos are supplied.",
                    },
                ),
                "cell_size": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 256,
                        "max": 2048,
                        "step": 32,
                        "tooltip": "Per-panel square size in pixels (1024 -> 2048x2048 for 2x2; 896 -> 2688x1792 for 3x2).",
                    },
                ),
                "padding": (
                    "INT",
                    {
                        "default": 8,
                        "min": 0,
                        "max": 64,
                        "step": 2,
                        "tooltip": "Neutral divider border thickness (px) between panels.",
                    },
                ),
                "min_similarity": (
                    "FLOAT",
                    {
                        "default": 0.45,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Minimum InsightFace identity similarity to keep a photo (filters out wrong people / blurry misses).",
                    },
                ),
                "trim_black_bars": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically trim solid top/bottom letterbox bars from phone screenshots.",
                    },
                ),
                "folder_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional folder path containing source photos (e.g. /home/user/Pictures/portrait_set). Leave empty to use image_1..6 inputs.",
                    },
                ),
            },
            "optional": {
                "anchor_image": (
                    "IMAGE",
                    {
                        "tooltip": "Optional solo portrait of the target person to guarantee identity lock across group photos.",
                    },
                ),
                "image_1": (
                    "IMAGE",
                    {"tooltip": "Optional image slot 1 (single image, batch, or ComfyLLMImageBatch)."},
                ),
                "image_2": ("IMAGE", {"tooltip": "Optional image slot 2."}),
                "image_3": ("IMAGE", {"tooltip": "Optional image slot 3."}),
                "image_4": ("IMAGE", {"tooltip": "Optional image slot 4."}),
                "image_5": ("IMAGE", {"tooltip": "Optional image slot 5."}),
                "image_6": ("IMAGE", {"tooltip": "Optional image slot 6."}),
                "exclude_patterns": (
                    "STRING",
                    {
                        "default": "sheet,grid,contact,ai_gen",
                        "tooltip": "Comma-separated filename substrings to ignore when scanning folder_path.",
                    },
                ),
                "pad_top": ("FLOAT", {"default": 0.52, "min": 0.1, "max": 1.5, "step": 0.05}),
                "pad_bottom": ("FLOAT", {"default": 0.68, "min": 0.1, "max": 1.5, "step": 0.05}),
                "pad_side": ("FLOAT", {"default": 0.60, "min": 0.1, "max": 1.5, "step": 0.05}),
                "bg_gray": ("INT", {"default": 128, "min": 0, "max": 255, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("sheet", "cropped_batch", "report")
    FUNCTION = "build_sheet"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Builds a clean 2x2 / 3x2 / 2x3 / 3x1 / 4x1 portrait reference sheet from a folder "
        "and/or individual images with optional InsightFace identity matching and bystander exclusion."
    )

    def build_sheet(
        self,
        layout: str = "2x2 (4 panels)",
        crop_mode: str = CROP_MODES[0],
        selection_mode: str = SELECTION_MODES[0],
        cell_size: int = 1024,
        padding: int = 8,
        min_similarity: float = 0.45,
        trim_black_bars: bool = True,
        folder_path: str = "",
        anchor_image: Any = None,
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        image_5: Any = None,
        image_6: Any = None,
        exclude_patterns: str = "sheet,grid,contact,ai_gen",
        pad_top: float = 0.52,
        pad_bottom: float = 0.68,
        pad_side: float = 0.60,
        bg_gray: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        cols, rows = LAYOUT_SPECS.get(layout, (2, 2))
        max_panels = cols * rows
        cell_w = max(256, (int(cell_size) // 32) * 32)
        cell_h = cell_w

        # 1. Gather raw images from connected slots and/or folder_path
        raw_sources: list[tuple[str, np.ndarray]] = []
        for slot_idx, img_input in enumerate((image_1, image_2, image_3, image_4, image_5, image_6), start=1):
            if img_input is None:
                continue
            pils = tensor_to_pil_list(img_input)
            for b_idx, pil in enumerate(pils, start=1):
                tag = f"image_{slot_idx}" if len(pils) == 1 else f"image_{slot_idx}[{b_idx}]"
                raw_sources.append((tag, np.asarray(pil.convert("RGB"))))

        folder_err = ""
        if (folder_path or "").strip():
            try:
                raw_sources.extend(load_images_from_folder(folder_path, exclude_patterns=exclude_patterns))
            except Exception as exc:
                folder_err = str(exc)

        if not raw_sources:
            blank = Image.new("RGB", (cell_w, cell_h), (bg_gray, bg_gray, bg_gray))
            sheet = compose_sheet(
                [blank], cols=cols, rows=rows, cell_w=cell_w, cell_h=cell_h, padding=padding, bg_gray=bg_gray
            )
            msg = f"Error: No input images found. {folder_err}".strip()
            return (_pil_to_tensor([sheet]), _pil_to_tensor([blank]), msg)

        if trim_black_bars:
            raw_sources = [(name, trim_letterbox_bars(rgb)) for name, rgb in raw_sources]

        use_face = crop_mode.startswith("smart_face")
        face_app = _get_insightface_app() if use_face else None

        # 2. Extract target identity embedding (anchor_image -> else sharpest solo face)
        target_emb: np.ndarray | None = None
        anchor_note = "none (center_crop)"
        if face_app is not None and anchor_image is not None:
            anchor_pils = tensor_to_pil_list(anchor_image)
            if anchor_pils:
                a_rgb = np.asarray(anchor_pils[0].convert("RGB"))
                if trim_black_bars:
                    a_rgb = trim_letterbox_bars(a_rgb)
                a_faces, _ = _detect_faces_scaled(face_app, a_rgb)
                if a_faces:
                    best_a = max(a_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    target_emb = np.asarray(best_a.normed_embedding, dtype=np.float32)
                    anchor_note = "explicit anchor_image"

        # Pre-scan detections once when face_app is active
        detections: list[tuple[str, np.ndarray, list[Any], float]] = []
        if face_app is not None:
            for name, rgb in raw_sources:
                faces, scale = _detect_faces_scaled(face_app, rgb)
                detections.append((name, rgb, faces, scale))

            if target_emb is None:
                # Auto-pick anchor from sharpest solo face (1 face in frame) or largest face
                solo_scored: list[tuple[float, str, np.ndarray]] = []
                for name, rgb, faces, scale in detections:
                    if len(faces) == 1:
                        f = faces[0]
                        x1, y1, x2, y2 = [int(v / scale) for v in f.bbox]
                        roi = rgb[max(0, y1) : min(rgb.shape[0], y2), max(0, x1) : min(rgb.shape[1], x2)]
                        sharp = _compute_sharpness(roi)
                        pose = getattr(f, "pose", None)
                        yaw = abs(float(pose[1])) if pose is not None else 0.0
                        solo_scored.append((sharp - yaw * 2.0, name, np.asarray(f.normed_embedding, dtype=np.float32)))
                if solo_scored:
                    solo_scored.sort(key=lambda x: x[0], reverse=True)
                    target_emb = solo_scored[0][2]
                    anchor_note = f"auto solo anchor ({solo_scored[0][1]})"
                else:
                    for name, _rgb, faces, _scale in detections:
                        if faces:
                            best_f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                            target_emb = np.asarray(best_f.normed_embedding, dtype=np.float32)
                            anchor_note = f"auto largest face ({name})"
                            break

        # 3. Build candidates
        candidates: list[_CandidateFrame] = []
        skipped: list[tuple[str, str]] = []

        if face_app is not None and target_emb is not None:
            for idx, (name, rgb, faces, scale) in enumerate(detections):
                if not faces:
                    skipped.append((name, "no face detected"))
                    continue
                scored = sorted(
                    [(float(np.dot(np.asarray(f.normed_embedding, dtype=np.float32), target_emb)), f) for f in faces],
                    key=lambda x: x[0],
                    reverse=True,
                )
                sim, face = scored[0]
                if sim < float(min_similarity):
                    skipped.append((name, f"low similarity ({sim:.2f} < {min_similarity:.2f})"))
                    continue

                bbox = tuple(float(v) / scale for v in face.bbox)
                other_bboxes = [
                    (
                        float(of.bbox[0]) / scale,
                        float(of.bbox[1]) / scale,
                        float(of.bbox[2]) / scale,
                        float(of.bbox[3]) / scale,
                    )
                    for s, of in scored[1:]
                    if s < sim - 0.10
                ]
                fx1, fy1, fx2, fy2 = (
                    max(0, int(bbox[0])),
                    max(0, int(bbox[1])),
                    min(rgb.shape[1], int(bbox[2])),
                    min(rgb.shape[0], int(bbox[3])),
                )
                sharp = _compute_sharpness(rgb[fy1:fy2, fx1:fx2])
                pose = getattr(face, "pose", None)
                yaw = float(pose[1]) if pose is not None else 0.0
                pitch = float(pose[0]) if pose is not None else 0.0

                crop = _smart_face_crop(
                    rgb,
                    (bbox[0], bbox[1], bbox[2], bbox[3]),
                    other_bboxes,
                    cell_w=cell_w,
                    cell_h=cell_h,
                    pad_top=pad_top,
                    pad_bottom=pad_bottom,
                    pad_side=pad_side,
                )
                candidates.append(
                    _CandidateFrame(
                        source=name,
                        crop=crop,
                        sim=sim,
                        yaw=yaw,
                        pitch=pitch,
                        sharpness=sharp,
                        face_count=len(faces),
                        order_idx=idx,
                    )
                )
        else:
            for idx, (name, rgb) in enumerate(raw_sources):
                crop = _center_crop_resize(rgb, cell_w, cell_h)
                sharp = _compute_sharpness(rgb)
                candidates.append(
                    _CandidateFrame(
                        source=name,
                        crop=crop,
                        sim=1.0,
                        yaw=0.0,
                        pitch=0.0,
                        sharpness=sharp,
                        face_count=0,
                        order_idx=idx,
                    )
                )

        if not candidates:
            # Graceful fallback to center-crop so node never crashes ComfyUI execution
            for idx, (name, rgb) in enumerate(raw_sources[:max_panels]):
                candidates.append(
                    _CandidateFrame(
                        source=name,
                        crop=_center_crop_resize(rgb, cell_w, cell_h),
                        sim=0.0,
                        yaw=0.0,
                        pitch=0.0,
                        sharpness=_compute_sharpness(rgb),
                        face_count=0,
                        order_idx=idx,
                    )
                )
            anchor_note += " (fallback: center_crop — no candidates met min_similarity)"

        # 4. Select panels
        if selection_mode.startswith("diverse_angles") and face_app is not None and len(candidates) > max_panels:
            chosen = select_diverse_candidates(candidates, max_panels)
        else:
            chosen = candidates[:max_panels]

        panels = [c.crop for c in chosen]
        sheet_im = compose_sheet(
            panels,
            cols=cols,
            rows=rows,
            cell_w=cell_w,
            cell_h=cell_h,
            padding=int(padding),
            bg_gray=int(bg_gray),
        )

        # 5. Build Markdown summary report for ComfyLLMPreviewText
        lines = [
            f"### Portrait Reference Sheet Report (`{layout}` -> `{sheet_im.width}x{sheet_im.height}`)",
            f"- **Sources scanned:** {len(raw_sources)} | **Qualified:** {len(candidates)} | **Selected:** {len(chosen)} | **Skipped:** {len(skipped)}",
            f"- **Anchor:** `{anchor_note}` | **Mode:** `{crop_mode.split(' ')[0]}` / `{selection_mode.split(' ')[0]}`",
            "",
            "| Panel | Source | Sim | Yaw | Pitch | Sharp | Faces |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for idx, c in enumerate(chosen, start=1):
            lines.append(
                f"| #{idx} | `{c.source}` | {c.sim:.2f} | {c.yaw:+.0f}° | {c.pitch:+.0f}° | {c.sharpness:.0f} | {c.face_count} |"
            )
        if skipped:
            lines.append("")
            lines.append("**Skipped:** " + ", ".join(f"`{n}` ({r})" for n, r in skipped[:12]))
            if len(skipped) > 12:
                lines.append(f"*(+{len(skipped) - 12} more skipped)*")

        return (_pil_to_tensor([sheet_im]), _pil_to_tensor(panels), "\n".join(lines))
