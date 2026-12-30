"""Engine-agnostic utility nodes for ComfyUI-LLM (Image Batch, Preview, Save, Text Input/Concat)."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

try:
    from .llm_common import NODE_CATEGORY
except (ImportError, ValueError):
    from llm_common import NODE_CATEGORY


class ComfyLLMPreviewText:
    """Preview text output in the ComfyUI interface with rich Markdown, GFM tables, and collapsible thinking trace."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "text": ("STRING", {"forceInput": True, "tooltip": "Text input to render as rich Markdown."}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    INPUT_IS_LIST = False
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    OUTPUT_NODE = True
    FUNCTION = "preview_text"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Renders rich interactive Markdown, GFM tables, and provides one-click raw text copy."

    def preview_text(self, text: str = "", **kwargs: Any) -> dict[str, Any]:
        output_text = text if text is not None else kwargs.get("cached_text", "")
        return {"ui": {"text": [output_text]}, "result": (output_text,)}


class ComfyLLMSaveText:
    """Save text content to a file in the output directory with strict path traversal protection."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "filename": ("STRING", {"default": "ComfyLLM_Output.txt"}),
            },
            "optional": {
                "append": ("BOOLEAN", {"default": False}),
                "add_timestamp": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filepath",)
    OUTPUT_NODE = True
    FUNCTION = "save_text"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Saves generated text safely to ComfyUI/output/ with optional timestamping."

    def save_text(
        self,
        text: str,
        filename: str,
        append: bool = False,
        add_timestamp: bool = True,
    ) -> tuple[str]:
        try:
            import folder_paths  # type: ignore[import-not-found]

            output_dir = Path(folder_paths.get_output_directory()).resolve()
        except (ImportError, AttributeError):
            output_dir = (Path(__file__).resolve().parent / "output").resolve()

        output_dir.mkdir(parents=True, exist_ok=True)

        raw_name = os.path.basename(str(filename)).strip()
        clean_name = re.sub(r'[/\\:*?"<>|]', "_", raw_name)
        if not clean_name or clean_name in (".", ".."):
            clean_name = "ComfyLLM_Output.txt"

        if add_timestamp:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            name, ext = os.path.splitext(clean_name)
            if not ext:
                ext = ".txt"
            clean_name = f"{name}_{timestamp}{ext}"

        filepath = (output_dir / clean_name).resolve()
        if not filepath.is_relative_to(output_dir):
            filepath = output_dir / f"ComfyLLM_Output_{int(time.time())}.txt"

        mode = "a" if append else "w"
        with filepath.open(mode, encoding="utf-8") as f:
            f.write(text)
            if append:
                f.write("\n")

        print(f"[ComfyLLM] Text saved safely to: {filepath}")
        return (str(filepath),)


class ComfyLLMTextInput:
    """Simple multi-line text input node."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "text": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "text_input"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Simple multi-line text input node."

    def text_input(self, text: str) -> tuple[str]:
        return (text,)


class ComfyLLMTextConcat:
    """Concatenates up to 5 text inputs with a customizable delimiter."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "delimiter": ("STRING", {"default": "\n"}),
            },
            "optional": {
                "text1": ("STRING", {"forceInput": True}),
                "text2": ("STRING", {"forceInput": True}),
                "text3": ("STRING", {"forceInput": True}),
                "text4": ("STRING", {"forceInput": True}),
                "text5": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "text_concat"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Concatenates up to 5 text inputs with a customizable delimiter."

    def text_concat(
        self,
        delimiter: str,
        text1: str | None = None,
        text2: str | None = None,
        text3: str | None = None,
        text4: str | None = None,
        text5: str | None = None,
    ) -> tuple[str]:
        try:
            delimiter = delimiter.encode().decode("unicode_escape")
        except Exception:
            pass
        texts = [t for t in (text1, text2, text3, text4, text5) if t is not None]
        return (delimiter.join(texts),)


class ComfyLLMImageBatch:
    """Combines up to 9 reference/keyframe images with arbitrary resolutions into an ordered list."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "image_1": ("IMAGE", {"tooltip": "Primary reference / opening keyframe image (Slot 1)."}),
            },
            "optional": {
                "image_2": ("IMAGE", {"tooltip": "Second reference / keyframe image (Slot 2)."}),
                "image_3": ("IMAGE", {"tooltip": "Third reference / keyframe image (Slot 3)."}),
                "image_4": ("IMAGE", {"tooltip": "Fourth reference / keyframe image (Slot 4)."}),
                "image_5": ("IMAGE", {"tooltip": "Fifth reference / keyframe image (Slot 5)."}),
                "image_6": ("IMAGE", {"tooltip": "Sixth reference / keyframe image (Slot 6)."}),
                "image_7": ("IMAGE", {"tooltip": "Seventh reference / keyframe image (Slot 7)."}),
                "image_8": ("IMAGE", {"tooltip": "Eighth reference / keyframe image (Slot 8)."}),
                "image_9": ("IMAGE", {"tooltip": "Ninth reference / keyframe image (Slot 9)."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "combine_images"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Combines up to 9 images with arbitrary resolutions into an ordered reference/keyframe sequence."

    def combine_images(
        self,
        image_1: Any,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        image_5: Any = None,
        image_6: Any = None,
        image_7: Any = None,
        image_8: Any = None,
        image_9: Any = None,
    ) -> tuple[list[Any]]:
        images = [
            img
            for img in (image_1, image_2, image_3, image_4, image_5, image_6, image_7, image_8, image_9)
            if img is not None
        ]
        return (images,)
