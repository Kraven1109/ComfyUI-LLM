import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Add parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gguf_server import _extract_thinking_and_response
from hf_inference import (
    _HF_MODEL_CACHE,
    _get_cached_model,
    _make_hf_cache_key,
    _unload_cached_model,
)
from node_utils import ComfyLLMSaveText
from prompt_architect import _substitute_template


class TestCoreHardening(unittest.TestCase):
    # -------------------------------------------------------------------------
    # D1 & D2: Prompt Template Injection Immunity & Semantic Aliases
    # -------------------------------------------------------------------------

    def test_prompt_builder_injection_immunity(self):
        # Attack scenario: text_1 contains token placeholder {text_2}
        template = "Output: {text_1}"
        text_1 = "Value containing {text_2}"
        text_2 = "SECRET_INJECTED_DATA"

        result = _substitute_template(template, {"text_1": text_1, "text_2": text_2})

        # Single-pass substitution must output literal "{text_2}" without recursive expansion
        self.assertEqual(result, "Output: Value containing {text_2}")
        self.assertNotIn("SECRET_INJECTED_DATA", result)

    def test_prompt_builder_semantic_aliases(self):
        template = "Target: {input} | Context: {context} | Task: {instruction}"
        result = _substitute_template(
            template,
            {
                "text_1": "MiniMax H3",
                "text_2": "Video Generation Skill Docs",
                "text_3": "Generate 5 camera motions",
            },
        )

        self.assertEqual(
            result,
            "Target: MiniMax H3 | Context: Video Generation Skill Docs | Task: Generate 5 camera motions",
        )

    def test_prompt_builder_query_doc_aliases(self):
        template = "Query: {query} | Document: {doc}"
        result = _substitute_template(template, {"text_1": "Search Term", "text_2": "Full Article Text"})

        self.assertEqual(result, "Query: Search Term | Document: Full Article Text")

    # -------------------------------------------------------------------------
    # D3: Thinking Trace Extractor
    # -------------------------------------------------------------------------

    def test_thinking_extractor_closed_tag(self):
        raw = "<think>\nAnalyzing camera angles and lighting mood.\n</think>\nCinematic master shot of a cyber city."
        thinking, response = _extract_thinking_and_response(raw)

        self.assertEqual(thinking, "Analyzing camera angles and lighting mood.")
        self.assertEqual(response, "Cinematic master shot of a cyber city.")

    def test_thinking_extractor_unclosed_tag(self):
        # Scenario: Token limit reached while model was outputting thinking trace
        raw = "Initial response header.\n<think>\nOngoing deep reasoning without closing tag"
        thinking, response = _extract_thinking_and_response(raw)

        self.assertEqual(thinking, "Ongoing deep reasoning without closing tag")
        self.assertEqual(response, "Initial response header.")

    def test_thinking_extractor_no_tags(self):
        raw = "Direct prompt without any reasoning tags."
        thinking, response = _extract_thinking_and_response(raw)

        self.assertEqual(thinking, "")
        self.assertEqual(response, "Direct prompt without any reasoning tags.")

    # -------------------------------------------------------------------------
    # D6: SaveText Path Traversal Prevention
    # -------------------------------------------------------------------------

    def test_save_text_path_traversal_sanitization(self):
        saver = ComfyLLMSaveText()

        with tempfile.TemporaryDirectory() as temp_dir:
            from unittest.mock import MagicMock

            mock_fp = MagicMock()
            mock_fp.get_output_directory.return_value = temp_dir

            with patch.dict("sys.modules", {"folder_paths": mock_fp}):
                # Malicious relative traversal filename
                malicious_name = "../../outside_secret.txt"
                (saved_path,) = saver.save_text(
                    text="Safe content",
                    filename=malicious_name,
                    append=False,
                    add_timestamp=False,
                )

                # Verify file was sanitized and written strictly inside output directory
                saved_path_obj = Path(saved_path).resolve()
                output_dir_obj = Path(temp_dir).resolve()

                self.assertTrue(saved_path_obj.is_relative_to(output_dir_obj))
                self.assertEqual(saved_path_obj.name, "outside_secret.txt")
                self.assertTrue(saved_path_obj.is_file())

    # -------------------------------------------------------------------------
    # D17: HF Model Cache Thread-Safety & Multi-Dimensional Keying
    # -------------------------------------------------------------------------

    def test_hf_cache_key_generation(self):
        info_4bit = {"model_id": "Qwen/Qwen2-VL-7B-Instruct", "quantization": "4bit", "dtype": "bfloat16"}
        info_fp16 = {"model_id": "Qwen/Qwen2-VL-7B-Instruct", "quantization": "none", "dtype": "float16"}

        key_4bit = _make_hf_cache_key(info_4bit)
        key_fp16 = _make_hf_cache_key(info_fp16)

        self.assertNotEqual(key_4bit, key_fp16)
        self.assertIn("4bit", key_4bit)
        self.assertIn("none", key_fp16)

    def test_hf_cache_lifecycle(self):
        _unload_cached_model()

        dummy_model = {"state": "active"}
        dummy_proc = {"processor": "active"}
        model_info = {"model_id": "test_model", "quantization": "4bit", "model": dummy_model}
        proc_info = {"processor": dummy_proc}

        # Cache model
        m, p = _get_cached_model(model_info, proc_info)
        self.assertEqual(m, dummy_model)

        # Retrieve model
        m_cached, p_cached = _get_cached_model({"model_id": "test_model", "quantization": "4bit"}, {})
        self.assertEqual(m_cached, dummy_model)

        # Different quantization should NOT hit the old cache
        m_diff, _ = _get_cached_model({"model_id": "test_model", "quantization": "8bit"}, {})
        self.assertIsNone(m_diff)

        # Unload
        unloaded = _unload_cached_model()
        self.assertTrue(unloaded)
        self.assertIsNone(_HF_MODEL_CACHE["model"])

    def test_secrets_manager_reads_legacy_and_writes_primary(self):
        import json

        import secrets_manager

        with tempfile.TemporaryDirectory() as td:
            primary = Path(td) / "comfyllm_secrets.json"
            legacy = Path(td) / "comfyllama_secrets.json"
            legacy.write_text(json.dumps({"openrouter_api_key": "sk-legacy-123"}), encoding="utf-8")

            with patch.object(secrets_manager, "_get_secrets_paths", return_value=(primary, legacy)):
                # Transparent read fallback from legacy file
                self.assertEqual(secrets_manager.get_secret("openrouter_api_key"), "sk-legacy-123")
                # Saving a new secret migrates legacy keys into primary file
                secrets_manager.save_secret("groq_api_key", "gsk-new-456")
                self.assertTrue(primary.exists())
                self.assertEqual(secrets_manager.get_secret("groq_api_key"), "gsk-new-456")
                self.assertEqual(secrets_manager.get_secret("openrouter_api_key"), "sk-legacy-123")


if __name__ == "__main__":
    unittest.main()
