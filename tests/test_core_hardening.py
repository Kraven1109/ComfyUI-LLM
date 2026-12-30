import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Add parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import llm_common
from gguf_server import _extract_thinking_and_response
from node_utils import (
    ComfyLLMImageBatch,
    ComfyLLMPreviewText,
    ComfyLLMSaveText,
    ComfyLLMTextConcat,
    ComfyLLMTextInput,
)
from prompt_architect import _substitute_template

try:
    from hf_inference import (
        _HF_MODEL_CACHE,
        _get_cached_model,
        _make_hf_cache_key,
        _unload_cached_model,
    )

    _HAS_HF_INFERENCE = True
except ModuleNotFoundError:
    _HAS_HF_INFERENCE = False
    _HF_MODEL_CACHE = {}
    _get_cached_model = None
    _make_hf_cache_key = None
    _unload_cached_model = None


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

    @unittest.skipUnless(_HAS_HF_INFERENCE, "requires torch / hf_inference")
    def test_hf_cache_key_generation(self):
        assert _make_hf_cache_key is not None
        info_4bit = {"model_id": "Qwen/Qwen2-VL-7B-Instruct", "quantization": "4bit", "dtype": "bfloat16"}
        info_fp16 = {"model_id": "Qwen/Qwen2-VL-7B-Instruct", "quantization": "none", "dtype": "float16"}

        key_4bit = _make_hf_cache_key(info_4bit)
        key_fp16 = _make_hf_cache_key(info_fp16)

        self.assertNotEqual(key_4bit, key_fp16)
        self.assertIn("4bit", key_4bit)
        self.assertIn("none", key_fp16)

    @unittest.skipUnless(_HAS_HF_INFERENCE, "requires torch / hf_inference")
    def test_hf_cache_lifecycle(self):
        assert _get_cached_model is not None and _unload_cached_model is not None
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
                # Primary file must have restrictive 0o600 permissions on POSIX
                if os.name == "posix":
                    self.assertEqual(stat.S_IMODE(primary.stat().st_mode), 0o600)
                # Verify whitespace stripping & primary precedence over legacy
                secrets_manager.save_secret("openrouter_api_key", "  sk-primary-override  ")
                self.assertEqual(secrets_manager.get_secret("openrouter_api_key"), "sk-primary-override")
                saved_raw = primary.read_text(encoding="utf-8")
                self.assertIn("\n  ", saved_raw)

                # Empty/whitespace save is a safe no-op
                empty_primary = Path(td) / "empty_primary.json"
                empty_legacy = Path(td) / "empty_legacy.json"
                with patch.object(secrets_manager, "_get_secrets_paths", return_value=(empty_primary, empty_legacy)):
                    secrets_manager.save_secret("groq_api_key", "   ")
                    self.assertFalse(empty_primary.exists())
                    with (
                        patch.dict(
                            os.environ,
                            {
                                "HF_TOKEN": "hf-env-1",
                                "OPENROUTER_API_KEY": "or-env-1",
                                "DEEPSEEK_API_KEY": "ds-env-1",
                                "GROQ_API_KEY": " env-groq ",
                                "OPENAI_API_KEY": "oa-env-1",
                                "CUSTOM_TOKEN": "tok-1",
                            },
                            clear=True,
                        ),
                        patch.object(Path, "home", return_value=Path(td)),
                    ):
                        self.assertEqual(secrets_manager.get_secret("hf_token"), "hf-env-1")
                        self.assertEqual(secrets_manager.get_secret("openrouter_api_key"), "or-env-1")
                        self.assertEqual(secrets_manager.get_secret("deepseek_api_key"), "ds-env-1")
                        self.assertEqual(secrets_manager.get_secret("groq_api_key"), "env-groq")
                        self.assertEqual(secrets_manager.get_secret("openai_api_key"), "oa-env-1")
                        self.assertEqual(secrets_manager.get_secret("custom_token"), "tok-1")
                        self.assertEqual(secrets_manager.get_secret("nonexistent_key_xyz"), "")

                        # Secondary alias HUGGINGFACE_TOKEN & HF CLI cache file fallback
                        os.environ.pop("HF_TOKEN")
                        os.environ["HUGGINGFACE_TOKEN"] = "hf-alias-2"
                        self.assertEqual(secrets_manager.get_secret("hf_token"), "hf-alias-2")

                        hf_tok_file = Path(td) / ".cache" / "huggingface" / "token"
                        hf_tok_file.parent.mkdir(parents=True, exist_ok=True)
                        hf_tok_file.write_text("  hf-cli-cached  \n", encoding="utf-8")
                        self.assertEqual(secrets_manager.get_secret("hf_token"), "hf-cli-cached")
                        self.assertEqual(secrets_manager.get_secret("HF_TOKEN"), "hf-cli-cached")
                        # Non-HF key must not read HF token cache
                        self.assertEqual(secrets_manager.get_secret("unknown_other"), "")

    def test_save_text_modes_timestamp_nested_dir_and_edge_filenames(self):
        from unittest.mock import MagicMock

        saver = ComfyLLMSaveText()
        with tempfile.TemporaryDirectory() as temp_dir:
            nested_out = Path(temp_dir) / "nested" / "sub"
            mock_fp = MagicMock()
            mock_fp.get_output_directory.return_value = str(nested_out)

            with patch.dict("sys.modules", {"folder_paths": mock_fp}):
                # Creates missing nested output dir, sanitizes illegal chars, overwrites when append=False
                (p1,) = saver.save_text(text="line1", filename='bad:name*?"<>|.txt', append=False, add_timestamp=False)
                p1_path = Path(p1)
                self.assertTrue(nested_out.is_dir())
                self.assertEqual(p1_path.name, "bad_name______.txt")
                self.assertEqual(p1_path.read_text(encoding="utf-8"), "line1")

                # append=True appends with trailing newline; append=False overwrites
                saver.save_text(text="line2", filename='bad:name*?"<>|.txt', append=True, add_timestamp=False)
                self.assertEqual(p1_path.read_text(encoding="utf-8"), "line1line2\n")
                saver.save_text(text="fresh", filename='bad:name*?"<>|.txt', append=False, add_timestamp=False)
                self.assertEqual(p1_path.read_text(encoding="utf-8"), "fresh")

                # Default args (append=False, add_timestamp=True) + missing extension defaults to .txt
                (p_ts,) = saver.save_text(text="stamped", filename="report")
                p_ts_name = Path(p_ts).name
                self.assertRegex(p_ts_name, r"^report_\d{8}_\d{6}\.txt$")

                # Dot / empty filenames fall back to ComfyLLM_Output.txt
                for bad in ("", "   ", ".", ".."):
                    (p_fb,) = saver.save_text(text="ok", filename=bad, append=False, add_timestamp=False)
                    self.assertEqual(Path(p_fb).name, "ComfyLLM_Output.txt")

    def test_utility_nodes_preview_concat_input_and_image_batch(self):
        preview = ComfyLLMPreviewText()
        res = preview.preview_text(text="hello")
        self.assertEqual(res, {"ui": {"text": ["hello"]}, "result": ("hello",)})
        res_cached = preview.preview_text(text=None, cached_text="from_cache")  # type: ignore[arg-type]
        self.assertEqual(res_cached, {"ui": {"text": ["from_cache"]}, "result": ("from_cache",)})

        self.assertEqual(ComfyLLMTextInput().text_input("abc"), ("abc",))
        self.assertEqual(ComfyLLMTextConcat().text_concat(r"\n", "a", None, "b", "c"), ("a\nb\nc",))
        self.assertEqual(
            ComfyLLMImageBatch().combine_images("img1", None, "img3", image_9="img9"), (["img1", "img3", "img9"],)
        )

    def test_llm_common_thinking_messages_jsonc_and_response_meta(self):
        # Thinking extraction: empty, custom tag, multiple blocks, unclosed, budget-exhausted
        self.assertEqual(llm_common.extract_thinking_and_text(""), ("", ""))
        c1, t1 = llm_common.extract_thinking_and_text(
            "<think>step 1</think><reasoning>step 2</reasoning>Final answer.",
            custom_tag="reasoning",
        )
        self.assertEqual(c1, "Final answer.")
        self.assertEqual(t1, "step 1\n\n---\n\nstep 2")
        c2, t2 = llm_common.extract_thinking_and_text("<thought>only reasoning")
        self.assertIn("Increase max_tokens", c2)
        self.assertEqual(t2, "only reasoning")

        # Chat messages builder
        msgs_text = llm_common.build_chat_messages("hello", system_prompt="  sys  ")
        self.assertEqual(msgs_text, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}])
        msgs_mm = llm_common.build_chat_messages(
            "describe", system_prompt="   ", image_urls=["data:image/jpeg;base64,AA=="]
        )
        self.assertEqual(len(msgs_mm), 1)
        self.assertEqual(msgs_mm[0]["content"][0]["type"], "image_url")
        self.assertEqual(msgs_mm[0]["content"][1], {"type": "text", "text": "describe"})

        # strip_jsonc: line comments, block comments, escaped quotes inside strings, trailing commas
        raw_jsonc = """{
            // line comment
            "url": "https://example.com/a//b /* not comment */ \\"q\\"",
            /* block
               comment */
            "arr": [1, 2,],
        }"""
        parsed = __import__("json").loads(llm_common.strip_jsonc(raw_jsonc))
        self.assertEqual(parsed["url"], 'https://example.com/a//b /* not comment */ "q"')
        self.assertEqual(parsed["arr"], [1, 2])

        # extract_response_meta: full normalization + flat usage + cache_n backfill + non-dict guard
        self.assertEqual(llm_common.extract_response_meta("bad"), {})  # type: ignore[arg-type]
        meta_flat = llm_common.extract_response_meta(
            {
                "model": "  my-model  ",
                "choices": [{"finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": 120.0,
                    "completion_tokens": 30,
                    "total_tokens": 150,
                    "cached_tokens": 80,
                    "reasoning_tokens": 10,
                },
                "timings": {
                    "cache_n": 80,
                    "prompt_n": 40,
                    "predicted_n": 30,
                    "prompt_ms": 12.345,
                    "predicted_ms": 50.678,
                    "prompt_per_second": 3240.123,
                    "predicted_per_second": 59.199,
                },
            }
        )
        self.assertEqual(meta_flat["response_model"], "my-model")
        self.assertEqual(meta_flat["finish_reason"], "length")
        self.assertEqual(
            meta_flat["usage"],
            {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
                "cached_tokens": 80,
                "reasoning_tokens": 10,
            },
        )
        self.assertEqual(meta_flat["timings"]["cache_n"], 80)
        self.assertEqual(meta_flat["timings"]["prompt_n"], 40)
        self.assertEqual(meta_flat["timings"]["predicted_n"], 30)
        self.assertEqual(meta_flat["timings"]["prompt_ms"], 12.35)
        self.assertEqual(meta_flat["timings"]["predicted_ms"], 50.68)
        self.assertEqual(meta_flat["timings"]["prompt_per_second"], 3240.12)
        self.assertEqual(meta_flat["timings"]["predicted_per_second"], 59.2)

        meta_backfill = llm_common.extract_response_meta({"timings": {"cache_n": 64}})
        self.assertEqual(meta_backfill["usage"]["cached_tokens"], 64)

        # post_chat_completion: out_meta population, custom headers, 503 retry, and network error path
        import io
        import urllib.error
        from unittest.mock import MagicMock

        llm_common._UNSUPPORTED_EXTRA_FIELDS.clear()
        calls: list[dict[str, object]] = []

        def fake_urlopen(req, timeout=0):
            calls.append({"url": req.full_url, "headers": dict(req.header_items()), "timeout": timeout})
            if len(calls) == 1:
                raise urllib.error.HTTPError(req.full_url, 503, "Busy", {}, io.BytesIO(b"overloaded"))  # type: ignore[arg-type]
            resp = MagicMock()
            resp.read.return_value = b'{"model":"m1","choices":[{"finish_reason":"stop","message":{"content":"ok","reasoning_content":"plan"}}]}'
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        out_meta: dict[str, object] = {}
        with (
            patch.object(llm_common.urllib.request, "urlopen", side_effect=fake_urlopen),
            patch.object(llm_common.time, "sleep") as mock_sleep,
        ):
            text_out, think_out = llm_common.post_chat_completion(
                "http://127.0.0.1:9997/v1/chat/completions",
                {"model": "m1", "messages": []},
                headers={"Authorization": "Bearer tok"},
                timeout_seconds=15,
                max_retries=1,
                out_meta=out_meta,
            )
        self.assertEqual((text_out, think_out), ("ok", "plan"))
        self.assertEqual(out_meta["attempts"], 2)
        self.assertEqual(out_meta["response_model"], "m1")
        self.assertIsInstance(out_meta["http_latency_s"], float)
        self.assertEqual(calls[0]["timeout"], 15)
        self.assertEqual(calls[0]["headers"].get("Authorization"), "Bearer tok")  # type: ignore[union-attr]
        mock_sleep.assert_called_once_with(2)

        with (
            patch.object(llm_common.urllib.request, "urlopen", side_effect=OSError("conn refused")),
            patch.object(llm_common.time, "sleep"),
        ):
            err_text, err_think, err_meta = llm_common.post_chat_completion_with_meta(
                "http://127.0.0.1:9996/v1/chat/completions",
                {"model": "m1", "messages": []},
                max_retries=0,
            )
        self.assertIn("Error connecting to API", err_text)
        self.assertEqual(err_think, "")
        self.assertEqual(err_meta["attempts"], 1)


if __name__ == "__main__":
    unittest.main()
