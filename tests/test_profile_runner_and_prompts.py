from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import llm_common
import profile_runner
import prompt_architect

try:
    import hf_inference

    _HAS_HF_INFERENCE = True
except ModuleNotFoundError:
    _HAS_HF_INFERENCE = False
    hf_inference = None  # type: ignore[assignment]


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr
        self.shape = arr.shape

    def unsqueeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(np.expand_dims(self._arr, axis=dim))

    def __getitem__(self, idx: int) -> _FakeTensor:
        return _FakeTensor(self._arr[idx])

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class TestProfileRunner(unittest.TestCase):
    def test_strip_jsonc_preserves_urls_inside_strings(self):
        raw = """{
          // top comment
          "base_url": "http://127.0.0.1:8080/v1", /* trailing comment */
          "items": [1, 2,],
        }"""
        parsed = json.loads(llm_common.strip_jsonc(raw))
        self.assertEqual(parsed["base_url"], "http://127.0.0.1:8080/v1")
        self.assertEqual(parsed["items"], [1, 2])

    def test_end_user_fallback_works_without_local_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            # Only example files present (or none at all) -> still yields usable OpenAI endpoints
            with patch.object(profile_runner, "_CONFIGS_DIR", cfg_dir):
                profiles = profile_runner.load_profiles_catalog()
        self.assertGreaterEqual(len(profiles), 2)
        self.assertTrue(any(p.mode == "openai_endpoint" for p in profiles))

    def test_temp_json_config_substitution_and_cleanup_on_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            fake_bin = tmp_root / "fake_server"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            prof = profile_runner.RunnerProfile(
                id="generic-temp-cfg",
                name="Generic Adapter Server",
                mode="spawn_server",
                vision=True,
                host="127.0.0.1",
                port=8099,
                ready_path="/health",
                command=[str(fake_bin), "--config", "{TEMP_CONFIG_PATH}", "--port", "{PORT}"],
                required_files=[str(fake_bin)],
                temp_json_config={
                    "host": "{HOST}",
                    "port": "{PORT_INT}",
                    "models_dir": "{MODELS_DIR}",
                },
            )
            host_cfg = {
                "server": {"HOST": "127.0.0.1", "PORT": "8080", "THREADS": "4"},
                "vars": {"linux": {"MODELS_DIR": "/opt/models"}, "windows": {"MODELS_DIR": "D:/models"}},
            }
            created_temp_files: list[str] = []
            proc = MagicMock()
            proc.pid = 7788
            proc.poll.return_value = None

            def fake_popen(cmd: list[str], **_kwargs) -> MagicMock:
                idx = cmd.index("--config") + 1
                cfg_path = cmd[idx]
                created_temp_files.append(cfg_path)
                payload = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
                self.assertEqual(payload["host"], "127.0.0.1")
                self.assertEqual(payload["port"], 8099)
                self.assertIsInstance(payload["port"], int)
                self.assertEqual(payload["models_dir"], "/opt/models")
                return proc

            runner = profile_runner.ComfyLLMProfileRunner()
            with (
                patch.object(profile_runner, "load_host_config", return_value=host_cfg),
                patch.object(profile_runner, "load_profiles_catalog", return_value=[prof]),
                patch.object(profile_runner, "_listener_pid", return_value=None),
                patch.object(profile_runner, "unload_comfy_vram") as mock_unload,
                patch.object(profile_runner, "check_comfy_interrupted", side_effect=KeyboardInterrupt("Cancelled")),
                patch.object(profile_runner, "terminate_process_tree") as mock_term,
                patch("subprocess.Popen", side_effect=fake_popen),
                self.assertRaises(KeyboardInterrupt),
            ):
                runner.run(
                    profile="Generic Adapter Server",
                    execution_mode="one_shot (Auto-Boot & Free VRAM)",
                    prompt="hi",
                    system_prompt="sys",
                    max_tokens=128,
                    reasoning_effort="auto",
                    override_sampling=False,
                    temperature=0.7,
                    top_p=0.95,
                    top_k=20,
                    min_p=0.05,
                    presence_penalty=0.0,
                    repetition_penalty=1.0,
                    seed=-1,
                    unload_comfy_models=True,
                )

            mock_unload.assert_called_once_with(unload_models=True)
            self.assertEqual(mock_term.call_count, 1)
            self.assertEqual(mock_term.call_args.args, (proc, 8099))
            self.assertEqual(len(created_temp_files), 1)
            self.assertFalse(Path(created_temp_files[0]).exists())

    def test_terminate_process_tree_uses_taskkill_on_windows(self):
        proc = MagicMock()
        proc.pid = 9911
        proc.poll.return_value = None
        with (
            patch.object(profile_runner.sys, "platform", "win32"),
            patch.object(profile_runner, "_listener_pid", return_value=None),
            patch("subprocess.run") as mock_sub_run,
        ):
            profile_runner.terminate_process_tree(proc, 8080)
        mock_sub_run.assert_called_once_with(
            ["taskkill", "/PID", "9911", "/T", "/F"],
            capture_output=True,
            timeout=8,
        )

    def test_resolve_profile_supports_stable_id_and_url_override(self):
        p = profile_runner.RunnerProfile(id="stable-id-v1", name="Pretty Name", mode="openai_endpoint")
        resolved = profile_runner.resolve_profile([p], "Other", profile_override="stable-id-v1")
        self.assertEqual(resolved.id, "stable-id-v1")

        url_prof = profile_runner.resolve_profile([p], "Other", profile_override="http://127.0.0.1:9000/v1")
        self.assertEqual(url_prof.mode, "openai_endpoint")
        self.assertEqual(url_prof.port, 9000)

    def test_parse_chat_completion_surfaces_hint_when_reasoning_exhausts_budget(self):
        cleaned, thinking = llm_common.parse_chat_completion(
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning_content": "Thinking through all 3 reference images carefully...",
                        }
                    }
                ]
            }
        )
        self.assertIn("spent entire token budget on reasoning", cleaned)
        self.assertIn("Thinking through all 3 reference images", thinking)

    def test_spawn_server_appends_log_tail_when_request_crashes_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "fake_llama"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            prof = profile_runner.RunnerProfile(
                id="crash-mid-req",
                name="Crash Mid Req",
                mode="spawn_server",
                vision=False,
                host="127.0.0.1",
                port=8097,
                ready_path="/health",
                command=[str(fake_bin)],
                required_files=[str(fake_bin)],
            )
            host_cfg = {"server": {"HOST": "127.0.0.1", "PORT": "8097", "THREADS": "4"}, "vars": {}}
            proc = MagicMock()
            proc.pid = 7799
            proc.returncode = 1
            proc.poll.side_effect = [None, 1, 1, 1]

            def fake_popen(_cmd: list[str], **kwargs) -> MagicMock:
                kwargs["stdout"].write("0.03.434 E CUDA error: out of memory\n")
                return proc

            runner = profile_runner.ComfyLLMProfileRunner()
            with (
                patch.object(profile_runner, "load_host_config", return_value=host_cfg),
                patch.object(profile_runner, "load_profiles_catalog", return_value=[prof]),
                patch.object(profile_runner, "_listener_pid", return_value=None),
                patch.object(profile_runner, "unload_comfy_vram"),
                patch.object(profile_runner, "check_comfy_interrupted"),
                patch.object(profile_runner, "is_endpoint_ready", return_value=True),
                patch.object(profile_runner, "detect_loaded_model_id", return_value="default"),
                patch.object(
                    profile_runner,
                    "post_chat_completion",
                    return_value=("Error connecting to API (http://127.0.0.1:8097/v1/chat/completions): refused", ""),
                ),
                patch.object(profile_runner, "terminate_process_tree"),
                patch("subprocess.Popen", side_effect=fake_popen),
            ):
                out_text, _, _ = runner.run(
                    profile="Crash Mid Req",
                    execution_mode="one_shot (Auto-Boot & Free VRAM)",
                    prompt="hi",
                    system_prompt="sys",
                    max_tokens=128,
                    reasoning_effort="auto",
                    override_sampling=False,
                    temperature=0.7,
                    top_p=0.95,
                    top_k=20,
                    min_p=0.05,
                    presence_penalty=0.0,
                    repetition_penalty=1.0,
                    seed=-1,
                    unload_comfy_models=True,
                )
        self.assertIn("crashed/exited with code 1", out_text)
        self.assertIn("CUDA error: out of memory", out_text)

    def test_reasoning_budget_ratios_and_override(self):
        self.assertEqual(profile_runner.compute_reasoning_budget(max_tokens=4096, reasoning_effort="none"), 0)
        self.assertEqual(profile_runner.compute_reasoning_budget(max_tokens=4096, reasoning_effort="low"), 819)
        self.assertEqual(profile_runner.compute_reasoning_budget(max_tokens=4096, reasoning_effort="auto"), 1638)
        self.assertEqual(profile_runner.compute_reasoning_budget(max_tokens=4096, reasoning_effort="medium"), 1638)
        self.assertEqual(profile_runner.compute_reasoning_budget(max_tokens=4096, reasoning_effort="high"), 2458)
        # Override is always clamped to preserve at least min(128, max_tokens // 4) output tokens
        self.assertEqual(
            profile_runner.compute_reasoning_budget(
                max_tokens=2048,
                reasoning_effort="medium",
                thinking_budget_override=5000,
            ),
            1920,
        )

    def test_adaptive_ctx_size_handles_vram_tiers_web_docs_and_hybrid_kv(self):
        self.assertEqual(profile_runner.compute_vram_safe_ctx_bounds(12.0, 12.0), (16384, 32768))
        self.assertEqual(profile_runner.compute_vram_safe_ctx_bounds(23.5, 24.0), (32768, 65536))

        llama_prof = profile_runner.RunnerProfile(
            id="llama-27b",
            name="Llama 27B",
            mode="spawn_server",
            command=["llama-server", "--ctx-size", "65536"],
        )
        small_need = profile_runner.estimate_required_ctx_tokens(
            prompt="Short edit", system_prompt="Sys", image_count=1, max_tokens=4096
        )
        self.assertEqual(
            profile_runner.resolve_target_ctx_size(
                llama_prof, requested_ctx_size=0, needed_tokens=small_need, free_vram_gb=23.0, total_vram_gb=24.0
            ),
            32768,
        )
        self.assertEqual(
            profile_runner.resolve_target_ctx_size(
                llama_prof, requested_ctx_size=0, needed_tokens=small_need, free_vram_gb=11.8, total_vram_gb=12.0
            ),
            16384,
        )
        # Large fetched web docs (<reference_docs>) push demand above 32768 -> scales cleanly up to 49152/65536
        web_need = profile_runner.estimate_required_ctx_tokens(
            prompt="x" * 70000, system_prompt="Sys" * 200, image_count=4, max_tokens=4096
        )
        self.assertEqual(
            profile_runner.resolve_target_ctx_size(
                llama_prof, requested_ctx_size=0, needed_tokens=web_need, free_vram_gb=23.0, total_vram_gb=24.0
            ),
            49152,
        )
        # Explicit override beats Auto cleanly in both CLI command & temp_json_config
        overridden_cmd = profile_runner._apply_ctx_override(
            ["ninfer-serve", "--max-context", "163840", "--kv-capacity", "163840", "--host-kv-mib", "16384"],
            24576,
        )
        self.assertEqual(
            overridden_cmd,
            ["ninfer-serve", "--max-context", "24576", "--kv-capacity", "24576", "--host-kv-mib", "16384"],
        )
        hybrid_prof = profile_runner.RunnerProfile(
            id="ninfer-27b",
            name="NInfer",
            mode="spawn_server",
            command=overridden_cmd,
        )
        # Auto keeps hybrid-KV profile's tuned max-context when needed_tokens fits
        self.assertEqual(
            profile_runner.resolve_target_ctx_size(
                hybrid_prof, requested_ctx_size=0, needed_tokens=small_need, free_vram_gb=23.0, total_vram_gb=24.0
            ),
            24576,
        )

    def test_post_chat_completion_auto_fallback_on_http_400_and_caches(self):
        llm_common._UNSUPPORTED_EXTRA_FIELDS.clear()
        seen_payloads: list[dict[str, object]] = []

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_args: object) -> None:
                pass

        def fake_urlopen(req, timeout: int = 30):
            body = json.loads(req.data.decode("utf-8"))
            seen_payloads.append(body)
            if "reasoning_budget_tokens" in body:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},  # type: ignore[arg-type]
                    io.BytesIO(b'{"error":"unknown field: reasoning_budget_tokens"}'),
                )
            if "reasoning_effort" in body:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},  # type: ignore[arg-type]
                    io.BytesIO(b'{"error":"Unsupported parameter: reasoning_effort for gpt-4o"}'),
                )
            return _FakeResp(json.dumps({"choices": [{"message": {"content": "clean fallback prompt"}}]}).encode())

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out1, _ = llm_common.post_chat_completion(
                "http://127.0.0.1:9999/v1/chat/completions",
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "medium",
                    "reasoning_budget_tokens": 800,
                },
                budget_cache_key="http://127.0.0.1:9999/v1/chat/completions::non-think",
            )
            out2, _ = llm_common.post_chat_completion(
                "http://127.0.0.1:9999/v1/chat/completions",
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi2"}],
                    "reasoning_effort": "medium",
                    "reasoning_budget_tokens": 800,
                },
                budget_cache_key="http://127.0.0.1:9999/v1/chat/completions::non-think",
            )

        self.assertEqual(out1, "clean fallback prompt")
        self.assertEqual(out2, "clean fallback prompt")
        # Call 1 stripped reasoning_budget_tokens -> 400 -> stripped reasoning_effort -> 200;
        # Call 2 skipped BOTH rejected fields immediately via session cache
        self.assertEqual(len(seen_payloads), 4)
        self.assertNotIn("reasoning_budget_tokens", seen_payloads[-1])
        self.assertNotIn("reasoning_effort", seen_payloads[-1])

    def test_post_chat_completion_does_not_cache_400_when_retry_also_fails(self):
        llm_common._UNSUPPORTED_EXTRA_FIELDS.clear()
        cache_key = "http://127.0.0.1:9998/v1/chat/completions::ctx-err"

        def always_400(req, timeout: int = 30):
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},  # type: ignore[arg-type]
                io.BytesIO(b'{"error":"context length exceeded"}'),
            )

        with patch("urllib.request.urlopen", side_effect=always_400):
            out, _ = llm_common.post_chat_completion(
                "http://127.0.0.1:9998/v1/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": "hi"}], "reasoning_budget_tokens": 800},
                budget_cache_key=cache_key,
            )
        self.assertIn("HTTP Error 400", out)
        self.assertNotIn(cache_key, llm_common._UNSUPPORTED_EXTRA_FIELDS)


class TestPromptArchitectAndMultiImageHF(unittest.TestCase):
    def test_kv_cache_keeps_web_context_in_user_prompt_and_truncates(self):
        long_docs = ("Paragraph line of web documentation.\n" * 80).strip()
        user_prompt, sys_prompt, summary = prompt_architect.build_structured_prompts(
            prompt_or_template="A rainy Tokyo alley with neon signs.",
            task_intent="t2i_expand",
            target_model="flux",
            output_format="clean_prompt_only",
            policy="english_standard",
            web_context=long_docs,
            max_web_context_chars=600,
        )
        self.assertNotIn("Paragraph line of web documentation", sys_prompt)
        self.assertTrue(user_prompt.startswith("<reference_docs>"))
        self.assertIn("</reference_docs>", user_prompt)
        self.assertIn("truncated at 600 chars", user_prompt)
        self.assertTrue(user_prompt.endswith("A rainy Tokyo alley with neon signs."))
        self.assertIn("Web reference context truncated to 600 chars", summary)

    def test_conflict_resolution_suppresses_negative_on_positive_only_models(self):
        _user_prompt, sys_prompt, summary = prompt_architect.build_structured_prompts(
            prompt_or_template='Minimalist poster reading "HELLO WORLD"',
            task_intent="t2i_expand",
            target_model="zit",
            output_format="positive_negative_split",
            policy="english_direct_literal",
        )
        self.assertIn("POSITIVE-ONLY", sys_prompt)
        self.assertIn("supports_negative=false", summary)

    def test_unknown_model_clean_prompt_only_forbids_apologies_and_warns_in_summary(self):
        presets = prompt_architect.load_prompt_presets()
        with patch.object(prompt_architect, "search_web_knowledge") as mock_search:
            user_prompt, sys_prompt, summary = prompt_architect.build_structured_prompts(
                prompt_or_template="Portrait in moonlight",
                task_intent="t2i_expand",
                target_model="custom_model",
                output_format="clean_prompt_only",
                policy="english_standard",
                custom_target_model="BrandNewGen-9000",
                auto_web_research_if_unknown=False,
                presets=presets,
            )
        mock_search.assert_not_called()
        self.assertEqual(user_prompt, "Portrait in moonlight")
        self.assertIn("NEVER invent undocumented magic tags", sys_prompt)
        self.assertIn("Do NOT write meta-apologies", sys_prompt)
        self.assertIn("Missing docs notice", summary)

        # When explicitly toggled True and web_context is empty -> searches and puts result in user_prompt ONLY
        with patch.object(
            prompt_architect,
            "search_web_knowledge",
            return_value=("Official syntax guide for BrandNewGen-9000", "https://example.com/guide"),
        ) as mock_search_on:
            u2, s2, sum2 = prompt_architect.build_structured_prompts(
                prompt_or_template="Portrait in moonlight",
                task_intent="t2i_expand",
                target_model="custom_model",
                output_format="clean_prompt_only",
                policy="english_standard",
                custom_target_model="BrandNewGen-9000",
                auto_web_research_if_unknown=True,
                presets=presets,
            )
        mock_search_on.assert_called_once()
        self.assertIn("<reference_docs>\nOfficial syntax guide for BrandNewGen-9000\n</reference_docs>", u2)
        self.assertNotIn("Official syntax guide", s2)
        self.assertIn("Auto web research fetched docs", sum2)

    def test_local_toml_override_merges_non_destructively(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            (cfg_dir / "system_prompts.toml").write_text(
                '[tasks.t1]\nlabel = "T1"\ninstruction = "Base T1"\n\n[models.m1]\nlabel = "M1"\nrules = "Base M1"\n',
                encoding="utf-8",
            )
            (cfg_dir / "system_prompts.local.toml").write_text(
                '[models.m1]\nrules = "Custom M1"\n\n[models.m2]\nlabel = "M2"\nrules = "New M2"\n',
                encoding="utf-8",
            )
            with patch.object(prompt_architect, "_CONFIGS_DIR", cfg_dir):
                merged = prompt_architect.load_prompt_presets()
        self.assertEqual(merged["tasks"]["t1"]["instruction"], "Base T1")
        self.assertEqual(merged["models"]["m1"]["label"], "M1")
        self.assertEqual(merged["models"]["m1"]["rules"], "Custom M1")
        self.assertEqual(merged["models"]["m2"]["label"], "M2")

    def test_canonical_toml_loads_all_14_models_and_resolves_new_presets(self):
        presets = prompt_architect.load_prompt_presets()
        self.assertGreaterEqual(len(presets["tasks"]), 7)
        self.assertGreaterEqual(len(presets["models"]), 14)
        for required_key in (
            "qwen_image_edit",
            "krea2",
            "krea2_edit",
            "flux",
            "zit",
            "sdxl_pony_anime",
            "wan_video",
            "ltx_video",
            "minimax_h3",
            "minimax_h3_ref",
            "minimax_h3_image",
            "moss_image",
            "ernie_ideogram",
            "ideogram4_json",
            "custom_model",
        ):
            self.assertIn(required_key, presets["models"])
            self.assertTrue(presets["models"][required_key].get("label"))
            self.assertTrue(presets["models"][required_key].get("rules"))

        _u, sys_ideogram, sum_ideogram = prompt_architect.build_structured_prompts(
            prompt_or_template="Poster reading SUMMER SALE",
            task_intent="t2i_expand",
            target_model="ideogram4_json",
            output_format="positive_negative_split",
            policy="english_standard",
            presets=presets,
        )
        self.assertIn("POSITIVE-ONLY", sys_ideogram)
        self.assertIn("compositional_deconstruction", sys_ideogram)
        self.assertIn("supports_negative=false", sum_ideogram)

        _u2, sys_krea_edit, _s2 = prompt_architect.build_structured_prompts(
            prompt_or_template="Put jacket from image 2 on person in image 1",
            task_intent="image_edit_multiref",
            target_model="krea2_edit",
            output_format="clean_prompt_only",
            policy="english_direct_literal",
            presets=presets,
        )
        self.assertIn("transfer the outfit", sys_krea_edit)

    @unittest.skipUnless(_HAS_HF_INFERENCE, "requires torch / hf_inference")
    def test_hf_vl_inference_supports_arbitrary_size_image_batch_list(self):
        assert hf_inference is not None
        vl = hf_inference.HFVLInference()
        img_a = _FakeTensor(np.zeros((8, 10, 4), dtype=np.float32))
        img_b = _FakeTensor(np.ones((2, 16, 12, 3), dtype=np.float32))
        pils = vl._tensor_to_pils([img_a, img_b])
        self.assertEqual(len(pils), 3)
        self.assertEqual([im.size for im in pils], [(10, 8), (12, 16), (12, 16)])
        self.assertTrue(all(im.mode == "RGB" for im in pils))

    def test_list_and_resolve_unified_prompt_presets(self):
        presets = prompt_architect.load_prompt_presets()
        preset_opts, fmt_opts = prompt_architect.list_prompt_preset_options(presets)
        self.assertEqual(preset_opts[0], prompt_architect.MANUAL_PRESET_LABEL)
        self.assertIn("Qwen Image 2.1 / Edit / 2512", preset_opts)
        self.assertTrue(any(opt.startswith("Task:") and "Reverse Caption" in opt for opt in preset_opts))
        self.assertTrue(any(opt.startswith("Task:") and "Web-Grounded" in opt for opt in preset_opts))
        self.assertTrue(any(opt.startswith("Task:") and "General" in opt for opt in preset_opts))
        self.assertGreaterEqual(len(fmt_opts), 4)

        # Manual mode keeps user system_prompt verbatim and wraps web_context
        u_man, s_man, spec_man = prompt_architect.resolve_prompt_for_execution(
            prompt="Draft a JSON schema.",
            system_prompt="You speak only in terse bullet points.",
            prompt_preset=prompt_architect.MANUAL_PRESET_LABEL,
            web_context="Spec v2 reference body.",
            presets=presets,
        )
        self.assertEqual(s_man, "You speak only in terse bullet points.")
        self.assertTrue(u_man.startswith("<reference_docs>\nSpec v2 reference body.\n</reference_docs>"))
        self.assertIn("Preset: Manual", spec_man)

        # Model preset strips generic placeholder system_prompt and auto-selects image edit task when images exist
        u_qwen, s_qwen, spec_qwen = prompt_architect.resolve_prompt_for_execution(
            prompt="Change jacket in image 1 to velvet burgundy.",
            system_prompt="You are an expert AI assistant.",
            prompt_preset="Qwen Image 2.1 / Edit / 2512",
            output_format=fmt_opts[0],
            has_images=True,
            presets=presets,
        )
        self.assertIn("Change jacket in image 1 to velvet burgundy.", u_qwen)
        self.assertIn("Slot 1 = <image1>", u_qwen)
        self.assertIn("Ref Grounding: target_sees_refs (edit_delta)", spec_qwen)
        self.assertNotIn("Custom Rules (High Priority):", s_qwen)
        self.assertNotIn("You are an expert AI assistant.", s_qwen)
        self.assertIn("Image Edit", spec_qwen)
        self.assertIn("Qwen Image 2.1", spec_qwen)

        # Model preset keeps genuinely custom typed system_prompt as high-priority rules
        _u_custom, s_custom, _spec_custom = prompt_architect.resolve_prompt_for_execution(
            prompt="Neon ramen alley.",
            system_prompt="Always mention 35mm anamorphic lens flare.",
            prompt_preset="Flux.1 Dev / Flux 2 Klein / Kontext",
            has_images=False,
            presets=presets,
        )
        self.assertIn("Custom Rules (High Priority):\nAlways mention 35mm anamorphic lens flare.", s_custom)

        # Standalone tasks (Reverse Caption, Web-Grounded Spec, General Assistant)
        rev_label = next(opt for opt in preset_opts if "Reverse Caption" in opt)
        _u_rev, s_rev, spec_rev = prompt_architect.resolve_prompt_for_execution(
            prompt="Describe this reference photo accurately.",
            prompt_preset=rev_label,
            has_images=True,
            presets=presets,
        )
        self.assertIn("Task: Reverse Caption", spec_rev)
        self.assertNotIn("Missing docs notice", spec_rev)
        self.assertTrue(bool(s_rev))

        gen_label = next(opt for opt in preset_opts if "General" in opt)
        _u_gen, s_gen, spec_gen = prompt_architect.resolve_prompt_for_execution(
            prompt="Giải thích ngắn gọn cách hoạt động của CFG.",
            prompt_preset=gen_label,
            web_context="Official ComfyUI CFG guide.",
            presets=presets,
        )
        self.assertIn("Task: General", spec_gen)
        self.assertIn("Match User Prompt Language", spec_gen)
        self.assertIn("Custom Rules > <reference_docs>", s_gen)
        self.assertTrue(bool(s_gen))

        # Selective-patch arbitration on known TOML model + KV-cache invariance across web_context changes
        _u_m1, s_m1, _ = prompt_architect.resolve_prompt_for_execution(
            prompt="Shot of racer.",
            prompt_preset="MiniMax H3 Base (T2VA / I2VA / FL2VA / L2VA)",
            output_format=fmt_opts[0],
            web_context="",
            presets=presets,
        )
        _u_m2, s_m2, _ = prompt_architect.resolve_prompt_for_execution(
            prompt="Shot of racer.",
            prompt_preset="MiniMax H3 Base (T2VA / I2VA / FL2VA / L2VA)",
            output_format=fmt_opts[0],
            web_context="LoRA trigger: <new_lora_v2>; also blog says add masterpiece, 8k",
            presets=presets,
        )
        self.assertEqual(s_m1, s_m2)
        self.assertIn("Custom Rules > Target Model Rules (architectural backbone)", s_m1)
        self.assertIn("Selective <reference_docs> Patch", s_m1)
        self.assertIn("Arbitrate silently inside thinking", s_m1)

    def test_ref_image_grounding_v3_modes_tokens_and_kv_prefix(self) -> None:
        presets = prompt_architect.load_prompt_presets()
        opt_inputs = prompt_architect.get_prompt_preset_optional_inputs(presets)
        self.assertIn("ref_image_mode", opt_inputs)
        self.assertEqual(list(opt_inputs.keys())[-1], "ref_image_mode")

        # 1. MiniMax H3 Ref2VA: uses video_single_shot (not video_storyboard), <Picture N>, no phantom AV
        u_h3, s_h3, spec_h3 = prompt_architect.resolve_prompt_for_execution(
            prompt="Woman from picture 1 wearing dress from picture 2 on beach.",
            prompt_preset="minimax_h3_ref",
            has_images=True,
            image_count=2,
            presets=presets,
        )
        self.assertIn("Slot 1 = <Picture 1>, Slot 2 = <Picture 2>", u_h3)
        self.assertIn("No <Video N> or <Audio N> attached", u_h3)
        self.assertIn("Video Single-Shot", spec_h3)
        self.assertNotIn("Multi-Keyframe Storyboard", spec_h3)
        self.assertIn("Ref Grounding: target_sees_refs (anchor_subject)", spec_h3)
        self.assertTrue(
            s_h3.endswith(
                "`<Subject 1>: The person from <Picture 1> (identity only), hair changed to silver, wearing the jacket from <Picture 2>.`"
            )
        )

        # 2. Krea 2 Edit: ordinal phrases ONLY, zero <Picture N> / <imageN> leakage
        u_k2e, s_k2e, spec_k2e = prompt_architect.resolve_prompt_for_execution(
            prompt="Dress her in this outfit in Paris.",
            prompt_preset="krea2_edit",
            has_images=True,
            image_count=2,
            presets=presets,
        )
        self.assertIn("NEVER <Picture N> or <imageN>", u_k2e)
        self.assertNotIn("Slot 1 = <Picture 1>", u_k2e)
        self.assertIn("Ref Grounding: target_sees_refs (edit_delta_ordinal)", spec_k2e)
        self.assertIn("the first image", s_k2e)

        # 3. Blind T2I safety: Krea 2 T2I with attached inspiration image defaults to vlm_inspiration_only (t2i_expand)
        u_t2i, s_t2i, spec_t2i = prompt_architect.resolve_prompt_for_execution(
            prompt="Japanese woman by autumn lake inspired by this dress.",
            prompt_preset="krea2",
            has_images=True,
            image_count=1,
            presets=presets,
        )
        self.assertIn("T2I Prompt Architect", spec_t2i)
        self.assertIn("Ref Grounding: vlm_inspiration_only", spec_t2i)
        self.assertIn("VLM-Only Inspiration", u_t2i)
        self.assertIn("Target Model Cannot See Images", s_t2i)

        # 4. Explicit override: forcing target_sees_refs on Flux Kontext enables ordinal pointer mode
        u_fx, _s_fx, spec_fx = prompt_architect.resolve_prompt_for_execution(
            prompt="Change jacket color to crimson.",
            prompt_preset="flux",
            has_images=True,
            image_count=1,
            ref_image_mode=prompt_architect.REF_MODE_TARGET_REFS,
            presets=presets,
        )
        self.assertIn("Image Edit", spec_fx)
        self.assertIn("Ref Grounding: target_sees_refs (edit_delta_ordinal)", spec_fx)
        self.assertIn("first image = primary subject", u_fx)

        # 5. Legacy opt-out (off) preserves verbatim user prompt and base system prompt
        u_off, s_off, spec_off = prompt_architect.resolve_prompt_for_execution(
            prompt="Change cape to red.",
            prompt_preset="minimax_h3_image",
            has_images=True,
            image_count=1,
            ref_image_mode=prompt_architect.REF_MODE_OFF,
            presets=presets,
        )
        self.assertEqual(u_off, "Change cape to red.")
        self.assertIn("Ref Grounding: off (none)", spec_off)
        self.assertNotIn("Reference Pointer Policy", s_off)

        # 6. KV-cache prefix stability: ref grounding block is strictly appended at the END of system_prompt
        _u0, s0, _ = prompt_architect.resolve_prompt_for_execution(
            prompt="Change cape to red.",
            prompt_preset="minimax_h3_image",
            has_images=True,
            image_count=1,
            ref_image_mode=prompt_architect.REF_MODE_OFF,
            presets=presets,
        )
        _u1, s1, _ = prompt_architect.resolve_prompt_for_execution(
            prompt="Change cape to red.",
            prompt_preset="minimax_h3_image",
            has_images=True,
            image_count=1,
            ref_image_mode=prompt_architect.REF_MODE_TARGET_REFS,
            presets=presets,
        )
        self.assertTrue(s1.startswith(s0))

        # 7. Reverse Caption bypasses pointer policy even when images are attached
        _ur, sr, spec_r = prompt_architect.resolve_prompt_for_execution(
            prompt="Describe this photo.",
            prompt_preset="reverse_caption",
            has_images=True,
            image_count=1,
            presets=presets,
        )
        self.assertNotIn("Reference Pointer Policy", sr)
        self.assertIn("Reverse Caption", spec_r)

        # 8. Independent Audio/Video ref detection on minimax_h3_ref prevents cross-modality phantom labels
        u_mv, _s_mv, _ = prompt_architect.resolve_prompt_for_execution(
            prompt="Woman from <Picture 1> singing lip-sync to <Audio 1> on a neon stage.",
            prompt_preset="minimax_h3_ref",
            has_images=True,
            image_count=1,
            presets=presets,
        )
        self.assertIn("Preserve <Audio N> referenced by the user; no video ref is attached", u_mv)

        u_vr, _s_vr, _ = prompt_architect.resolve_prompt_for_execution(
            prompt="Woman from <Picture 1> dancing with camera rhythm from <Video 1>.",
            prompt_preset="minimax_h3_ref",
            has_images=True,
            image_count=1,
            presets=presets,
        )
        self.assertIn("Preserve <Video N> referenced by the user; no audio ref is attached", u_vr)

        # 9. FL2VA 2-frame manifest on minimax_h3 Base
        u_fl, s_fl, _ = prompt_architect.resolve_prompt_for_execution(
            prompt="Smooth camera push-in transitioning from start frame to end frame.",
            prompt_preset="minimax_h3",
            has_images=True,
            image_count=2,
            presets=presets,
        )
        self.assertIn("Slot 1 = <Picture 1> (start frame), Slot 2 = <Picture 2> (end frame)", u_fl)
        self.assertIn("FL2VA alignment header", s_fl)

        # 10. BFS Head Swap & Body Swap rules present on krea2_edit
        self.assertIn("head_swap:", s_k2e)
        self.assertIn("body_swap:", s_k2e)

        # 11. reasoning_effort='auto' maps to 'low' (<=2048) / 'medium' (>2048) so xhigh server defaults never starve output
        runner = profile_runner.ComfyLLMProfileRunner()
        p_small = runner._build_payload(
            model_id="m",
            prompt="hi",
            system_prompt="sys",
            image_urls=[],
            max_tokens=2048,
            reasoning_effort="auto",
            reasoning_budget=819,
            override_sampling=False,
            temperature=0.7,
            top_p=0.95,
            top_k=20,
            min_p=0.05,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            repeat_key="repetition_penalty",
            seed=42,
            stop_string="",
        )
        p_large = runner._build_payload(
            model_id="m",
            prompt="hi",
            system_prompt="sys",
            image_urls=[],
            max_tokens=4096,
            reasoning_effort="auto",
            reasoning_budget=1638,
            override_sampling=False,
            temperature=0.7,
            top_p=0.95,
            top_k=20,
            min_p=0.05,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            repeat_key="repetition_penalty",
            seed=42,
            stop_string="",
        )
        self.assertEqual(p_small["reasoning_effort"], "low")
        self.assertEqual(p_large["reasoning_effort"], "medium")

        # 12. Multi-view character sheet / collage guidance present across anchor_subject, edit_delta, and ordinal modes
        _, s_h3_img, _ = prompt_architect.resolve_prompt_for_execution(
            prompt="Place the woman from <Picture 1> at a Parisian cafe.",
            prompt_preset="minimax_h3_image",
            has_images=True,
            image_count=1,
            presets=presets,
        )
        self.assertIn("single continuous uncut live-action frame", _s_mv)
        self.assertIn("NEVER write negative ban lists", _s_mv)
        self.assertIn("mutually exclusive contacts at the same instant", _s_mv)
        self.assertIn("NEVER duplicate `<Picture N>: fully_preserved`", _s_mv)
        self.assertIn("NEVER mark a sheet `<Picture N>` as `fully_preserved`", _s_mv)
        self.assertIn("ignoring the grid borders and studio backdrop", s_h3_img)
        self.assertIn("without grid borders or studio backdrop", s_k2e)

        # 13. Text-only multi-ref mode (image_count=0) preserves slot pointers & avoids hallucinating unseen traits
        u_txt9, s_txt9, spec_txt9 = prompt_architect.resolve_prompt_for_execution(
            prompt="<Picture 1..3> = woman 1, <Picture 4..6> = woman 2, <Picture 7..9> = man 1 talking at a Saigon cafe.",
            prompt_preset="minimax_h3_ref",
            has_images=False,
            image_count=0,
            presets=presets,
        )
        self.assertIn("Ref Grounding: target_sees_refs (text_only_anchor_subject)", spec_txt9)
        self.assertIn("<Picture 1>, <Picture 2>, <Picture 3>", u_txt9)
        self.assertIn("<Picture 7>, <Picture 8>, <Picture 9>", u_txt9)
        self.assertIn("Text-Only Ref Mode (LLM Sees No Pixels", s_txt9)
        self.assertIn("NEVER invent, guess, or fabricate unseen physical traits", s_txt9)

        # 14. Text-only minimax_h3_image & qwen_image_edit auto-select image_edit_multiref when slots are declared
        u_txt_img, s_txt_img, spec_txt_img = prompt_architect.resolve_prompt_for_execution(
            prompt="Place the woman from ảnh 1 wearing the ao dai from ảnh 2 on a sunlit Saigon street.",
            prompt_preset="minimax_h3_image",
            has_images=False,
            image_count=0,
            presets=presets,
        )
        self.assertIn("Image Edit", spec_txt_img)
        self.assertIn("Ref Grounding: target_sees_refs (text_only_edit_delta)", spec_txt_img)
        self.assertIn("<Picture 1>, <Picture 2>", u_txt_img)
        self.assertIn("Text-Only Ref Mode", s_txt_img)

        u_txt_qwen, _s_txt_qwen, spec_txt_qwen = prompt_architect.resolve_prompt_for_execution(
            prompt="Put the woman from <image1> into the cafe from <image2>.",
            prompt_preset="qwen_image_edit",
            has_images=False,
            image_count=0,
            presets=presets,
        )
        self.assertIn("Image Edit", spec_txt_qwen)
        self.assertIn("<image1>, <image2>", u_txt_qwen)

        # 15. Text-only krea2_edit ordinal phrases & zero false positives on pure T2I prompts
        u_txt_k2, _s_txt_k2, spec_txt_k2 = prompt_architect.resolve_prompt_for_execution(
            prompt="Place the woman from the first image wearing the coat from the second image.",
            prompt_preset="krea2_edit",
            has_images=False,
            image_count=0,
            presets=presets,
        )
        self.assertIn("Ref Grounding: target_sees_refs (text_only_edit_delta_ordinal)", spec_txt_k2)
        self.assertIn("2 referenced image(s)", u_txt_k2)

        _u_pure, s_pure, spec_pure = prompt_architect.resolve_prompt_for_execution(
            prompt="A golden retriever puppy sleeping by a sunlit window.",
            prompt_preset="minimax_h3_image",
            has_images=False,
            image_count=0,
            presets=presets,
        )
        self.assertIn("T2I Prompt Architect", spec_pure)
        self.assertIn("Ref Grounding: off (none)", spec_pure)
        self.assertNotIn("Text-Only Ref Mode", s_pure)

        # 16. ComfyLLMImageBatch supports up to 9 optional slots cleanly skipping None gaps
        import node_utils

        batch_node = node_utils.ComfyLLMImageBatch()
        (packed,) = batch_node.combine_images(
            image_1="img1",
            image_3="img3",
            image_6="img6",
            image_9="img9",
        )
        self.assertEqual(packed, ["img1", "img3", "img6", "img9"])

        # 17. Anti-over-describing & anti-aging restraint enforced across H3 Image, Qwen 2.1, and Krea 2 Edit
        for model_key, sample_p in (
            ("minimax_h3_image", "Put the woman from <Picture 1> and <Picture 2> in a cafe."),
            ("qwen_image_edit", "Put the woman from <image1> and <image2> in a cafe."),
            ("krea2_edit", "Dress the woman from the first image in the outfit from the second image."),
        ):
            _, sys_v, _ = prompt_architect.resolve_prompt_for_execution(
                prompt=sample_p,
                prompt_preset=model_key,
                has_images=True,
                image_count=2,
                presets=presets,
            )
            self.assertIn("Kodak Portra", sys_v)
            self.assertIn("visible skin pores", sys_v)
            self.assertIn("side-profile", sys_v)

    def test_terminate_process_tree_waits_for_stray_listener_and_escalates_sigkill(self):
        kill_calls: list[tuple[int, bool]] = []
        listener_seq = iter([4242, 4242, 4242, 4242, 4242, None])
        bind_seq = iter([False, True])
        clock = [0.0]

        def fake_kill(pid: int, *, force: bool = False) -> None:
            kill_calls.append((pid, force))

        def fake_sleep(_dt: float) -> None:
            clock[0] += 0.2

        with (
            patch.object(profile_runner, "_listener_pid", side_effect=lambda _p: next(listener_seq, None)),
            patch.object(profile_runner, "_kill_pid", side_effect=fake_kill),
            patch.object(profile_runner, "_is_port_bindable", side_effect=lambda _h, _p: next(bind_seq, True)),
            patch.object(profile_runner.time, "sleep", side_effect=fake_sleep),
            patch.object(profile_runner.time, "monotonic", side_effect=lambda: clock[0]),
        ):
            profile_runner.terminate_process_tree(None, 8080, host="127.0.0.1", wait_timeout_s=1.0)

        self.assertEqual(kill_calls[0], (4242, False))
        self.assertIn((4242, True), kill_calls)

    def test_vlm_only_pose_image_grounding_and_input_schema(self):
        opt = profile_runner.ComfyLLMProfileRunner.INPUT_TYPES()["optional"]
        self.assertIn("vlm_only_image", opt)
        self.assertEqual(opt["vlm_only_image"][0], "IMAGE")

        presets = prompt_architect.load_prompt_presets()

        # 1. I2VA (1 target frame + 1 VLM-only pose ref): MUST stay I2VA (<Picture 1>), NOT flip to FL2VA!
        user_p, sys_p, info = prompt_architect.resolve_prompt_for_execution(
            prompt="Have her mimic the pose and turn toward the camera.",
            prompt_preset="minimax_h3",
            has_images=True,
            image_count=1,
            vlm_only_image_count=1,
            presets=presets,
        )
        self.assertIn("Slot 1 = <Picture 1>", user_p)
        self.assertNotIn("Slot 2 = <Picture 2>", user_p)
        self.assertNotIn("FL2VA alignment header", sys_p)
        self.assertIn("LAST 1 image(s) = VLM-Only Pose/Script Ref", user_p)
        self.assertIn("VLM-Only Reference / Pose Image(s)", sys_p)
        self.assertIn("VLM-Only Refs: 1 image(s)", info)

        # 2. Ref2VA (2 target refs + 1 VLM-only pose ref)
        user_r, sys_r, _ = prompt_architect.resolve_prompt_for_execution(
            prompt="She performs the dance pose.",
            prompt_preset="minimax_h3_ref",
            has_images=True,
            image_count=2,
            vlm_only_image_count=1,
            presets=presets,
        )
        self.assertIn("Slot 1 = <Picture 1>, Slot 2 = <Picture 2>", user_r)
        self.assertNotIn("<Picture 3>", user_r)
        self.assertIn("LAST 1 image(s) = VLM-Only Pose/Script Ref", user_r)
        self.assertIn("target-model slots", sys_r)

        # 3. 0 target images + 1 VLM-only pose ref (T2VA / Director mode)
        user_t, sys_t, info_t = prompt_architect.resolve_prompt_for_execution(
            prompt="A samurai draws a sword.",
            prompt_preset="minimax_h3",
            has_images=False,
            image_count=0,
            vlm_only_image_count=1,
            presets=presets,
        )
        self.assertIn("All 1 image(s) = VLM-Only Pose/Script Ref", user_t)
        self.assertNotIn("Attached Target Frames", user_t)
        self.assertIn("All 1 attached image(s) are strictly VLM-only", sys_t)
        self.assertIn("VLM-Only Refs: 1 image(s)", info_t)

        # 4. Manual preset still marks VLM-only image cleanly
        user_m, sys_m, info_m = prompt_architect.resolve_prompt_for_execution(
            prompt="Match this pose.",
            system_prompt="Custom instruction.",
            prompt_preset=prompt_architect.MANUAL_PRESET_LABEL,
            vlm_only_image_count=1,
            presets=presets,
        )
        self.assertIn("VLM-Only Pose/Script Ref", user_m)
        self.assertIn("Custom instruction.", sys_m)
        self.assertIn("VLM-Only Reference / Pose Image(s)", sys_m)
        self.assertIn("VLM-Only Refs: 1 image(s)", info_m)


if __name__ == "__main__":
    unittest.main()
