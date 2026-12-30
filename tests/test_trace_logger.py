from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import llm_common
import profile_runner
import trace_logger


def _make_jpeg_data_uri(width: int = 800, height: int = 600, color: tuple[int, int, int] = (200, 80, 40)) -> str:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class TestTraceLogger(unittest.TestCase):
    def test_disabled_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = {"debug_log": {"enabled": False, "dir": td}}
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("COMFY_LLM_DEBUG_LOG", None)
                os.environ.pop("COMFY_LLAMA_DEBUG_LOG", None)
                ref = trace_logger.record_inference_trace(
                    node_type="ComfyLLMProfileRunner",
                    host_cfg=cfg,
                    engine={"profile_id": "p1"},
                    config={"prompt_preset": "Manual"},
                    raw_prompt="hello",
                    raw_system_prompt="",
                    resolved_prompt="hello",
                    resolved_system_prompt="sys",
                    spec_info="Manual",
                    output_text="world",
                )
            self.assertIsNone(ref)
            self.assertEqual(list(Path(td).glob("*.jsonl")), [])

    def test_full_trace_dedup_thumbnails_redaction_and_kv_ratio(self) -> None:
        img_uri = _make_jpeg_data_uri(900, 600)
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "debug_log": {
                    "enabled": True,
                    "dir": td,
                    "include_thinking": True,
                    "dedup_system_prompts": True,
                    "save_ref_thumbnails": True,
                    "thumb_max_side": 256,
                }
            }
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("COMFY_LLM_DEBUG_LOG", None)
                os.environ.pop("COMFY_LLAMA_DEBUG_LOG", None)
                os.environ.pop("COMFY_LLAMA_DEBUG_THUMBS", None)
                ref = trace_logger.record_inference_trace(
                    node_type="ComfyLLMProfileRunner",
                    host_cfg=cfg,
                    engine={
                        "profile_id": "basalt-qwen4",
                        "endpoint": "http://127.0.0.1:8080/v1/chat/completions",
                        "auth_debug": "Bearer sk-proj-supersecret1234567890",
                    },
                    config={
                        "prompt_preset": "MiniMax H3 Image",
                        "ref_image_mode": "auto (Model Default)",
                        "max_tokens": 2048,
                    },
                    raw_prompt="change cape to red tvly-dev-abcdef1234567890",
                    raw_system_prompt="",
                    resolved_prompt="[Attached Target Refs: 1 image(s) -> Slot 1 = <Picture 1>]\nchange cape to red",
                    resolved_system_prompt="Target Model: MiniMax H3 Image\nLong static system prompt...",
                    spec_info="Preset: MiniMax H3 Image\nRef Grounding: target_sees_refs (edit_delta)",
                    output_text="Change the cape on the figure in <Picture 1> to bright red; keep the rest unchanged.",
                    thinking_text="Step 1: check slot 1.",
                    latency_s=1.234,
                    image_urls=[img_uri],
                    response_meta={
                        "usage": {
                            "prompt_tokens": 1000,
                            "completion_tokens": 45,
                            "cached_tokens": 750,
                            "reasoning_tokens": 12,
                        },
                        "finish_reason": "stop",
                    },
                )

            self.assertIsNotNone(ref)
            assert ref is not None
            jsonl_files = list(Path(td).glob("*.jsonl"))
            self.assertEqual(len(jsonl_files), 1)
            raw_line = jsonl_files[0].read_text(encoding="utf-8").strip()
            # Ensure huge base64 data URI is NEVER dumped into JSONL
            self.assertNotIn("data:image/jpeg;base64,", raw_line)
            # Ensure secrets are redacted
            self.assertNotIn("supersecret1234567890", raw_line)
            self.assertNotIn("tvly-dev-abcdef1234567890", raw_line)
            self.assertIn("[REDACTED]", raw_line)

            rec = json.loads(raw_line)
            self.assertEqual(rec["status"], "ok")
            self.assertEqual(rec["signals"], [])
            self.assertEqual(rec["outputs"]["kv_cache_hit_ratio"], 0.75)
            self.assertEqual(rec["inputs"]["image_count"], 1)
            img_meta = rec["inputs"]["images"][0]
            self.assertEqual(img_meta["width"], 900)
            self.assertEqual(img_meta["height"], 600)
            thumb_rel = img_meta.get("thumb")
            self.assertIsNotNone(thumb_rel)
            thumb_file = Path(td) / str(thumb_rel)
            self.assertTrue(thumb_file.exists())
            with Image.open(thumb_file) as thumb_im:
                self.assertLessEqual(max(thumb_im.size), 256)

            sp_rel = rec["compiled"]["system_prompt_file"]
            self.assertTrue((Path(td) / sp_rel).exists())

    def test_thumbnails_skipped_when_optional_flag_false(self) -> None:
        img_uri = _make_jpeg_data_uri(400, 400)
        with tempfile.TemporaryDirectory() as td:
            cfg = {"debug_log": {"enabled": True, "dir": td, "save_ref_thumbnails": False}}
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("COMFY_LLM_DEBUG_LOG", None)
                os.environ.pop("COMFY_LLAMA_DEBUG_LOG", None)
                os.environ.pop("COMFY_LLAMA_DEBUG_THUMBS", None)
                trace_logger.record_inference_trace(
                    node_type="ComfyLLMAPIClient",
                    host_cfg=cfg,
                    engine={"model_id": "test"},
                    config={"prompt_preset": "Manual"},
                    raw_prompt="hi",
                    raw_system_prompt="",
                    resolved_prompt="hi",
                    resolved_system_prompt="",
                    spec_info="",
                    output_text="ok",
                    image_urls=[img_uri],
                )
            rec = json.loads(next(Path(td).glob("*.jsonl")).read_text(encoding="utf-8").strip())
            self.assertNotIn("thumb", rec["inputs"]["images"][0])
            self.assertFalse((Path(td) / "thumbs").exists())

    def test_signal_detection_and_extract_response_meta(self) -> None:
        st, sigs = trace_logger.detect_trace_signals(
            output_text="[Model spent entire token budget on reasoning. Increase max_tokens or set reasoning_effort='low'/'none'.]",
            thinking_text="long thought",
            resolved_prompt="test",
            prompt_preset="MiniMax H3 Ref2VA",
            spec_info="",
        )
        self.assertEqual(st, "reasoning_exhausted")
        self.assertIn("reasoning_exhausted", sigs)

        st2, sigs2 = trace_logger.detect_trace_signals(
            output_text="Use <Picture 1> to edit the woman.",
            thinking_text="",
            resolved_prompt="No <Video N> or <Audio N> attached",
            prompt_preset="Krea 2 Image Edit",
            spec_info="Ref Grounding: target_sees_refs (edit_delta_ordinal)",
        )
        self.assertEqual(st2, "ok")
        self.assertIn("cross_model_token_leak", sigs2)

        st3, sigs3 = trace_logger.detect_trace_signals(
            output_text=(
                '{"prompts": ["subject_definitions:\\\\n<Subject 1>: A\\\\nsummary:\\\\n'
                "[reference generation] Two women\\\\nretention_analysis:\\\\n"
                '<Picture 1>: fully_preserved\\\\n<Subject 1>: fully_preserved\\\\ndetailed_description:\\\\nShot"]}'
            ),
            thinking_text="",
            resolved_prompt="No <Video N> or <Audio N> attached",
            prompt_preset="MiniMax H3 Ref2VA (Multi-Ref / Lip-Sync / Voice Clone / Edit)",
            spec_info="Ref Grounding: target_sees_refs (anchor_subject)",
        )
        self.assertEqual(st3, "ok")
        self.assertIn("double_escaped_newlines", sigs3)
        self.assertIn("duplicate_picture_retention", sigs3)

        # Valid compact 1-line JSON batch with single-escaped \n must NOT trigger double_escaped_newlines
        valid_json_batch = json.dumps(
            {
                "prompts": [
                    "subject_definitions:\n<Subject 1>: A\nsummary:\n[reference generation] B\n"
                    "retention_analysis:\n<Subject 1>: fully_preserved\ndetailed_description:\nShot"
                ]
            }
        )
        st4, sigs4 = trace_logger.detect_trace_signals(
            output_text=valid_json_batch,
            thinking_text="",
            resolved_prompt="No <Video N> or <Audio N> attached",
            prompt_preset="MiniMax H3 Ref2VA (Multi-Ref / Lip-Sync / Voice Clone / Edit)",
            spec_info="Ref Grounding: target_sees_refs (anchor_subject)",
        )
        self.assertEqual(st4, "ok")
        self.assertEqual(sigs4, [])

        # Truncated or placeholder batch item must trigger truncated_or_placeholder_item
        stub_batch = json.dumps(
            {
                "prompts": [
                    "subject_definitions:\n<Subject 1>: A\ndetailed_description_placeholder",
                    "subject_definitions:\n<Subject 1>: A\nsummary:\n[reference generation] B\n"
                    "retention_analysis:\n<Subject 1>: fully_preserved\ndetailed_description:\nShot",
                ]
            }
        )
        st5, sigs5 = trace_logger.detect_trace_signals(
            output_text=stub_batch,
            thinking_text="",
            resolved_prompt="No <Video N> or <Audio N> attached",
            prompt_preset="MiniMax H3 Ref2VA (Multi-Ref / Lip-Sync / Voice Clone / Edit)",
            spec_info="Ref Grounding: target_sees_refs (anchor_subject)",
        )
        self.assertEqual(st5, "ok")
        self.assertIn("truncated_or_placeholder_item", sigs5)

        meta = llm_common.extract_response_meta(
            {
                "model": "qwen4-35b",
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 80,
                    "prompt_tokens_details": {"cached_tokens": 400},
                    "completion_tokens_details": {"reasoning_tokens": 20},
                },
                "timings": {"cache_n": 400, "predicted_per_second": 64.5},
            }
        )
        self.assertEqual(meta["usage"]["cached_tokens"], 400)
        self.assertEqual(meta["usage"]["reasoning_tokens"], 20)
        self.assertEqual(meta["timings"]["predicted_per_second"], 64.5)
        self.assertEqual(meta["finish_reason"], "stop")

    def test_profile_runner_appends_trace_to_spec_info_and_cli_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof = profile_runner.RunnerProfile(
                id="ep-test",
                name="Endpoint Test",
                mode="openai_endpoint",
                vision=True,
                host="127.0.0.1",
                port=8080,
                base_url="http://127.0.0.1:8080/v1",
                model="test-model",
            )
            host_cfg = {"debug_log": {"enabled": True, "dir": td, "save_ref_thumbnails": False}}

            def fake_post(endpoint, payload, **kwargs):
                out_meta = kwargs.get("out_meta")
                if isinstance(out_meta, dict):
                    out_meta["usage"] = {"prompt_tokens": 200, "completion_tokens": 25, "cached_tokens": 150}
                return ("Clean tweaked output.", "brief plan")

            runner = profile_runner.ComfyLLMProfileRunner()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(profile_runner, "load_host_config", return_value=host_cfg),
                patch.object(profile_runner, "load_profiles_catalog", return_value=[prof]),
                patch.object(profile_runner, "detect_loaded_model_id", return_value="test-model"),
                patch.object(profile_runner, "post_chat_completion", side_effect=fake_post),
            ):
                os.environ.pop("COMFY_LLM_DEBUG_LOG", None)
                os.environ.pop("COMFY_LLAMA_DEBUG_LOG", None)
                text_out, think_out, spec_info = runner.run(
                    profile="Endpoint Test",
                    execution_mode="reuse_if_online",
                    prompt="make a cozy coffee shop photo",
                    system_prompt="",
                    max_tokens=512,
                    reasoning_effort="auto",
                    override_sampling=False,
                    temperature=0.7,
                    top_p=0.95,
                    top_k=20,
                    min_p=0.05,
                    presence_penalty=0.0,
                    repetition_penalty=1.0,
                    seed=42,
                )

            self.assertEqual(text_out, "Clean tweaked output.")
            self.assertEqual(think_out, "brief plan")
            self.assertIn("Trace: ", spec_info)
            run_id = spec_info.split("#")[-1].strip()

            # Test inspect_traces.py CLI (--stats, --tag, --export-replay)
            cli = REPO_ROOT / "scripts" / "inspect_traces.py"
            res_stats = subprocess.run(
                [sys.executable, str(cli), "--dir", td, "--stats"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("ep-test", res_stats.stdout)
            self.assertIn("75%", res_stats.stdout)

            subprocess.run(
                [sys.executable, str(cli), "--dir", td, "--tag", run_id, "good", "--note", "solid prompt"],
                capture_output=True,
                text=True,
                check=True,
            )
            replay_out = Path(td) / "replay.json"
            subprocess.run(
                [sys.executable, str(cli), "--dir", td, "--feedback", "good", "--export-replay", str(replay_out)],
                capture_output=True,
                text=True,
                check=True,
            )
            exported = json.loads(replay_out.read_text(encoding="utf-8"))
            self.assertEqual(len(exported), 1)
            self.assertEqual(exported[0]["run_id"], run_id)
            self.assertEqual(exported[0]["feedback"]["label"], "good")

    def test_config_clamping_env_overrides_and_bool_parser(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg_default = trace_logger.load_debug_log_config({})
            self.assertFalse(cfg_default.enabled)
            self.assertEqual(cfg_default.dir, "logs/prompt_traces")
            self.assertTrue(cfg_default.include_thinking)
            self.assertTrue(cfg_default.dedup_system_prompts)
            self.assertFalse(cfg_default.save_ref_thumbnails)
            self.assertEqual(cfg_default.thumb_max_side, 384)
            self.assertEqual(cfg_default.thumb_quality, 82)
            self.assertEqual(cfg_default.max_days, 30)
            self.assertEqual(cfg_default.max_file_mb, 50.0)

            cfg_clamped = trace_logger.load_debug_log_config(
                {
                    "debug_log": {
                        "enabled": True,
                        "include_thinking": False,
                        "dedup_system_prompts": False,
                        "thumb_max_side": 10,
                        "thumb_quality": 10,
                        "max_days": -5,
                        "max_file_mb": 0.1,
                    }
                }
            )
            self.assertTrue(cfg_clamped.enabled)
            self.assertFalse(cfg_clamped.include_thinking)
            self.assertFalse(cfg_clamped.dedup_system_prompts)
            self.assertEqual(cfg_clamped.thumb_max_side, 64)
            self.assertEqual(cfg_clamped.thumb_quality, 40)
            self.assertEqual(cfg_clamped.max_days, 0)
            self.assertEqual(cfg_clamped.max_file_mb, 1.0)

            cfg_hi = trace_logger.load_debug_log_config({"debug_log": {"thumb_max_side": 5000, "thumb_quality": 200}})
            self.assertEqual(cfg_hi.thumb_max_side, 1024)
            self.assertEqual(cfg_hi.thumb_quality, 95)

            # Non-dict debug_log section falls back cleanly
            cfg_bad_sec = trace_logger.load_debug_log_config({"debug_log": "invalid"})
            self.assertFalse(cfg_bad_sec.enabled)

        with patch.dict(
            os.environ,
            {
                "COMFY_LLM_DEBUG_LOG": "yes",
                "COMFY_LLM_DEBUG_LOG_DIR": "/tmp/custom_traces",
                "COMFY_LLM_DEBUG_THUMBS": "on",
            },
            clear=True,
        ):
            cfg_env = trace_logger.load_debug_log_config({"debug_log": {"enabled": False}})
            self.assertTrue(cfg_env.enabled)
            self.assertEqual(cfg_env.dir, "/tmp/custom_traces")
            self.assertTrue(cfg_env.save_ref_thumbnails)

        with patch.dict(os.environ, {"A": "off", "B": "maybe"}, clear=True):
            self.assertIs(trace_logger._parse_bool_env("A"), False)
            self.assertIsNone(trace_logger._parse_bool_env("B"))

    def test_prune_rollover_pil_images_system_prompt_and_signals(self) -> None:
        import datetime as _dt

        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            old_day = (_dt.date.today() - _dt.timedelta(days=10)).isoformat()
            today_str = _dt.date.today().isoformat()
            old_file = log_dir / f"{old_day}.jsonl"
            today_file = log_dir / f"{today_str}.jsonl"
            misc_file = log_dir / "not-a-date.jsonl"
            old_file.write_text("{}\n", encoding="utf-8")
            today_file.write_text("{}\n", encoding="utf-8")
            misc_file.write_text("{}\n", encoding="utf-8")

            # max_days=0 must not prune anything
            trace_logger._LAST_PRUNE_DAY.pop(str(log_dir), None)
            trace_logger._prune_old_traces(log_dir, 0, today_str)
            self.assertTrue(old_file.exists())

            # max_days=5 prunes old_file, keeps today & misc, and caches today_str
            trace_logger._prune_old_traces(log_dir, 5, today_str)
            self.assertFalse(old_file.exists())
            self.assertTrue(today_file.exists())
            self.assertTrue(misc_file.exists())
            # Recreating old_file on the same day is skipped due to _LAST_PRUNE_DAY cache
            old_file.write_text("{}\n", encoding="utf-8")
            trace_logger._prune_old_traces(log_dir, 5, today_str)
            self.assertTrue(old_file.exists())

            # Rollover when base file exceeds max_file_mb
            roll_day = "2026-01-02"
            base_f = log_dir / f"{roll_day}.jsonl"
            base_f.write_bytes(b"x" * (1024 * 1024 + 10))
            self.assertEqual(
                trace_logger._select_daily_jsonl_path(log_dir, roll_day, 1.0),
                log_dir / f"{roll_day}_part2.jsonl",
            )
            (log_dir / f"{roll_day}_part2.jsonl").write_bytes(b"x" * (1024 * 1024 + 10))
            self.assertEqual(
                trace_logger._select_daily_jsonl_path(log_dir, roll_day, 1.0),
                log_dir / f"{roll_day}_part3.jsonl",
            )

            # _store_system_prompt: empty, inline (dedup=False), dedup=True
            self.assertEqual(
                trace_logger._store_system_prompt("", log_dir, dedup=True),
                {"system_prompt_chars": 0, "system_prompt_sha256": ""},
            )
            sp_inline = trace_logger._store_system_prompt("hello sys", log_dir, dedup=False)
            self.assertEqual(sp_inline["system_prompt"], "hello sys")
            self.assertEqual(len(sp_inline["system_prompt_sha256"]), 16)

            # _extract_image_entries: PIL images + external URL fallback
            pil_img = Image.new("RGB", (600, 300), (10, 20, 30))
            pil_entries = trace_logger._extract_image_entries(
                image_urls=None,
                pil_images=[pil_img],
                save_thumbs=True,
                thumbs_dir=log_dir / "thumbs",
                max_side=128,
                quality=75,
            )
            self.assertEqual(len(pil_entries), 1)
            self.assertEqual(pil_entries[0]["slot"], 1)
            self.assertEqual(len(pil_entries[0]["sha256_12"]), 12)
            self.assertTrue((log_dir / pil_entries[0]["thumb"]).exists())

            url_entries = trace_logger._extract_image_entries(
                image_urls=["https://example.com/pic.jpg"],
                pil_images=None,
                save_thumbs=False,
                thumbs_dir=log_dir / "thumbs",
                max_side=128,
                quality=75,
            )
            self.assertEqual(url_entries[0]["source"], "external_or_non_b64")
            self.assertEqual(len(url_entries[0]["sha256_12"]), 12)

            # _parse_ref_mode_from_spec preserves colons in value
            self.assertEqual(
                trace_logger._parse_ref_mode_from_spec("Header: x\nRef Grounding: mode:sub:detail\n"),
                "mode:sub:detail",
            )
            self.assertEqual(trace_logger._parse_ref_mode_from_spec("no ref line"), "")

            # Signal detection edge cases
            self.assertEqual(
                trace_logger.detect_trace_signals(
                    output_text="   ", thinking_text="", resolved_prompt="", prompt_preset="", spec_info=""
                ),
                ("error", ["empty_output"]),
            )
            for prefix in ("Error: bad", "HTTP Error 500", "API Error: x", "Execution Error: y"):
                st_err, sig_err = trace_logger.detect_trace_signals(
                    output_text=prefix, thinking_text="", resolved_prompt="", prompt_preset="", spec_info=""
                )
                self.assertEqual((st_err, sig_err), ("error", ["runtime_error"]))

            _, sig_t2i = trace_logger.detect_trace_signals(
                output_text="A portrait of <Picture 1>",
                thinking_text="",
                resolved_prompt="",
                prompt_preset="",
                spec_info="Ref Grounding: vlm_inspiration_only",
            )
            self.assertIn("pointer_leak_in_t2i_mode", sig_t2i)

            _, sig_av = trace_logger.detect_trace_signals(
                output_text="Use <Video 1> and <Audio 1>\\nline2\\nline3",
                thinking_text="t" * 4500,
                resolved_prompt="No <Video N> or <Audio N> attached",
                prompt_preset="Qwen Image Edit",
                spec_info="",
            )
            self.assertIn("phantom_av_label", sig_av)
            self.assertIn("heavy_thinking_ratio", sig_av)
            self.assertIn("double_escaped_newlines", sig_av)

            _, sig_trunc_json = trace_logger.detect_trace_signals(
                output_text=json.dumps({"prompts": ["subject_definitions:\n<Subject 1>: A\nsummary:\nB"]}),
                thinking_text="",
                resolved_prompt="",
                prompt_preset="MiniMax H3 Ref2VA",
                spec_info="",
            )
            self.assertIn("truncated_or_placeholder_item", sig_trunc_json)

            # append_trace_to_spec_info
            self.assertEqual(trace_logger.append_trace_to_spec_info("abc", None), "abc")
            self.assertEqual(trace_logger.append_trace_to_spec_info("", "f.jsonl#123"), "Trace: f.jsonl#123")
            self.assertEqual(trace_logger.append_trace_to_spec_info("abc\n", "f.jsonl#123"), "abc\nTrace: f.jsonl#123")


if __name__ == "__main__":
    unittest.main()
