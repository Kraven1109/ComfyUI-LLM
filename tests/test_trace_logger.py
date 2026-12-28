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


if __name__ == "__main__":
    unittest.main()
