from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_PKG_DIR = Path(__file__).resolve().parent.parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from batch_prompts import (
    ComfyLLMBatchPromptSplitter,
    apply_batch_prompt_instruction,
    build_dispatched_item_prompt,
    parse_batch_prompts,
)
from profile_runner import ComfyLLMProfileRunner


class TestBatchPromptParsing(unittest.TestCase):
    def test_parses_strict_json_object(self) -> None:
        raw = json.dumps({"prompts": ["Shot one sunlight", "Shot two rain", "Shot three neon"]})
        self.assertEqual(
            parse_batch_prompts(raw),
            ["Shot one sunlight", "Shot two rain", "Shot three neon"],
        )

    def test_repairs_double_escaped_newlines_in_json_batch(self) -> None:
        # Simulate LLM writing \\n inside JSON string -> json.loads produces literal \n characters
        double_escaped = (
            '{"prompts": ["subject_definitions:\\\\n<Subject 1>: A\\\\nsummary:\\\\n[reference generation] B"]}'
        )
        self.assertEqual(
            parse_batch_prompts(double_escaped),
            ["subject_definitions:\n<Subject 1>: A\nsummary:\n[reference generation] B"],
        )
        # Real multiline strings that happen to mention literal \n twice stay untouched (and vs or)
        already_multiline = json.dumps({"prompts": ["Line 1\nLine 2 with \\n and \\n literal"]})
        self.assertEqual(parse_batch_prompts(already_multiline), ["Line 1\nLine 2 with \\n and \\n literal"])
        # Exact boundary: 2 literal \n repairs (including \r\n and \t), 1 literal \n stays untouched
        exact_two = '{"prompts": ["A\\\\nB\\\\nC\\\\tD"]}'
        self.assertEqual(parse_batch_prompts(exact_two), ["A\nB\nC\tD"])
        only_one = '{"prompts": ["A\\\\nB"]}'
        self.assertEqual(parse_batch_prompts(only_one), ["A\\nB"])

    def test_parses_fenced_json_after_think_block(self) -> None:
        raw = (
            "<think>Let me brainstorm 3 distinct angles...</think>\n"
            "Here are your prompts:\n"
            "```json\n"
            '{"prompts": [{"prompt": "A"}, {"prompt": "B"}, {"prompt": "C"}]}\n'
            "```\n"
        )
        self.assertEqual(parse_batch_prompts(raw), ["A", "B", "C"])

    def test_parses_top_level_json_array_with_prose(self) -> None:
        raw = 'Sure! ["First scene", "Second scene"] Hope that helps.'
        self.assertEqual(parse_batch_prompts(raw), ["First scene", "Second scene"])

    def test_parses_explicit_delimiters(self) -> None:
        raw = "===PROMPT 1===\nPortrait in golden hour.\n===PROMPT 2===\nPortrait in blue hour.\n"
        self.assertEqual(
            parse_batch_prompts(raw),
            ["Portrait in golden hour.", "Portrait in blue hour."],
        )

    def test_parses_numbered_blocks(self) -> None:
        raw = "Prompt 1: Cat on sofa\nPrompt 2: Dog on grass\nPrompt 3: Bird in sky"
        self.assertEqual(
            parse_batch_prompts(raw),
            ["Cat on sofa", "Dog on grass", "Bird in sky"],
        )

    def test_parses_exact_two_numbered_blocks_boundary(self) -> None:
        raw = "1. Morning light\n2. Evening shadow"
        self.assertEqual(parse_batch_prompts(raw), ["Morning light", "Evening shadow"])

    def test_inline_numbered_rules_inside_single_prompt_do_not_split(self) -> None:
        raw = "Edit <Picture 1> carefully:\n1. Keep her glasses and hairstyle.\n2. Change jacket to red linen."
        self.assertEqual(parse_batch_prompts(raw), [raw])

    def test_json_object_prefers_canonical_key_over_other_lists_and_dict_fields(self) -> None:
        raw = json.dumps(
            {
                "tags": ["noise"],
                "prompts": [
                    {"text": "  Alpha  "},
                    {"description": "Beta"},
                    {"content": "Gamma"},
                    {"positive_prompt": "Delta"},
                    {"prompt": "   "},
                ],
            }
        )
        self.assertEqual(parse_batch_prompts(raw), ["Alpha", "Beta", "Gamma", "Delta"])
        for key in ("scenes", "shots", "items", "variations", "results"):
            multi = json.dumps({"meta": ["ignore"], key: ["X", "Y"]})
            self.assertEqual(parse_batch_prompts(multi), ["X", "Y"])

    def test_single_prompt_and_empty_fallbacks(self) -> None:
        self.assertEqual(parse_batch_prompts("Just one normal prompt."), ["Just one normal prompt."])
        self.assertEqual(parse_batch_prompts(""), [""])
        self.assertEqual(parse_batch_prompts("   \n\t "), [""])
        self.assertEqual(parse_batch_prompts("<think>hidden only</think>"), [""])


class TestBatchInstructionAndSplitterNode(unittest.TestCase):
    def test_batch_count_1_is_noop(self) -> None:
        p, s = apply_batch_prompt_instruction("hello", "sys", batch_count=1)
        self.assertEqual((p, s), ("hello", "sys"))
        self.assertEqual(apply_batch_prompt_instruction("hello", "sys", batch_count=0), ("hello", "sys"))

    def test_batch_count_gt_1_injects_contract(self) -> None:
        p, s = apply_batch_prompt_instruction(
            "Make studio shots",
            "You are a director.",
            batch_count=4,
            batch_mode="sequential_storyboard",
        )
        self.assertIn("EXACTLY 4 sequential", s)
        self.assertIn('{"prompts":', s)
        self.assertIn("sequential_storyboard", p)

        p_div, s_div = apply_batch_prompt_instruction("Concept", "", batch_count=2)
        self.assertIn("EXACTLY 2 distinct", s_div)
        self.assertIn("diverse_variations", p_div)

    def test_splitter_all_mode_and_json_export(self) -> None:
        node = ComfyLLMBatchPromptSplitter()
        raw = json.dumps({"prompts": ["p0", "p1", "p2", "p3"]})
        with tempfile.TemporaryDirectory() as td:
            export_path = Path(td) / "out" / "batch.json"
            prompts, seeds, count, preview = node.split(
                batch_text=raw,
                mode="all (sequential list)",
                index=0,
                base_seed=100,
                seed_step=5,
                max_items=3,
                export_json_path=str(export_path),
            )
            self.assertEqual(prompts, ["p0", "p1", "p2"])
            self.assertEqual(seeds, [100, 105, 110])
            self.assertEqual(count, 3)
            self.assertIn("Batch Prompts (3 total):", preview)
            self.assertIn("### #1 | seed=100\np0", preview)
            self.assertIn("### #3 | seed=110\np2", preview)
            saved = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["count"], 3)
            self.assertEqual(saved["mode"], "all (sequential list)")
            self.assertEqual(saved["prompts"], ["p0", "p1", "p2"])
            self.assertEqual(saved["seeds"], [100, 105, 110])
            self.assertEqual(
                saved["items"],
                [
                    {"index": 0, "seed": 100, "prompt": "p0"},
                    {"index": 1, "seed": 105, "prompt": "p1"},
                    {"index": 2, "seed": 110, "prompt": "p2"},
                ],
            )

    def test_splitter_defaults_and_modulo_index_wrap(self) -> None:
        node = ComfyLLMBatchPromptSplitter()
        raw = json.dumps({"prompts": ["first", "second", "third"]})
        # Default mode is single (by index) starting at index=0 so video workflows never OOM RAM
        prompts, seeds, count, preview = node.split(batch_text=raw)
        self.assertEqual(prompts, ["first"])
        self.assertEqual(seeds, [42])
        self.assertEqual(count, 3)
        self.assertIn("ACTIVE: #1 (index=0, seed=42)", preview)
        self.assertIn("### #1 | seed=42 [ACTIVE]\nfirst", preview)

        # Incrementing index across Queue Batch Count=3 starting at offset 2 covers all 3 unique prompts
        seen = []
        for idx in (2, 3, 4):
            p, s, c, _ = node.split(
                batch_text=raw,
                mode="single (by index)",
                index=idx,
                base_seed=77,
                seed_step=10,
                export_json_path="   ",
            )
            self.assertEqual(c, 3)
            seen.append((p[0], s[0]))
        self.assertEqual(seen, [("third", 97), ("first", 77), ("second", 87)])

        # Verify control_after_generate is enabled on index for ComfyUI Queue Batch increment
        index_meta = ComfyLLMBatchPromptSplitter.INPUT_TYPES()["required"]["index"][1]
        self.assertTrue(index_meta.get("control_after_generate"))

    def test_build_dispatched_item_prompt_prunes_llm_and_randomizes_latent_seed(self) -> None:
        api_prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors"}},
            "100": {"class_type": "ComfyLLMImageBatch", "inputs": {}},
            "135": {"class_type": "Seed (rgthree)", "inputs": {"seed": 999}},  # LLM seed (must be pruned)
            "101": {
                "class_type": "ComfyLLMProfileRunner",
                "inputs": {"prompt": "idea", "seed": ["135", 0], "image": ["100", 0]},
            },
            "520": {"class_type": "ComfyLLMPreviewText", "inputs": {"text": ["101", 2]}},  # LLM spec preview (pruned)
            "102": {"class_type": "ComfySwitchNode", "inputs": {"on_true": ["101", 0], "on_false": "raw"}},
            "138": {
                "class_type": "ComfyLLMBatchPromptSplitter",
                "inputs": {
                    "batch_text": ["102", 0],
                    "mode": "auto_queue (1-by-1 save)",
                    "index": 0,
                    "base_seed": 42,
                    "seed_step": 1,
                    "max_items": 0,
                    "export_json_path": "/tmp/out.json",
                },
            },
            "103": {"class_type": "ComfyLLMPreviewText", "inputs": {"text": ["138", 3]}},  # Splitter preview (kept)
            "33": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},  # unlinked latent seed -> updated
            "34": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {"model": ["1", 0], "noise": ["33", 0], "prompt": ["138", 0]},
            },
            "43": {"class_type": "SaveVideo", "inputs": {"video": ["34", 0]}},
        }
        pruned = build_dispatched_item_prompt(api_prompt, "138", "Shot 2\n1. keep\n2. pan", 777888999)
        # LLM nodes and LLM-only side preview must be completely absent
        for removed_id in ("100", "101", "102", "135", "520"):
            self.assertNotIn(removed_id, pruned)
        # Downstream pipeline + dependencies must remain
        for kept_id in ("1", "33", "34", "43", "103", "138"):
            self.assertIn(kept_id, pruned)
        # Anti-recursion + verbatim prompt round-trip + seed update
        sp = pruned["138"]["inputs"]
        self.assertEqual(sp["mode"], "single (by index)")
        self.assertEqual(sp["index"], 0)
        self.assertEqual(sp["base_seed"], 777888999)
        self.assertEqual(sp["export_json_path"], "")
        self.assertEqual(parse_batch_prompts(sp["batch_text"]), ["Shot 2\n1. keep\n2. pan"])
        self.assertEqual(pruned["33"]["inputs"]["noise_seed"], 777888999)

    def test_auto_queue_dispatches_remaining_items_and_skips_single_prompt(self) -> None:
        node = ComfyLLMBatchPromptSplitter()
        api_prompt = {
            "101": {"class_type": "ComfyLLMProfileRunner", "inputs": {}},
            "138": {
                "class_type": "ComfyLLMBatchPromptSplitter",
                "inputs": {"batch_text": ["101", 0], "mode": "auto_queue (1-by-1 save)"},
            },
            "43": {"class_type": "SaveImage", "inputs": {"prompt": ["138", 0]}},
        }
        queued_calls: list[dict[str, object]] = []

        def fake_enqueue(sub_prompt: dict[str, object], **_kwargs: object) -> dict[str, str]:
            queued_calls.append(sub_prompt)
            return {"prompt_id": f"fake-{len(queued_calls)}"}

        raw_3 = json.dumps({"prompts": ["P1", "P2", "P3"]})
        with patch("batch_prompts.enqueue_comfy_prompt", side_effect=fake_enqueue):
            prompts, seeds, count, preview = node.split(
                batch_text=raw_3,
                mode="auto_queue (1-by-1 save)",
                base_seed=100,
                seed_step=1,
                prompt=api_prompt,
                unique_id="138",
            )
        self.assertEqual(prompts, ["P1"])
        self.assertEqual(seeds, [100])
        self.assertEqual(count, 3)
        self.assertIn("ACTIVE: #1 (index=0, seed=100)", preview)
        self.assertEqual(len(queued_calls), 2)
        for sub in queued_calls:
            self.assertNotIn("101", sub)
        self.assertEqual(parse_batch_prompts(queued_calls[0]["138"]["inputs"]["batch_text"]), ["P2"])  # type: ignore[index]
        self.assertEqual(parse_batch_prompts(queued_calls[1]["138"]["inputs"]["batch_text"]), ["P3"])  # type: ignore[index]
        # Distinct random seeds for dispatched items when seed_step > 0
        s2 = queued_calls[0]["138"]["inputs"]["base_seed"]  # type: ignore[index]
        s3 = queued_calls[1]["138"]["inputs"]["base_seed"]  # type: ignore[index]
        self.assertNotEqual(s2, s3)

        # Single prompt (batch_count=1) must dispatch 0 extra jobs
        queued_calls.clear()
        with patch("batch_prompts.enqueue_comfy_prompt", side_effect=fake_enqueue):
            p1, _, c1, _ = node.split(
                batch_text="Just one normal prompt",
                mode="auto_queue (1-by-1 save)",
                prompt=api_prompt,
                unique_id="138",
            )
        self.assertEqual((p1, c1, len(queued_calls)), (["Just one normal prompt"], 1, 0))

    def test_splitter_single_index_wraps_and_keeps_list_type(self) -> None:
        node = ComfyLLMBatchPromptSplitter()
        raw = json.dumps({"prompts": ["first", "second"]})
        prompts, seeds, count, preview = node.split(
            batch_text=raw,
            mode="single (by index)",
            index=99,
            base_seed=77,
            seed_step=10,
        )
        self.assertEqual(prompts, ["second"])
        self.assertEqual(seeds, [87])
        self.assertEqual(count, 2)
        self.assertIn("ACTIVE: #2 (index=1, seed=87)", preview)
        self.assertEqual(ComfyLLMBatchPromptSplitter.OUTPUT_IS_LIST, (True, True, False, False))

    def test_profile_runner_exposes_batch_optional_inputs_at_tail(self) -> None:
        opt_keys = list(ComfyLLMProfileRunner.INPUT_TYPES()["optional"].keys())
        self.assertEqual(opt_keys[-2:], ["batch_count", "batch_mode"])

    def test_normalize_batch_json_output_repairs_missing_closing_brace(self) -> None:
        from batch_prompts import normalize_batch_json_output

        truncated = '{"prompts": ["first prompt", "second prompt"]'
        repaired = normalize_batch_json_output(truncated)
        self.assertEqual(json.loads(repaired), {"prompts": ["first prompt", "second prompt"]})

        already_valid = '{"prompts": ["ok"]}'
        self.assertEqual(normalize_batch_json_output(already_valid), already_valid)

        plain_text = "Just a normal prompt without JSON"
        self.assertEqual(normalize_batch_json_output(plain_text), plain_text)
        self.assertEqual(normalize_batch_json_output(""), "")
        self.assertEqual(normalize_batch_json_output('["a", "b"]'), '["a", "b"]')
        self.assertEqual(normalize_batch_json_output('{"prompts": []'), '{"prompts": []')

    def test_boundaries_max_items_multihop_prune_ksampler_and_preview(self) -> None:
        from batch_prompts import format_numbered_preview

        node = ComfyLLMBatchPromptSplitter()
        raw = json.dumps({"prompts": ["p0", "p1", "p2"]})
        # max_items boundary: 0 keeps all, 1 keeps 1, 2 keeps 2
        p_all, _, c_all, _ = node.split(batch_text=raw, mode="all (sequential list)", max_items=0)
        p_one, _, c_one, _ = node.split(batch_text=raw, mode="all (sequential list)", max_items=1)
        self.assertEqual((p_all, c_all), (["p0", "p1", "p2"], 3))
        self.assertEqual((p_one, c_one), (["p0"], 1))

        # auto_queue boundary: len==2 with seed_step=0 reuses base_seed and dispatches exactly 1 job
        api_prompt = {
            "0": {"class_type": "BaseCheckpoint", "inputs": {}},  # 2-hop upstream of sampler (must be kept!)
            "1": {"class_type": "LoraLoader", "inputs": {"model": ["0", 0]}},
            "101": {"class_type": "ComfyLLMProfileRunner", "inputs": {}},
            "138": {
                "class_type": "ComfyLLMBatchPromptSplitter",
                "inputs": {"batch_text": ["101", 0], "mode": "auto_queue (1-by-1 save)"},
            },
            "20": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["138", 0], "seed": 5}},
            "21": {"class_type": "OtherNode", "inputs": {"src": ["20", 0], "seed": 123, "noise_seed": 456}},
        }
        queued: list[dict[str, object]] = []
        with patch(
            "batch_prompts.enqueue_comfy_prompt",
            side_effect=lambda sp, **_kw: (queued.append(sp), {"prompt_id": "ok"})[1],
        ):
            _, seeds_out, cnt_out, _ = node.split(
                batch_text=json.dumps({"prompts": ["A", "B"]}),
                mode="auto_queue (1-by-1 save)",
                base_seed=77,
                seed_step=0,
                prompt=api_prompt,
                unique_id="138",
            )
        self.assertEqual((seeds_out, cnt_out, len(queued)), ([77], 2, 1))
        dispatched = queued[0]
        self.assertIn("0", dispatched)
        self.assertIn("1", dispatched)
        self.assertNotIn("101", dispatched)
        self.assertEqual(dispatched["20"]["inputs"]["seed"], 77)  # type: ignore[index]
        # Unrelated node must NOT have its seed or noise_seed overwritten
        self.assertEqual(dispatched["21"]["inputs"]["seed"], 123)  # type: ignore[index]
        self.assertEqual(dispatched["21"]["inputs"]["noise_seed"], 456)  # type: ignore[index]

        # Missing splitter ID raises KeyError
        with self.assertRaises(KeyError):
            build_dispatched_item_prompt(api_prompt, "999", "A", 1)

        # format_numbered_preview boundaries: out-of-range active_index and shorter seeds list
        prev_oob = format_numbered_preview(["A", "B"], [10], active_index=2)
        self.assertNotIn("ACTIVE:", prev_oob)
        self.assertIn("### #1 | seed=10\nA", prev_oob)
        self.assertIn("### #2\nB", prev_oob)
        prev_no_seed = format_numbered_preview(["A", "B"], [10], active_index=1)
        self.assertIn("ACTIVE: #2 (index=1)", prev_no_seed)
        self.assertNotIn("seed=", prev_no_seed.splitlines()[0])

    def test_active_prompt_preview_partial_execution_skips_auto_queue(self) -> None:
        """Clicking Run on Active Prompt Preview (slot 3) must NEVER auto-queue video gen #2..#N."""
        from types import SimpleNamespace

        node = ComfyLLMBatchPromptSplitter()
        full_video_prompt = {
            "101": {"class_type": "ComfyLLMProfileRunner", "inputs": {}},
            "138": {
                "class_type": "ComfyLLMBatchPromptSplitter",
                "inputs": {"batch_text": ["101", 0], "mode": "auto_queue (1-by-1 save)"},
            },
            "103": {"class_type": "ComfyLLMPreviewText", "inputs": {"text": ["138", 3]}},
            "20": {"class_type": "CLIPTextEncode", "inputs": {"text": ["138", 0]}},
            "33": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
            "43": {"class_type": "SaveVideo", "inputs": {"cond": ["20", 0], "noise": ["33", 0]}},
        }
        fake_pq = SimpleNamespace(
            get_current_queue=lambda: (
                [(1, "pid-preview", full_video_prompt, {"client_id": "tab-1"}, ["103"])],
                [],
            )
        )
        fake_server = SimpleNamespace(
            PromptServer=SimpleNamespace(instance=SimpleNamespace(port=8188, client_id="tab-1", prompt_queue=fake_pq))
        )
        fake_exec = SimpleNamespace(current_prompt_id=SimpleNamespace(get=lambda _d=None: "pid-preview"))

        queued: list[dict[str, object]] = []
        raw_3 = json.dumps({"prompts": ["Shot 1", "Shot 2", "Shot 3"]})
        with (
            patch.dict(sys.modules, {"server": fake_server, "execution": fake_exec}),
            patch("batch_prompts.enqueue_comfy_prompt", side_effect=lambda sp, **_kw: queued.append(sp) or {}),
        ):
            prompts, seeds, count, preview = node.split(
                batch_text=raw_3,
                mode="auto_queue (1-by-1 save)",
                base_seed=42,
                prompt=full_video_prompt,
                unique_id="138",
            )
        self.assertEqual((prompts, seeds, count), (["Shot 1"], [42], 3))
        self.assertIn("Shot 2", preview)
        self.assertIn("Shot 3", preview)
        self.assertEqual(queued, [])

        # rgthree-style frontend-pruned graph (only PreviewText on slot 3, no PromptServer) also skips auto-queue
        pruned_preview_only = {
            "101": {"class_type": "ComfyLLMProfileRunner", "inputs": {}},
            "138": {
                "class_type": "ComfyLLMBatchPromptSplitter",
                "inputs": {"batch_text": ["101", 0], "mode": "auto_queue (1-by-1 save)"},
            },
            "103": {"class_type": "ComfyLLMPreviewText", "inputs": {"text": ["138", 3]}},
        }
        with patch("batch_prompts.enqueue_comfy_prompt", side_effect=lambda sp, **_kw: queued.append(sp) or {}):
            node.split(
                batch_text=raw_3,
                mode="auto_queue (1-by-1 save)",
                prompt=pruned_preview_only,
                unique_id="138",
            )
        self.assertEqual(queued, [])

    def test_partial_execution_on_prompt_branch_prunes_unrelated_video_and_forwards_client_id(self) -> None:
        from types import SimpleNamespace

        node = ComfyLLMBatchPromptSplitter()
        multi_out_prompt = {
            "101": {"class_type": "ComfyLLMProfileRunner", "inputs": {}},
            "138": {
                "class_type": "ComfyLLMBatchPromptSplitter",
                "inputs": {"batch_text": ["101", 0], "mode": "auto_queue (1-by-1 save)"},
            },
            "20": {"class_type": "CLIPTextEncode", "inputs": {"text": ["138", 0]}},
            "50": {"class_type": "PreviewImage", "inputs": {"cond": ["20", 0]}},
            "60": {"class_type": "SaveVideo", "inputs": {"cond": ["20", 0]}},
            "103": {"class_type": "ComfyLLMPreviewText", "inputs": {"text": ["138", 3]}},
        }
        fake_pq = SimpleNamespace(
            get_current_queue=lambda: (
                [
                    (1, "other-pid", {}, {"client_id": "other"}, ["60"]),
                    (2, "pid-img", multi_out_prompt, {"client_id": "browser-tab-9"}, ["50"]),
                ],
                [],
            )
        )
        fake_server = SimpleNamespace(
            PromptServer=SimpleNamespace(
                instance=SimpleNamespace(port=8199, client_id="fallback", prompt_queue=fake_pq)
            )
        )
        fake_exec = SimpleNamespace(current_prompt_id=SimpleNamespace(get=lambda _d=None: "pid-img"))

        calls: list[tuple[dict[str, object], dict[str, object]]] = []

        def fake_enqueue(sp: dict[str, object], **kw: object) -> dict[str, str]:
            calls.append((sp, kw))
            return {"prompt_id": "sub-1"}

        with (
            patch.dict(sys.modules, {"server": fake_server, "execution": fake_exec}),
            patch("batch_prompts.enqueue_comfy_prompt", side_effect=fake_enqueue),
        ):
            node.split(
                batch_text=json.dumps({"prompts": ["P1", "P2"]}),
                mode="auto_queue (1-by-1 save)",
                prompt=multi_out_prompt,
                unique_id="138",
            )

        self.assertEqual(len(calls), 1)
        sub_prompt, kwargs = calls[0]
        self.assertIn("50", sub_prompt)
        self.assertIn("20", sub_prompt)
        self.assertNotIn("60", sub_prompt)  # SaveVideo pruned out!
        self.assertNotIn("103", sub_prompt)
        self.assertNotIn("101", sub_prompt)
        self.assertEqual(kwargs["client_id"], "browser-tab-9")
        self.assertEqual(kwargs["partial_execution_targets"], ["50"])
        self.assertEqual(kwargs["number"], 2.0001)
        self.assertEqual(kwargs["port"], 8199)

    def test_enqueue_comfy_prompt_payload_and_export_oserror_resilience(self) -> None:
        from batch_prompts import enqueue_comfy_prompt

        captured: list[tuple[str, str, dict[str, str], dict[str, object], float]] = []

        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_a: object) -> None:
                return None

            def read(self) -> bytes:
                return b'{"prompt_id": "queued-42"}'

        def fake_urlopen(req: object, timeout: float = 10.0) -> _FakeResp:
            url = getattr(req, "full_url", "")
            method = getattr(req, "method", "")
            headers = dict(getattr(req, "headers", {}))
            body = json.loads(getattr(req, "data", b"{}").decode("utf-8"))
            captured.append((url, method, headers, body, timeout))
            return _FakeResp()

        api = {"50": {"class_type": "PreviewImage", "inputs": {}}}
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = enqueue_comfy_prompt(
                api,
                extra_pnginfo={"workflow": {}},
                client_id="  cid-7  ",
                partial_execution_targets=["50", "999"],
                number=1.0002,
                port=8199,
                timeout_s=5.0,
            )
            enqueue_comfy_prompt(api, client_id="   ", partial_execution_targets=["999"], port=0)

        self.assertEqual(res["prompt_id"], "queued-42")
        self.assertEqual(captured[0][0], "http://127.0.0.1:8199/api/prompt")
        self.assertEqual(captured[0][1], "POST")
        self.assertEqual(captured[0][2].get("Content-type"), "application/json")
        self.assertEqual(captured[0][3]["client_id"], "cid-7")
        self.assertEqual(captured[0][3]["partial_execution_targets"], ["50"])
        self.assertEqual(captured[0][3]["number"], 1.0002)
        self.assertEqual(captured[0][3]["extra_data"], {"extra_pnginfo": {"workflow": {}}})
        self.assertEqual(captured[0][4], 5.0)
        # Second call: port<=0 falls back to 8188; blank client_id, number & non-matching targets omitted
        self.assertEqual(captured[1][0], "http://127.0.0.1:8188/api/prompt")
        self.assertNotIn("client_id", captured[1][3])
        self.assertNotIn("number", captured[1][3])
        self.assertNotIn("partial_execution_targets", captured[1][3])
        self.assertNotIn("extra_data", captured[1][3])

        # Single-item running queue fallback without execution.current_prompt_id + invalid port fallback
        from types import SimpleNamespace

        from batch_prompts import _resolve_active_execution_context

        fake_pq = SimpleNamespace(
            get_current_queue=lambda: (
                [(1, "p1", {}, {}, ["103"])],
                [
                    (-5, "p-front", {}, {}, ["103"]),
                    (1, "p-eq", {}, {}, ["103"]),
                    (2, "p2", {}, {}, ["103"]),
                    (3, "p3", {}, {}, ["103"]),
                ],
            )
        )
        fake_server = SimpleNamespace(
            PromptServer=SimpleNamespace(instance=SimpleNamespace(port=0, client_id=" ws-cid ", prompt_queue=fake_pq))
        )
        with patch.dict(sys.modules, {"server": fake_server, "execution": SimpleNamespace()}):
            ctx = _resolve_active_execution_context()
        self.assertEqual(
            (ctx.outputs_to_execute, ctx.client_id, ctx.port, ctx.parent_number, ctx.next_pending_number),
            (["103"], "ws-cid", 8188, 1.0, 2.0),
        )

        # Unwritable export_json_path must warn without aborting split()
        node = ComfyLLMBatchPromptSplitter()
        with tempfile.TemporaryDirectory() as td:
            prompts, _, count, _ = node.split(
                batch_text=json.dumps({"prompts": ["Alpha", "Beta"]}),
                mode="all (sequential list)",
                export_json_path=td,  # directory -> IsADirectoryError (OSError)
            )
        self.assertEqual((prompts, count), (["Alpha", "Beta"], 2))

    def test_is_changed_distinguishes_preview_cache_from_main_auto_queue_run(self) -> None:
        import math
        from types import SimpleNamespace

        full_prompt = {
            "101": {"class_type": "ComfyLLMProfileRunner", "inputs": {}},
            "138": {
                "class_type": "ComfyLLMBatchPromptSplitter",
                "inputs": {"batch_text": ["101", 0], "mode": "auto_queue (1-by-1 save)"},
            },
            "103": {"class_type": "ComfyLLMPreviewText", "inputs": {"text": ["138", 3]}},
            "43": {"class_type": "SaveVideo", "inputs": {"text": ["138", 0]}},
        }
        # Non-auto_queue modes stay stably cacheable
        self.assertEqual(
            ComfyLLMBatchPromptSplitter.IS_CHANGED(mode="single (by index)", prompt=full_prompt, unique_id="138"),
            "",
        )
        self.assertEqual(
            ComfyLLMBatchPromptSplitter.IS_CHANGED(mode="all (sequential list)", prompt=full_prompt, unique_id="138"),
            "",
        )

        # Step A (Active Prompt Preview only): stable "preview_only" token
        pq_preview = SimpleNamespace(get_current_queue=lambda: ([(1, "p1", full_prompt, {}, ["103"])], []))
        srv_preview = SimpleNamespace(
            PromptServer=SimpleNamespace(instance=SimpleNamespace(port=8188, client_id="c", prompt_queue=pq_preview))
        )
        with patch.dict(sys.modules, {"server": srv_preview, "execution": SimpleNamespace()}):
            tok_preview = ComfyLLMBatchPromptSplitter.IS_CHANGED(
                mode="auto_queue (1-by-1 save)", prompt=full_prompt, unique_id="138"
            )
        self.assertEqual(tok_preview, "preview_only")

        # Step B (Main Run): returns NaN so ComfyUI invalidates preview cache and runs auto-queue
        pq_main = SimpleNamespace(get_current_queue=lambda: ([(2, "p2", full_prompt, {}, ["43", "103"])], []))
        srv_main = SimpleNamespace(
            PromptServer=SimpleNamespace(instance=SimpleNamespace(port=8188, client_id="c", prompt_queue=pq_main))
        )
        with patch.dict(sys.modules, {"server": srv_main, "execution": SimpleNamespace()}):
            tok_main = ComfyLLMBatchPromptSplitter.IS_CHANGED(
                mode="auto_queue (1-by-1 save)", prompt=full_prompt, unique_id="138"
            )
        self.assertTrue(isinstance(tok_main, float) and math.isnan(tok_main))

    def test_compute_followup_queue_numbers_and_contiguous_multi_image_heap_order(self) -> None:
        import heapq
        from types import SimpleNamespace

        from batch_prompts import compute_followup_queue_numbers

        # Standard integer parent, Queue Front negative parent, tight gap, non-integer parent, invalid/empty
        self.assertEqual(compute_followup_queue_numbers(0, 2, next_pending_number=1), [0.0001, 0.0002])
        self.assertEqual(compute_followup_queue_numbers(-3, 2, next_pending_number=-2), [-2.9999, -2.9998])
        self.assertEqual(compute_followup_queue_numbers(None, 2), [None, None])
        self.assertEqual(compute_followup_queue_numbers(0, 0), [])
        self.assertEqual(compute_followup_queue_numbers(True, 2), [None, None])  # type: ignore[arg-type]
        self.assertEqual(compute_followup_queue_numbers(1.0, 2, next_pending_number=1.0), [None, None])
        self.assertEqual(compute_followup_queue_numbers(0, 2, next_pending_number=0.00035), [0.0001, 0.0002])
        tight = compute_followup_queue_numbers(1.0, 2, next_pending_number=1.0002)
        self.assertEqual(len(tight), 2)
        self.assertAlmostEqual(tight[0], 1.0 + 0.0002 / 3, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(tight[1], 1.0 + 2 * 0.0002 / 3, places=12)  # type: ignore[arg-type]
        non_int = compute_followup_queue_numbers(0.5, 2, next_pending_number=1.5)
        self.assertEqual(len(non_int), 2)
        self.assertAlmostEqual(non_int[0], 0.5001, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(non_int[1], 0.5002, places=12)  # type: ignore[arg-type]

        # End-to-end simulation of ComfyUI's min-heap PromptQueue:
        # User clicks Run for Image A (0), Image B (1), Image C (2) back-to-back with batch_count=3.
        # Expected execution order: A1 -> A2 -> A3 -> B1 -> B2 -> B3 -> C1 -> C2 -> C3.
        node = ComfyLLMBatchPromptSplitter()
        heap: list[tuple[float, str, dict[str, object], dict[str, str], list[str]]] = []
        running: list[tuple[float, str, dict[str, object], dict[str, str], list[str]]] = []

        def make_prompt(img_tag: str) -> dict[str, object]:
            return {
                "101": {"class_type": "ComfyLLMProfileRunner", "inputs": {"img": img_tag}},
                "138": {
                    "class_type": "ComfyLLMBatchPromptSplitter",
                    "inputs": {"batch_text": ["101", 0], "mode": "auto_queue (1-by-1 save)"},
                },
                "43": {"class_type": "SaveVideo", "inputs": {"prompt": ["138", 0]}},
            }

        for num, tag in ((0, "A"), (1, "B"), (2, "C")):
            heapq.heappush(heap, (float(num), f"pid-{tag}1", make_prompt(tag), {"client_id": "ui"}, ["43"]))

        fake_pq = SimpleNamespace(get_current_queue=lambda: (list(running), list(heap)))
        fake_server = SimpleNamespace(
            PromptServer=SimpleNamespace(instance=SimpleNamespace(port=8188, client_id="ui", prompt_queue=fake_pq))
        )

        sub_counter = 0

        def fake_enqueue(sp: dict[str, object], **kw: object) -> dict[str, str]:
            nonlocal sub_counter
            sub_counter += 1
            q_num = float(kw["number"])  # type: ignore[arg-type]
            pid = f"sub-{sub_counter}"
            heapq.heappush(heap, (q_num, pid, sp, {"client_id": "ui"}, ["43"]))
            return {"prompt_id": pid}

        executed: list[str] = []
        with (
            patch.dict(sys.modules, {"server": fake_server, "execution": SimpleNamespace()}),
            patch("batch_prompts.enqueue_comfy_prompt", side_effect=fake_enqueue),
        ):
            while heap:
                item = heapq.heappop(heap)
                running[:] = [item]
                prompt_graph = item[2]
                sp_inputs = prompt_graph["138"]["inputs"]  # type: ignore[index]
                if "101" in prompt_graph:
                    tag = str(prompt_graph["101"]["inputs"]["img"])  # type: ignore[index]
                    batch_json = json.dumps({"prompts": [f"{tag}1", f"{tag}2", f"{tag}3"]})
                    out_prompts, _, _, _ = node.split(
                        batch_text=batch_json,
                        mode=str(sp_inputs["mode"]),
                        prompt=prompt_graph,
                        unique_id="138",
                    )
                else:
                    out_prompts, _, _, _ = node.split(
                        batch_text=str(sp_inputs["batch_text"]),
                        mode=str(sp_inputs["mode"]),
                        index=int(sp_inputs["index"]),  # type: ignore[arg-type]
                        prompt=prompt_graph,
                        unique_id="138",
                    )
                executed.extend(out_prompts)
                running.clear()

        self.assertEqual(executed, ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"])


if __name__ == "__main__":
    unittest.main()
