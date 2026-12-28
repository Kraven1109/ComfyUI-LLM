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
        # Real multiline strings that happen to mention literal \n once stay untouched
        already_multiline = json.dumps({"prompts": ["Line 1\nLine 2 with \\n literal"]})
        self.assertEqual(parse_batch_prompts(already_multiline), ["Line 1\nLine 2 with \\n literal"])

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


if __name__ == "__main__":
    unittest.main()
