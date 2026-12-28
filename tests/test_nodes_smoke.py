import importlib
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import __init__ as pkg_init
from api_client import ComfyLLMAPIClient
from gguf_server import ComfyLLMServer
from hf_inference import HFTextInference, HFVLInference
from hf_serverless import HFServerlessInference
from profile_runner import ComfyLLMProfileRunner
from prompt_architect import _substitute_template, resolve_prompt_for_execution


class TestNodesSmoke(unittest.TestCase):
    def test_node_mappings_and_deprecated_legacy_aliases(self):
        mappings = pkg_init.NODE_CLASS_MAPPINGS
        primary = pkg_init.PRIMARY_NODE_CLASS_MAPPINGS

        for key in (
            "ComfyLLMProfileRunner",
            "ComfyLLMAPIClient",
            "ComfyLLMServer",
            "ComfyLLMServerConfig",
            "ComfyLLMImageBatch",
            "ComfyLLMPreviewText",
            "ComfyLLMSaveText",
            "ComfyLLMTextInput",
            "ComfyLLMTextConcat",
            "ComfyLLMWebKnowledge",
            "ComfyLLMWebFetch",
        ):
            self.assertIn(key, primary)
            self.assertIn(key, mappings)
            self.assertFalse(getattr(mappings[key], "DEPRECATED", False), msg=f"Primary {key} must not be DEPRECATED")

        # Legacy ComfyLLama* aliases stay loadable for old workflows, marked DEPRECATED to avoid duplicate search hits
        for legacy_id, target_id in pkg_init.LEGACY_NODE_ALIASES.items():
            self.assertIn(legacy_id, mappings)
            self.assertTrue(
                getattr(mappings[legacy_id], "DEPRECATED", False), msg=f"Legacy {legacy_id} must be DEPRECATED"
            )
            self.assertTrue(issubclass(mappings[legacy_id], primary[target_id]))

        self.assertEqual(ComfyLLMProfileRunner.FUNCTION, "run")

    def test_execution_nodes_expose_prompt_preset_and_spec_info(self):
        for node_cls in (
            ComfyLLMProfileRunner,
            ComfyLLMAPIClient,
            ComfyLLMServer,
            HFVLInference,
            HFTextInference,
            HFServerlessInference,
        ):
            optional = node_cls.INPUT_TYPES()["optional"]
            self.assertIn("prompt_preset", optional, msg=f"{node_cls.__name__} missing prompt_preset")
            self.assertIn("output_format", optional, msg=f"{node_cls.__name__} missing output_format")
            self.assertIn("web_context", optional, msg=f"{node_cls.__name__} missing web_context")
            self.assertIn("ref_image_mode", optional, msg=f"{node_cls.__name__} missing ref_image_mode")
            self.assertIn("spec_info", node_cls.RETURN_NAMES, msg=f"{node_cls.__name__} missing spec_info output")

    def test_prompt_architect_template_slots(self):
        templated = _substitute_template(
            "Model: {text_1}\nMotion: {text_2}\nNotes: {text_3}\nExtra: {text_4}",
            {
                "text_1": "WAN 2.2",
                "text_2": "Slow dolly-in",
                "text_3": "Focus on facial expression",
                "text_4": "24fps cinematic",
            },
        )
        res, sys_prompt, summary = resolve_prompt_for_execution(
            prompt=templated,
            prompt_preset="WAN 2.1 / WAN 2.2 Video (Dense / MoE)",
        )

        self.assertIn("Model: WAN 2.2", res)
        self.assertIn("Motion: Slow dolly-in", res)
        self.assertIn("Notes: Focus on facial expression", res)
        self.assertIn("Extra: 24fps cinematic", res)
        self.assertTrue(sys_prompt)
        self.assertIn("Task:", summary)

    def test_no_replaced_monolith_module_remains(self):
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("llamacpp_inference_server")


if __name__ == "__main__":
    unittest.main()
