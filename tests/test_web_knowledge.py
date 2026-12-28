import os
import sys
import unittest
from unittest.mock import patch

# Add parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import __init__ as comfy_pkg
from web_knowledge import (
    ComfyLLMWebFetch,
    ComfyLLMWebKnowledge,
    _is_unfetchable_url,
    _normalize_url,
    _resolve_keys,
    clean_html_to_markdown,
    fetch_url_markdown,
    load_search_config,
    search_web_knowledge,
)


class TestWebKnowledge(unittest.TestCase):
    def test_load_search_config(self):
        cfg = load_search_config()
        self.assertIsInstance(cfg, dict)
        self.assertIn("default_provider", cfg)
        self.assertIn("tavily_api_key", cfg)
        self.assertIn("exa_api_key", cfg)

    def test_domain_and_binary_filter(self):
        self.assertTrue(_is_unfetchable_url("https://x.com/user/status/123"))
        self.assertTrue(_is_unfetchable_url("https://youtube.com/watch?v=123"))
        self.assertTrue(_is_unfetchable_url("https://wsj.com/articles/some-news"))
        self.assertTrue(_is_unfetchable_url("https://example.com/weights.safetensors"))
        self.assertTrue(_is_unfetchable_url("https://example.com/archive.zip"))

        # Valid domains that should NOT be false-positived
        self.assertFalse(_is_unfetchable_url("https://fox.com/article"))
        self.assertFalse(_is_unfetchable_url("https://box.com/shared/doc"))
        self.assertFalse(_is_unfetchable_url("https://huggingface.co/models/wan2.2"))
        self.assertFalse(_is_unfetchable_url("https://github.com/MiniMax-AI/MiniMax-H3"))

    def test_url_normalization(self):
        norm1 = _normalize_url("https://github.com/org/repo/blob/main/doc.md?utm_source=fb#section")
        norm2 = _normalize_url("https://github.com/org/repo/blob/main/doc.md/")
        self.assertEqual(norm1, "https://github.com/org/repo/blob/main/doc.md")
        self.assertEqual(norm2, "https://github.com/org/repo/blob/main/doc.md")

    def test_resolve_keys_with_override(self):
        cfg = {"tavily_api_key": "cfg_tavily", "exa_api_key": "cfg_exa"}
        keys = _resolve_keys("auto", "tvly-new-test-key", cfg)
        self.assertEqual(keys["tavily"], "tvly-new-test-key")

        # Verify raw hex string in auto mode is NOT falsely assigned to Exa
        keys_raw_hex = _resolve_keys("auto", "0123456789abcdef0123456789abcdef", cfg)
        self.assertEqual(keys_raw_hex["exa"], "cfg_exa")
        self.assertEqual(keys_raw_hex["tavily"], "0123456789abcdef0123456789abcdef")

    def test_package_node_mappings(self):
        self.assertIn("ComfyLLMWebKnowledge", comfy_pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("ComfyLLMWebFetch", comfy_pkg.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            comfy_pkg.NODE_DISPLAY_NAME_MAPPINGS["ComfyLLMWebKnowledge"],
            "🌐 LLM Web Deep Research (Auto Search & Read)",
        )
        self.assertEqual(
            comfy_pkg.NODE_DISPLAY_NAME_MAPPINGS["ComfyLLMWebFetch"], "🔗 LLM Direct URL Reader (Single Page)"
        )
        self.assertIn("ComfyLLamaWebKnowledge", comfy_pkg.NODE_CLASS_MAPPINGS)
        self.assertTrue(getattr(comfy_pkg.NODE_CLASS_MAPPINGS["ComfyLLamaWebKnowledge"], "DEPRECATED", False))

    @patch("web_knowledge._search_tavily")
    def test_search_tavily_snippets(self, mock_tavily):
        mock_tavily.return_value = [
            {
                "title": "MiniMax H3 Guide",
                "url": "https://example.com/minimax",
                "content": "Prompting instructions for MiniMax H3",
            }
        ]

        context, sources = search_web_knowledge(
            "MiniMax H3 syntax", search_mode="snippets_only", provider="tavily", api_key_override="tvly-override"
        )

        self.assertIn("### 🌐 Web Knowledge Search (TAVILY)", context)
        self.assertIn("MiniMax H3 Guide", context)
        self.assertIn("https://example.com/minimax", sources)
        mock_tavily.assert_called_once()

    @patch("web_knowledge.fetch_url_markdown")
    @patch("web_knowledge._search_exa")
    def test_deep_research_parallel_fetch(self, mock_exa, mock_fetch):
        mock_exa.return_value = [
            {"title": "WAN 2.2 Camera Docs", "url": "https://example.com/wan-docs", "content": "Short snippet"}
        ]
        mock_fetch.return_value = "# Full Article: WAN 2.2\nDetailed camera parameters: pan, zoom, tilt."

        context, sources = search_web_knowledge(
            "WAN 2.2 camera", search_mode="deep_research", provider="exa", max_sources=1, api_key_override="test_key"
        )

        self.assertIn("# 🌐 Web Deep Research Knowledge (EXA)", context)
        self.assertIn("Detailed camera parameters: pan, zoom, tilt.", context)
        self.assertIn("https://example.com/wan-docs", sources)
        mock_exa.assert_called_once()
        mock_fetch.assert_called_once()

    def test_html_cleaner(self):
        sample = "<html><h1>Header</h1><p>Paragraph text</p><table><tr><td>Cell 1</td></tr></table></html>"
        md = clean_html_to_markdown(sample)
        self.assertIn("# Header", md)
        self.assertIn("Paragraph text", md)
        self.assertIn("| Cell 1 |", md)

    def test_invalid_url_fetch(self):
        res = fetch_url_markdown("not_a_valid_url")
        self.assertIn("Invalid URL format", res)

    def test_node_classes_smoke(self):
        node_search = ComfyLLMWebKnowledge()
        input_types = node_search.INPUT_TYPES()
        self.assertIn("query", input_types["required"])
        self.assertIn("search_mode", input_types["required"])
        self.assertIn("provider", input_types["required"])
        self.assertIn("max_sources", input_types["required"])

        node_fetch = ComfyLLMWebFetch()
        fetch_inputs = node_fetch.INPUT_TYPES()
        self.assertIn("url", fetch_inputs["required"])
        self.assertIn("jina_api_key", fetch_inputs.get("optional", {}))


if __name__ == "__main__":
    unittest.main()
