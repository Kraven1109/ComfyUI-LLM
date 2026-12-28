import os
import sys
import unittest

# Add custom node directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gguf_server import ComfyLLMServerConfig


class TestServerConfig(unittest.TestCase):
    def test_server_config_defaults(self):
        config_node = ComfyLLMServerConfig()
        cfg = config_node.create_config()[0]

        self.assertEqual(cfg["server_port"], 8080)
        self.assertEqual(cfg["ctx_size"], 16384)
        self.assertEqual(cfg["n_gpu_layers"], -1)
        self.assertEqual(cfg["temperature"], 0.6)
        self.assertEqual(cfg["top_p"], 0.95)
        self.assertEqual(cfg["top_k"], 20)
        self.assertEqual(cfg["repeat_penalty"], 1.0)
        self.assertEqual(cfg["spec_type"], "none")
        self.assertEqual(cfg["kv_cache_type"], "q4_0")
        self.assertEqual(cfg["batch_size"], 2048)
        self.assertEqual(cfg["ubatch_size"], 1024)

    def test_server_config_speculative_modes(self):
        config_node = ComfyLLMServerConfig()

        # Test MTP
        cfg_mtp = config_node.create_config(spec_type="draft-mtp", spec_draft_n_max=4)[0]
        self.assertEqual(cfg_mtp["spec_type"], "draft-mtp")
        self.assertEqual(cfg_mtp["spec_draft_n_max"], 4)

        # Test DFlash
        cfg_dflash = config_node.create_config(spec_type="draft-dflash", spec_draft_n_max=15)[0]
        self.assertEqual(cfg_dflash["spec_type"], "draft-dflash")
        self.assertEqual(cfg_dflash["spec_draft_n_max"], 15)


if __name__ == "__main__":
    unittest.main()
