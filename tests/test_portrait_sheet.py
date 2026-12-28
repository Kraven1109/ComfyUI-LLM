from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import __init__ as pkg_init
import portrait_sheet


def _make_tensor_image(w: int = 320, h: int = 400, color: tuple[int, int, int] = (180, 120, 90)) -> torch.Tensor:
    arr = np.full((1, h, w, 3), np.array(color, dtype=np.float32) / 255.0, dtype=np.float32)
    return torch.from_numpy(arr)


class TestPortraitSheetBuilder(unittest.TestCase):
    def test_registered_in_primary_mappings(self) -> None:
        self.assertIn("ComfyLLMReferenceSheetBuilder", pkg_init.PRIMARY_NODE_CLASS_MAPPINGS)
        self.assertIn("ComfyLLMReferenceSheetBuilder", pkg_init.NODE_CLASS_MAPPINGS)

    def test_trim_letterbox_bars(self) -> None:
        rgb = np.full((400, 200, 3), 120, dtype=np.uint8)
        rgb[:60, :, :] = 0
        rgb[340:, :, :] = 0
        trimmed = portrait_sheet.trim_letterbox_bars(rgb)
        self.assertEqual(trimmed.shape[0], 280)
        self.assertEqual(trimmed.shape[1], 200)

    def test_trim_letterbox_bars_strips_floating_screenshot_toolbar(self) -> None:
        # Simulates phone screenshot: top black bar + main photo + black gap + bottom toolbar
        rgb = np.zeros((1000, 400, 3), dtype=np.uint8)
        rgb[150:650, :, :] = 140  # main photo (500px tall)
        rgb[880:960, :, :] = 70  # floating screenshot edit bar separated by 230px black gap
        trimmed = portrait_sheet.trim_letterbox_bars(rgb)
        self.assertEqual(trimmed.shape[0], 500)
        self.assertEqual(trimmed.shape[1], 400)

    def test_diverse_angle_selection_prefers_yaw_spread(self) -> None:
        dummy = Image.new("RGB", (64, 64), (100, 100, 100))
        cands = [
            portrait_sheet._CandidateFrame(
                "f1", dummy, sim=0.90, yaw=0.0, pitch=0.0, sharpness=200.0, face_count=1, order_idx=0
            ),
            portrait_sheet._CandidateFrame(
                "f2", dummy, sim=0.89, yaw=3.0, pitch=0.0, sharpness=190.0, face_count=1, order_idx=1
            ),
            portrait_sheet._CandidateFrame(
                "f3", dummy, sim=0.88, yaw=5.0, pitch=0.0, sharpness=185.0, face_count=1, order_idx=2
            ),
            portrait_sheet._CandidateFrame(
                "r34", dummy, sim=0.80, yaw=35.0, pitch=0.0, sharpness=120.0, face_count=1, order_idx=3
            ),
            portrait_sheet._CandidateFrame(
                "lprof", dummy, sim=0.72, yaw=-70.0, pitch=0.0, sharpness=110.0, face_count=1, order_idx=4
            ),
            portrait_sheet._CandidateFrame(
                "rprof", dummy, sim=0.74, yaw=68.0, pitch=0.0, sharpness=115.0, face_count=1, order_idx=5
            ),
        ]
        chosen = portrait_sheet.select_diverse_candidates(cands, 4)
        names = {c.source for c in chosen}
        self.assertEqual(len(chosen), 4)
        self.assertIn("f1", names)
        self.assertIn("lprof", names)
        self.assertIn("rprof", names)

    def test_build_sheet_from_folder_and_image_slots_center_crop(self) -> None:
        node = portrait_sheet.ComfyLLMReferenceSheetBuilder()
        with tempfile.TemporaryDirectory() as td:
            for i, col in enumerate(((200, 50, 50), (50, 200, 50), (50, 50, 200), (200, 200, 50))):
                Image.new("RGB", (500, 700), col).save(Path(td) / f"img_{i}.png")
            # Excluded pattern should be ignored
            Image.new("RGB", (500, 500), (0, 0, 0)).save(Path(td) / "old_sheet_2x2.png")

            sheet, batch, report = node.build_sheet(
                layout="2x2 (4 panels)",
                crop_mode="center_crop (No Face Detection)",
                selection_mode="keep_input_order",
                cell_size=512,
                padding=8,
                folder_path=td,
            )
            self.assertEqual(sheet.shape[0], 1)
            self.assertEqual(sheet.shape[1] % 32, 0)
            self.assertEqual(sheet.shape[2] % 32, 0)
            self.assertEqual(tuple(batch.shape), (4, 512, 512, 3))
            self.assertIn("Selected:** 4", report)
            self.assertNotIn("old_sheet_2x2.png", report)

            # Test 3x2 via direct image slots
            sheet32, batch32, report32 = node.build_sheet(
                layout="3x2 (6 panels)",
                crop_mode="center_crop (No Face Detection)",
                cell_size=256,
                padding=0,
                image_1=_make_tensor_image(),
                image_2=_make_tensor_image(),
                image_3=_make_tensor_image(),
                image_4=_make_tensor_image(),
                image_5=_make_tensor_image(),
                image_6=_make_tensor_image(),
            )
            self.assertEqual(tuple(sheet32.shape), (1, 512, 768, 3))
            self.assertEqual(tuple(batch32.shape), (6, 256, 256, 3))
            self.assertIn("3x2 (6 panels)", report32)


if __name__ == "__main__":
    unittest.main()
