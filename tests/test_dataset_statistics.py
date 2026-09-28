from __future__ import annotations

import csv
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
from PIL import Image
import yaml

from src.analysis.dataset_statistics import (
    PATCH_KEYS, PIXEL_KEYS, build_reports, image_statistics, main,
)
from src.utils.config import DEFAULT_CONFIG


class DatasetStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULT_CONFIG)
        self.config["segmentation"]["mode"] = "multiclass"
        self.config["patching"].update(patch_size=2, stride=2, overlap=0, min_foreground_pixels=2)
        self.config["patching"]["train"]["random_offset"]["enabled"] = False
        self.config["patching"]["train"]["background_only"]["percentage_of_background"] = 10.0

    def stats(self, loci, inoculum=None, join=None):
        if inoculum is None:
            inoculum = np.zeros_like(loci)
        return image_statistics(
            loci, inoculum, image_path=Path("sample.png"), mask_path=Path("loci.png"),
            config=self.config, join_mask=join,
        )

    def test_overlap_threshold_and_join(self):
        loci = np.array([[128, 255], [127, 0]], dtype=np.uint8)
        inoculum = np.array([[255, 0], [0, 0]], dtype=np.uint8)
        join = np.array([[0, 0], [0, 255]], dtype=np.uint8)
        self.config["join_masks"].update(enabled=True, merge_with_loci=True)
        reports = self.stats(loci, inoculum, join)
        row = reports["whole_images"]
        self.assertEqual([row[key] for key in PIXEL_KEYS], [2, 0, 1, 1, 1, 2, 1])
        self.assertEqual(reports["all_patches"]["loci_and_inoculum_patches"], 1)
        # Overlap alone becomes inoculum-only after precedence.
        row = self.stats(np.full((2, 2), 255), np.full((2, 2), 255))["all_patches"]
        self.assertEqual(row["inoculum_only_patches"], 1)

    def test_partial_edges_and_small_images_partition_pixels(self):
        for shape, expected_patches in (((3, 5), 6), ((1, 1), 1), ((1, 5), 3)):
            with self.subTest(shape=shape):
                loci = np.zeros(shape, dtype=np.uint8)
                loci[-1, -1] = 255
                reports = self.stats(loci)
                whole, patches = reports["whole_images"], reports["all_patches"]
                self.assertEqual(patches["retained_patches"], expected_patches)
                self.assertEqual(patches["counted_pixels"], loci.size)
                self.assertEqual([whole[k] for k in PIXEL_KEYS], [patches[k] for k in PIXEL_KEYS])
                self.assertEqual(sum(patches[k] for k in PATCH_KEYS), expected_patches)

    def test_quota_rounding_caps_and_minimum_one(self):
        for foreground, background, expected_background in ((11, 8, 1), (30, 1, 1), (0, 8, 1), (1, 21, 3), (0, 4, 1)):
            with self.subTest(foreground=foreground, background=background):
                loci = np.zeros((2, 2 * (foreground + background)), dtype=np.uint8)
                loci[:, :2 * foreground] = 255
                reports = self.stats(loci)
                selected = reports["foreground_plus_background"]
                self.assertEqual(selected["background_only_patches"], expected_background)
                self.assertEqual(selected["loci_only_patches"], foreground)
                self.assertEqual(selected["retained_patches"], foreground + expected_background)
                self.assertEqual(reports, self.stats(loci))
        self.config["patching"]["train"]["background_only"]["percentage_of_background"] = 0
        self.assertEqual(self.stats(np.zeros((2, 8)))["foreground_plus_background"]["retained_patches"], 1)

    def test_low_foreground_and_zero_minimum(self):
        loci = np.array([[255, 0], [0, 0]], dtype=np.uint8)
        row = self.stats(loci)["foreground_plus_background"]
        self.assertEqual(row["retained_patches"], 0)
        self.assertEqual(row["discarded_low_foreground_patches"], 1)
        self.assertEqual(row["contributing_image_count"], 0)
        self.config["patching"]["min_foreground_pixels"] = 0
        row = self.stats(np.zeros((2, 8)))["foreground_plus_background"]
        self.assertEqual(row["retained_patches"], 1)

    def fixture(self, root):
        for name in ("images", "loci", "inoculum", "join"):
            (root / name).mkdir()
        shapes = ((3, 5), (2, 2), (1, 1))
        for name, shape in zip(("a", "b", "c"), shapes):
            mask = np.zeros(shape, dtype=np.uint8)
            Image.fromarray(mask).save(root / "images" / f"{name}.png")
            mask[0, 0] = 255
            Image.fromarray(mask).save(root / "loci" / f"{name}.png")
            Image.fromarray(np.zeros_like(mask)).save(root / "inoculum" / f"{name}.png")
        self.config["paths"].update(
            images_dir=str(root / "images"),
            mask_dirs={name: str(root / name) for name in ("loci", "inoculum")},
        )
        self.config["join_masks"].update(masks_dir=str(root / "join"))
        split = root / "splits.csv"
        split.write_text("filename,split\na.png,train\nb.png,val\nc.png,test\n", encoding="utf-8")
        return split

    def test_aggregation_empty_selection_and_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            split = self.fixture(root)
            self.config["split"].update(mode="csv_kfold", csv_path=str(split))
            reports = build_reports(self.config, split)
            for name, rows in reports.items():
                self.assertEqual(len(rows), 7)
                for key in PIXEL_KEYS:
                    self.assertEqual(rows[-1][key], sum(row[key] for row in rows[:3]))
                for image, subtotal in zip(rows[:3], rows[3:6]):
                    self.assertEqual(image["counted_pixels"], subtotal["counted_pixels"])
            whole = reports["whole_images"][-1]
            self.assertEqual(whole["counted_pixels"], 20)
            self.assertEqual(whole["raw_loci_only_pixels_percent"], 15.0)
            empty = reports["foreground_plus_background"][1]
            self.assertEqual(empty["raw_loci_only_pixels_percent"], "")
            self.assertEqual(empty["loci_only_patches_percent"], "")
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
            main(["--config", str(config_path), "--output-dir", str(root / "reports")])
            for name in reports:
                with (root / "reports" / f"{name}.csv").open(newline="") as handle:
                    exported = list(csv.DictReader(handle))
                self.assertEqual(len(exported), 7)
                self.assertEqual(int(exported[-1]["counted_pixels"]), reports[name][-1]["counted_pixels"])

    def test_discovery_warnings_and_split_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            split = self.fixture(root)
            self.config["join_masks"].update(enabled=True, merge_with_loci=True)
            Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(root / "join" / "a.png")
            Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(root / "images" / "missing.png")
            Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(root / "images" / "bad.png")
            for name in ("loci", "inoculum"):
                Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(root / name / "bad.png")
            original = split.read_text()
            split.write_text(original + "future.png,train\nbad.png,test\n")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rows = build_reports(self.config, split)["whole_images"]
            messages = " ".join(str(item.message) for item in caught)
            for name in ("future", "bad", "missing", "a"):
                self.assertIn(name, messages)
            self.assertEqual(rows[-1]["image_count"], 3)
            for content, error in (
                (original.replace("b.png,val\n", ""), "does not assign"),
                (original + "a.png,test\n", "multiple splits"),
                (original.replace("val", "unknown"), "Unsupported"),
            ):
                split.write_text(content)
                with warnings.catch_warnings(), self.assertRaisesRegex(ValueError, error):
                    warnings.simplefilter("ignore")
                    build_reports(self.config, split)

    def test_requires_multiclass(self):
        self.config["segmentation"]["mode"] = "binary"
        with self.assertRaisesRegex(ValueError, "multiclass"):
            build_reports(self.config, Path("unused.csv"))


if __name__ == "__main__":
    unittest.main()
