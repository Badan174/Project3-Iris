"""Offline CPU coverage for eye labels, angular geometry and both training protocols."""

from importlib.util import find_spec
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import yaml

HAS_TORCH = find_spec("torch") is not None
HAS_VISION = HAS_TORCH and find_spec("torchvision") is not None
HAS_TIMM = HAS_VISION and find_spec("timm") is not None
if HAS_TORCH:
    import torch
    from src.deep_learning import (ArcFaceHead, IrisArcFaceNet, IrisClassifierNet, IrisROIDataset,
                                   IrisRubberSheetDataset, Predictions, identify, identify_heldout_eyes,
                                   run_closed_set, run_open_set, score_pairs)
    from src.evaluation import (build_experiment_record, load_experiment_results,
                                results_to_comparison_tables, save_experiment_result)

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAS_TORCH, "PyTorch optional")
class DeepLearningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Blank columns followed by a white band make roll direction/alignment observable.
        strip = np.zeros((64, 256), np.uint8)
        strip[:, 14:24] = 255
        rows = []
        for split_no, split in enumerate(("train", "val", "test")):
            for eye, eye_side in enumerate(("L", "R")):
                for sample in range(2):
                    rel = f"{split_no:03d}/{eye_side}/{sample}.jpg"
                    for prefix, suffix, pixels in [
                        ("roi", ".jpg", np.tile(np.arange(224, dtype=np.uint8), (224, 1))),
                        ("rubber_sheet", ".png", strip), ("masks", ".png", strip)
                    ]:
                        path = (self.root / prefix / rel).with_suffix(suffix)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(pixels).save(path)
                    rows.append(dict(rel_path=rel, split=split, subject_id=str(split_no),
                                     eye_id=f"{split_no}_{eye_side}", class_idx=20 + eye * 27,
                                     in_subset_200_eyes=True))
        self.frame = pd.DataFrame(rows)
        self.config = yaml.safe_load((ROOT / "configs/dl_config.yaml").read_text())
        self.config.update(pretrained=False)
        self.config["dataloader"]["num_workers"] = 0
        for track, size in [("classification", "subset_200_eyes"), ("arcface", "open_set"),
                            ("arcface", "subset_200_eyes")]:
            self.config[track][size].update(epochs=1, batch_size=4)
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, old_threads)

    def test_shapes_masks_and_shared_eye_map(self):
        ds = IrisROIDataset(self.frame, self.root)
        rgb = IrisROIDataset(self.frame, self.root, rgb=True)
        self.assertEqual(tuple(ds[0][0].shape), (1, 224, 224))
        self.assertEqual(tuple(rgb[0][0].shape), (3, 224, 224))
        self.assertEqual(ds.class_to_idx, {20: 0, 47: 1})
        sparse = IrisROIDataset(self.frame[self.frame.class_idx == 47], self.root,
                                class_to_idx=ds.class_to_idx)
        self.assertEqual(sparse[0][1], 1)
        train = IrisROIDataset(self.frame.query("split == 'train'"), self.root, label_col="eye_id")
        self.assertEqual(train.class_to_idx, {"0_L": 0, "0_R": 1})
        with self.assertRaisesRegex(ValueError, "absent"):
            IrisROIDataset(self.frame, self.root, label_col="eye_id", class_to_idx=train.class_to_idx)
        sheet = IrisRubberSheetDataset(self.frame, self.root)
        x, label, path = sheet[0]
        self.assertEqual((tuple(x.shape), label, path), ((2, 64, 256), 0, ds[0][2]))
        self.assertEqual(x[1].unique().tolist(), [0.0, 1.0])
        rgb_strip = IrisRubberSheetDataset(self.frame, self.root, rgb=True, valid_mask=False)
        self.assertEqual(tuple(rgb_strip[0][0].shape), (3, 64, 256))

    @unittest.skipUnless(HAS_VISION, "torchvision optional")
    def test_only_allowed_augmentations_and_joint_roll(self):
        roi = IrisROIDataset(self.frame, self.root, augment=True)
        sheet = IrisRubberSheetDataset(self.frame, self.root, augment=True)
        self.assertEqual([type(t).__name__ for t in roi.transform.transforms], ["RandomAffine", "ColorJitter"])
        self.assertEqual(type(sheet.transform).__name__, "ColorJitter")
        self.assertNotIn("HorizontalFlip", repr(roi.transform) + repr(sheet.transform))
        base = IrisRubberSheetDataset(self.frame, self.root)[0][0]
        # Disable photometric jitter for an exact geometric comparison.
        sheet.transform = lambda img: img
        with patch("src.deep_learning.datasets.torch.randint", return_value=torch.tensor(-8)) as rand:
            x = sheet[0][0]
        rand.assert_called_once_with(-8, 9, ())
        self.assertTrue(torch.equal(x, base.roll(-8, dims=-1)))

    def test_margin_threshold_float32_and_gradient(self):
        head = ArcFaceHead(2, 2)
        with torch.no_grad():
            head.weight.copy_(torch.eye(2))
        x = torch.tensor([[0.6, 0.8], [-1.0, 0.0]], requires_grad=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = head(x, torch.tensor([0, 0]))
        self.assertEqual(out.dtype, torch.float32)
        self.assertAlmostEqual(out[0, 0].item(), 30 * math.cos(math.acos(0.6) + 0.5), places=4)
        self.assertAlmostEqual(out[0, 1].item(), 24, places=4)
        self.assertAlmostEqual(out[1, 0].item(), 30 * (-1 - math.sin(0.5) * 0.5), places=4)
        out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(head.weight.grad).all())

    def test_pair_order_and_gallery_overlap(self):
        pred = Predictions(np.eye(3), np.array([0, 1, 2]), ["c", "b", "a"], 0)
        pairs = pd.DataFrame({"img1_path": ["a", "b"], "img2_path": ["b", "b"]})
        np.testing.assert_array_equal(score_pairs(pred, pairs), [0, 1])
        with self.assertRaisesRegex(ValueError, "outside"):
            score_pairs(pred, pairs.assign(img2_path="missing"))
        with self.assertRaisesRegex(ValueError, "overlap"):
            identify(pred, pred)
        other = Predictions(np.eye(3), pred.labels, ["x", "y", "z"], 0)
        self.assertEqual(identify(pred, other)["rank1_acc"], 1.0)

    def test_open_set_rejects_overlapping_subjects(self):
        with self.assertRaisesRegex(ValueError, "subjects overlap"):
            run_open_set(self.frame.assign(subject_id="000"), self.root, self.config, "roi",
                         torch.device("cpu"), self.root / "bad.pt", {}, self.root, "bad")

    def test_frozen_encoder_gallery_uses_only_unseen_eyes(self):
        rows = self.frame.assign(split=["train", "val", "train", "test"] * 3)
        held = rows.tail(4).copy()
        held["split"] = ["train", "val", "train", "test"]
        lookup = pd.concat([rows.iloc[:-4].assign(class_idx=1000), held])
        pred = Predictions(np.eye(2)[[0, 0, 1, 1]], np.zeros(4), held.rel_path.tolist(), 0)
        metrics = identify_heldout_eyes(pred, lookup)
        for split in ("val", "test"):
            self.assertEqual(metrics[split]["num_classes"], 2)
            self.assertEqual(metrics[split]["num_samples"], 1)
            self.assertEqual(metrics[split]["rank1_acc"], 1)

    @unittest.skipUnless(HAS_TIMM, "timm and torchvision optional")
    def test_offline_backbones_and_l2_projection(self):
        for name in self.config["classification"]["backbones"].values():
            model = IrisClassifierNet(3, name, pretrained=False).eval()
            with torch.no_grad():
                self.assertEqual(tuple(model(torch.rand(2, 3, 64, 64)).shape), (2, 3))
        model = IrisArcFaceNet(3, in_chans=2, embedding_dim=16, pretrained=False)
        x = torch.randn(2, 2, 64, 256)
        emb, logits = model(x, torch.tensor([1, 2]))
        self.assertEqual(tuple(logits.shape), (2, 3))
        torch.testing.assert_close(emb.norm(dim=1), torch.ones(2))
        model.eval()
        torch.testing.assert_close(model(x).norm(dim=1), torch.ones(2))

    @unittest.skipUnless(HAS_TIMM, "timm and torchvision optional")
    def test_one_epoch_protocols_and_schema(self):
        cpu = torch.device("cpu")
        # Closed protocol: both eyes recur across splits; open protocol: disjoint subjects.
        closed = self.frame.assign(eye_id=self.frame.class_idx.astype(str), subject_id="closed")
        size = "subset_200_eyes"
        identification, efficiency = run_closed_set(closed, self.root, self.config, size, cpu,
                                                   self.root / "cls.pt", classifier="resnet18")
        metric_id, _ = run_closed_set(closed, self.root, self.config, size, cpu,
                                      self.root / "metric.pt", modality="rubber_sheet")
        self.assertEqual(metric_id["test"]["num_samples"], 4)
        pairs = {}
        for split in ("val", "test"):
            a, b, c, d = self.frame.loc[self.frame.split.eq(split), "rel_path"]
            pairs[split] = pd.DataFrame({"pair_id": [17, 4], "img1_path": [a, a], "img2_path": [b, d],
                                         "label": [1, 0], "pair_type": ["genuine", "impostor_same_subject"]})
        verification, _, held = run_open_set(self.frame, self.root, self.config, "rubber_sheet", cpu,
                                             self.root / "open.pt", pairs, self.root, "smoke")
        self.assertEqual(set(held.paths), set(self.frame.loc[self.frame.split.eq("test"), "rel_path"]))
        self.assertEqual(verification["test"]["at_fixed_threshold"]["threshold"],
                         verification["val"]["eer_threshold"])
        for file, key in [("open", "val_eer"), ("metric", "val_rank1"), ("cls", "val_rank1")]:
            state = torch.load(self.root / f"{file}.pt", map_location=cpu, weights_only=True)
            self.assertEqual(state["epoch"], 1)
            self.assertIn(key, state)
            self.assertTrue((self.root / f"{file}.history.json").is_file())
        for split in ("val", "test"):
            csv = pd.read_csv(self.root / f"smoke_{split}_pairs.csv")
            self.assertEqual(csv.columns.tolist(), ["pair_id", "label", "pair_type", "score"])
            self.assertEqual(csv.pair_id.tolist(), [17, 4])
        record = build_experiment_record("smoke", "CPU", "deep_learning", "roi", "both",
                                         identification_200=identification, verification=verification,
                                         efficiency=efficiency)
        save_experiment_result(record, self.root / "metrics")
        loaded = load_experiment_results(self.root / "metrics")
        self.assertEqual(loaded[0]["schema_version"], "1.0")
        id_table, ver_table = results_to_comparison_tables(loaded)
        self.assertTrue(np.isfinite(id_table.rank1_200[0]) and np.isfinite(ver_table.test_eer[0]))
        self.assertGreater(efficiency["infer_time_per_image_ms"], 0)


if __name__ == "__main__":
    unittest.main()
