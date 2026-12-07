"""Native model, preprocessing, and checkpoint acceptance tests."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import paddle
from PIL import Image

from wood_defect.paddle_pipeline.data import Crops, load_manifest, loader
from wood_defect.paddle_pipeline.engine import learning_rate, loss_terms, restore_model, save_native
from wood_defect.paddle_pipeline.experiments import configurations
from wood_defect.paddle_pipeline.metrics import summarize
from wood_defect.paddle_pipeline.models import build_model, parameter_count


class TestMigration(unittest.TestCase):
    def test_frozen_labels_and_preprocessing(self):
        cfg = configurations()["resnet18_baseline"]
        cfg.update(workers=0, batch_size=4)
        root = ROOT / cfg["dataset"]
        names, splits, _ = load_manifest(root)
        for split, expected in (("train", 6319), ("valid", 1445), ("test", 1370)):
            with self.subTest(split=split):
                rows = splits[split]
                self.assertEqual(expected, len(rows))
                self.assertEqual(set(int(row["class_id"]) for row in rows), set(range(8)))
                images, labels = next(iter(loader(Crops(root, rows[:4], cfg), cfg)))
                self.assertEqual(list(images.shape), [4, 3, 224, 224])
                self.assertEqual(labels.numpy().reshape(-1).tolist(), [int(row["class_id"]) for row in rows[:4]])
                self.assertEqual(names[int(rows[0]["class_id"])], rows[0]["class_name"])
                with Image.open(root / rows[0]["crop_path"]) as image:
                    pixels = np.asarray(image.convert("RGB"), dtype="float32") / 255
                norm = cfg["normalization"]
                expected_image = ((pixels - np.asarray(norm["mean"], dtype="float32")) /
                                  np.asarray(norm["std"], dtype="float32")).transpose(2, 0, 1)
                np.testing.assert_allclose(images.numpy()[0], expected_image, atol=1e-6)

    def test_parameter_counts_and_checkpoint(self):
        paddle.set_device("cpu")
        paddle.seed(41)
        for name, count in (("vgg11_bn", 9230088), ("resnet18", 11180616)):
            cfg = {"model": {"model_name": name, **({"activation": "silu"} if name == "resnet18" else {})}}
            model = build_model(cfg["model"])
            self.assertEqual(count, parameter_count(model))
            model.eval()
            image = paddle.randn([1, 3, 224, 224])
            with paddle.no_grad(), tempfile.TemporaryDirectory(dir=ROOT) as directory:
                expected = model(image)
                self.assertEqual(list(expected.shape), [1, 8])
                path = Path(directory) / "model.pdparams"
                save_native(path, model.state_dict())
                actual = restore_model(cfg, path)(image)
                np.testing.assert_array_equal(actual.numpy(), expected.numpy())

    def test_metrics_scheduler_and_loss(self):
        scores = summarize([0, 1, 2, 2], [0, 2, 2, 2], ["a", "b", "c"])
        self.assertAlmostEqual(scores["accuracy"], 0.75)
        self.assertAlmostEqual(scores["macro_f1"], 0.6)
        self.assertAlmostEqual(learning_rate(0, 60, 3, .05), .05 / 3)
        self.assertAlmostEqual(learning_rate(59, 60, 3, .05), 0)
        total, weight = loss_terms(paddle.zeros([2, 8]), paddle.to_tensor([0, 1]), None, 0.1)
        self.assertAlmostEqual((total / weight).item(), float(np.log(8)), places=6)


if __name__ == "__main__":
    unittest.main()
