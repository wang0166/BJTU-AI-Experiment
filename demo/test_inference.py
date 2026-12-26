"""Checks that the demo's PyTorch mirror reproduces the frozen Paddle models."""

from __future__ import annotations

import csv
import io
import json
import unittest

from PIL import Image

from demo.inference import (
    PADDLE_ROOT,
    SAMPLE_DIR,
    Predictor,
    build_sample_catalog,
    sample_tile_bytes,
)


class DemoInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = Predictor()
        cls.info = cls.predictor.info()
        cls.catalog = build_sample_catalog()

    def test_info_uses_published_final_test_metrics(self) -> None:
        models = {model["key"]: model for model in self.info["models"]}
        self.assertEqual(set(models), {"resnet18", "vgg11_bn"})
        self.assertEqual(len(self.info["classes"]), 8)
        for key, model in models.items():
            record = json.loads(
                (PADDLE_ROOT / "final_test" / key / "test_result.json").read_text("utf-8")
            )
            self.assertAlmostEqual(model["test_accuracy"], record["accuracy"])
            self.assertAlmostEqual(model["test_macro_f1"], record["macro_f1"])

    def test_catalog_covers_all_classes_and_returns_crops(self) -> None:
        self.assertEqual({sample["class_id"] for sample in self.catalog}, set(range(8)))
        self.assertTrue(all(sample["split"] == "test" for sample in self.catalog))
        self.assertTrue(all(sample["crop_path"].startswith("test/") for sample in self.catalog))
        for sample in self.catalog:
            with Image.open(io.BytesIO(sample_tile_bytes(sample["id"]))) as tile:
                self.assertEqual(tile.size, (224, 224))
                self.assertEqual(tile.mode, "RGB")

    def test_both_models_classify_clean_examples(self) -> None:
        for sample in self.catalog:
            with Image.open(io.BytesIO(sample_tile_bytes(sample["id"]))) as tile:
                result = self.predictor.predict(tile.convert("RGB"))
            self.assertEqual(len(result["predictions"]), 2)
            self.assertTrue(result["agreement"])
            for prediction in result["predictions"]:
                probabilities = prediction["probabilities"]
                self.assertEqual(len(probabilities), 8)
                self.assertAlmostEqual(
                    sum(item["probability"] for item in probabilities), 1.0, places=5
                )
                self.assertEqual(probabilities[0]["class_id"], prediction["predicted_id"])
                self.assertEqual(prediction["predicted_class"], sample["class_name"])

    def test_spotcheck_sheet_matches_labels_and_published_predictions(self) -> None:
        published: dict[str, dict[str, dict[str, str]]] = {}
        for key in ("resnet18", "vgg11_bn"):
            with (PADDLE_ROOT / "final_test" / key / "predictions.csv").open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                published[key] = {row["crop_path"]: row for row in csv.DictReader(stream)}
        with (SAMPLE_DIR / "sample_index.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            rows = list(csv.DictReader(stream))

        correct = {"resnet18": 0, "vgg11_bn": 0}
        overlaps = 0
        for row in rows:
            with Image.open(io.BytesIO(sample_tile_bytes(row["sample_id"]))) as tile:
                result = self.predictor.predict(tile.convert("RGB"))
            for prediction in result["predictions"]:
                if prediction["predicted_id"] == int(row["class_id"]):
                    correct[prediction["key"]] += 1
                crop_path = row["crop_path"]
                if crop_path not in published[prediction["key"]]:
                    continue
                overlaps += 1
                expected = published[prediction["key"]][crop_path]
                self.assertEqual(prediction["predicted_id"], int(expected["predicted_id"]))
                # The contact sheets were re-encoded as JPEG, so confidence may
                # differ slightly from the published original-crop inference.
                self.assertLess(
                    abs(prediction["confidence"] - float(expected["confidence"])), 0.08
                )

        # The reviewed spot-check sheets include ambiguous crops, so these are
        # sanity thresholds rather than reported accuracy values.
        self.assertGreaterEqual(correct["resnet18"] / len(rows), 0.78)
        self.assertGreaterEqual(correct["vgg11_bn"] / len(rows), 0.85)
        self.assertGreaterEqual(overlaps, 2)


if __name__ == "__main__":
    unittest.main()
