"""Exercise deployment without importing either training framework."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wood_defect.enhanced import load_enhanced


class EnhancedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        path = self.root / "processed/dataset-v1/class_mapping.json"
        path.parent.mkdir(parents=True)
        names = ["Crack", "Dead knot", "Knot missing", "Knot with crack",
                 "Live Knot", "Marrow", "Quartzity", "Resin"]
        path.write_text(json.dumps({"classes": [{"id": i, "name": n} for i, n in enumerate(names)]}))
        self.directory = self.root / "models/enhanced"
        self.directory.mkdir(parents=True)
        (self.directory / "net.onnx").write_bytes(b"test")
        self.config = {"temperature": 1, "names": names, "models": [
            {"file": "net.onnx", "weight": 1, "sha256": hashlib.sha256(b"test").hexdigest()}
        ]}
        self.write_config()

    def write_config(self):
        (self.directory / "config.json").write_text(json.dumps(self.config))

    @patch("onnxruntime.InferenceSession")
    def test_rgb_and_top_three(self, session):
        session.return_value.run.return_value = [np.array([[0., 10., 0., 0., 9., 0., 0., 11.]])]
        predict = load_enhanced(self.root)
        result = predict(Image.new("RGBA", (80, 110), (8, 100, 200, 255)))
        array = session.return_value.run.call_args.args[1]["rgb"]
        self.assertEqual(array.shape, (1, 224, 224, 3))
        self.assertEqual(array.dtype, np.uint8)
        np.testing.assert_array_equal(array[0, 0, 0], [8, 100, 200])
        self.assertEqual([r["label"] for r in result], ["Resin", "Dead knot", "Live Knot"])
        self.assertAlmostEqual(result[0]["confidence"], 1/(1+np.exp(-1)+np.exp(-2)+5*np.exp(-11)))

    def test_reject_modified_weights_and_swapped_labels(self):
        (self.directory / "net.onnx").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "校验"):
            load_enhanced(self.root)
        names = self.config["names"]
        names[1], names[4] = names[4], names[1]
        self.write_config()
        with self.assertRaisesRegex(ValueError, "映射"):
            load_enhanced(self.root)


if __name__ == "__main__":
    unittest.main()
