import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from detectors import BEST, checkpoint, detector


class DetectorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frame = np.array([[[1, 2, 3]]], dtype=np.uint8)

    def make_weights(self, model):
        path = self.root / model / "trial" / BEST[model]
        path.parent.mkdir(parents=True)
        path.touch()
        return path

    def args(self, model):
        return SimpleNamespace(model=model, weights=self.make_weights(model),
                               device="cpu", conf=0.3, imgsz=None)

    def test_isolation(self):
        old = self.root / "detect/trial/weights/best.pt"
        old.parent.mkdir(parents=True)
        old.touch()
        with self.assertRaises(FileNotFoundError):
            checkpoint("yolo26", runs=self.root)
        for model in BEST:
            path = self.make_weights(model)
            self.assertEqual(checkpoint(model, runs=self.root), path)
        with self.assertRaises(ValueError):
            checkpoint("rfdetr", old)

    @patch("detectors.load_yolo")
    def test_yolo(self, load):
        result = Mock()
        result.names = {2: "stop"}
        result.boxes.data.cpu.return_value.tolist.return_value = [[1, 2, 3, 4, .9, 2]]
        model = load.return_value
        model.predict.return_value = [result]
        self.assertEqual(list(detector(self.args("yolo26"))(self.frame)), [("stop", .9, (1, 2, 3, 4))])
        self.assertIs(model.predict.call_args.args[0], self.frame)

    def test_desktop_resize_maps_boxes_back_to_source(self):
        args = self.args("rfdetr")
        args.device = "0"
        args.imgsz = 32
        module = Mock()
        model = module.RFDETR.from_checkpoint.return_value
        model.predict.return_value = SimpleNamespace(data={"class_name": ["red"]},
            confidence=[.8], xyxy=np.array([[1, 2, 3, 4]], np.float32))
        with patch.dict("sys.modules", rfdetr=module):
            result = list(detector(args)(np.zeros((64, 96, 3), np.uint8)))
        self.assertEqual(model.predict.call_args.args[0].shape, (32, 32, 3))
        np.testing.assert_array_equal(result[0][2], [3, 4, 9, 8])

    def test_rfdetr(self):
        module = Mock()
        model = module.RFDETR.from_checkpoint.return_value
        model.predict.return_value = SimpleNamespace(data={"class_name": ["red"]},
                                                    confidence=[.7], xyxy=[(1, 2, 3, 4)])
        with patch.dict("sys.modules", rfdetr=module):
            predict = detector(self.args("rfdetr"))
            self.assertEqual(list(predict(self.frame)), [("red", .7, (1, 2, 3, 4))])
            self.assertEqual(model.predict.call_args.args[0].tolist(), [[[3, 2, 1]]])
            self.assertEqual(model.predict.call_args.kwargs["threshold"], .3)


if __name__ == "__main__":
    unittest.main()
